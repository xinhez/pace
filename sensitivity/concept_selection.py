"""Concept-guided patch SELECTION: keep only the top-k patches, predict from those alone.

The complement of concept_deletion.py. Deletion asks whether the factor-rich tissue is
NECESSARY (does the prediction break without it); selection asks whether it is SUFFICIENT
(does that tissue alone carry the prediction). A map can pass one and fail the other, so
both are reported.

Same six selection rules, same budgets, same frozen model. The only change is the mask:
keep = selected, instead of keep = everything else.

TWO READOUTS
    fidelity   logit(top-k only) vs logit(whole slide), per patient
    AUC        cohort AUC of the kept-tissue logit against the relapse outcome

CAVEAT, stated because it matters at 1%. The attention softmax renormalises over whatever
is kept, and the model was trained on full bags, so a k-patch bag is out of distribution.
That applies equally to every rule, so the COMPARISON between rules is fair, but the
absolute numbers at small k should not be read as "the model's opinion of this tissue".

Writes output/<enc>_selection.npz:
    logit (seed, slide, rule, factor, budget), base_logit, y, fold, stems

    python concept_selection.py --encoder phikon_v2 --in_dim 1024 --feat_dir D --ckpt_dir C
"""
import argparse, json, os, sys
import numpy as np, h5py, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import leace_intervene as li   # noqa: E402
sys.path.insert(0, li.V)
from src.dataset import build_feat_index, load_split_items  # noqa: E402
from src.model import ABMIL  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--encoder", required=True); ap.add_argument("--in_dim", type=int, required=True)
ap.add_argument("--feat_dir", required=True); ap.add_argument("--ckpt_dir", required=True)
ap.add_argument("--seeds", default="15213,20260917,31415926")
ap.add_argument("--budgets", default="0.01,0.05,0.10")
ap.add_argument("--ndraw", type=int, default=5)
ap.add_argument("--n_slides", type=int, default=0)
ap.add_argument("--chunk", type=int, default=200, help="write a partial file every N slides")
ap.add_argument("--gpu", default="0")
a = ap.parse_args()

torch.cuda.set_device(int(a.gpu)); dev = torch.device("cuda")
budgets = [float(x) for x in a.budgets.split(",")]
seeds = [int(s) for s in a.seeds.split(",")]
RULES = ["real", "shuffled", "randdir", "random", "attention", "matched"]

pol = json.load(open(f"{li.POLDIR}/polarity_directions.json"))
facs = pol["factors"]; nf = len(facs)
npz = np.load(f"{li.POLDIR}/polarity_directions.npz")
W_real = np.stack([npz[f"{a.encoder}|{f}"] for f in facs], 1).astype(np.float32)
sh = np.load(f"{li.OUT}/shuffled_dirs_{a.encoder}.npz")
W_shuf = np.stack([sh[f] for f in facs], 1).astype(np.float32)
rs = np.random.default_rng(20261110)
W_rand = np.linalg.qr(rs.standard_normal((a.in_dim, nf)))[0].astype(np.float32)
for M in (W_real, W_shuf, W_rand):
    M /= np.linalg.norm(M, axis=0, keepdims=True)
Wsel = torch.from_numpy(np.concatenate([W_real, W_shuf, W_rand], 1)).to(dev)

feat_index = build_feat_index(a.feat_dir)
tr, te = load_split_items(li.TRAIN_CSV, li.ALL_CSV, feat_index)
sys.path.insert(0, f"{li.ROOT}/database/processed/work/abmilmorphtargets/code")
import train_target as tt  # noqa: E402
fmap = tt.common_fold_map()
items = [(p, l) for p, l in tr + te if os.path.basename(p).split(".")[0] in fmap]
if a.n_slides:
    y0 = np.array([l for _, l in items]); g = np.random.default_rng(7)
    pos, neg = np.where(y0 == 1)[0], np.where(y0 == 0)[0]
    npos = max(1, round(a.n_slides * len(pos) / len(y0)))
    pick = np.r_[g.choice(pos, npos, replace=False), g.choice(neg, a.n_slides - npos, replace=False)]
    items = [items[i] for i in np.sort(pick)]
y_all = np.array([l for _, l in items])
fold_of = {p: fmap[os.path.basename(p).split(".")[0]] for p, _ in items}
stems = [os.path.basename(p).split(".")[0] for p, _ in items]
nS = len(items)

models = {}
for s in seeds:
    sfx = "" if s == li.TRAIN_SEED_DEFAULT else f"_seed{s}"
    models[s] = {fold: None for fold in range(1, li.FOLDS + 1)}
    for fold in range(1, li.FOLDS + 1):
        m = ABMIL(in_dim=a.in_dim).to(dev)
        m.load_state_dict(torch.load(
            f"{a.ckpt_dir}/{a.encoder}_relapse_fold{fold}{sfx}_common.pt",
            map_location=dev, weights_only=False))
        models[s][fold] = m.eval()
print(f"{a.encoder}: {nS} slides, keep-only selection, budgets={budgets}", flush=True)


def pool(mdl, pre, keep):
    h = torch.relu(pre if keep is None else pre[keep])
    A = torch.tanh(mdl.attn_V(h)) * torch.sigmoid(mdl.attn_U(h))
    A = torch.softmax(mdl.attn_w(A), dim=0)
    out = mdl.classifier((A * h).sum(dim=0, keepdim=True))
    return out.squeeze(-1).squeeze(0), A.squeeze(-1)


def matched_by_attention(att, target, k, order, rank):
    free = np.ones(len(att), bool); free[target] = False
    fr = np.sort(rank[free]); free_idx = order[fr]
    tr_ = np.sort(rank[target]); pos = np.clip(np.searchsorted(fr, tr_), 0, len(fr) - 1)
    used = np.zeros(len(fr), bool); out = np.empty(len(tr_), int); n = 0
    for p_ in pos:
        q = p_
        while q < len(fr) and used[q]: q += 1
        if q >= len(fr):
            q = p_
            while q >= 0 and used[q]: q -= 1
            if q < 0: break
        used[q] = True; out[n] = free_idx[q]; n += 1
        if n == k: break
    return out[:n]


nb, nr = len(budgets), len(RULES)
logit = np.full((len(seeds), nS, nr, nf, nb), np.nan, np.float32)
base_logit = np.zeros((len(seeds), nS), np.float32)
rng = np.random.default_rng(99)
dest = f"{li.OUT}/{a.encoder}_selection{'_pilot' if a.n_slides else ''}.npz"


def flush(n_done):
    np.savez(dest, logit=logit, base_logit=base_logit, stems=np.array(stems), y=y_all,
             fold=np.array([fold_of[p] for p, _ in items]), factors=np.array(facs),
             rules=np.array(RULES), budgets=np.array(budgets), seeds=np.array(seeds),
             encoder=a.encoder, n_done=n_done)


for i, (path, _) in enumerate(items):
    with h5py.File(path, "r") as h:
        E = torch.from_numpy(h["features"][:].astype(np.float32)).to(dev)
    N = E.shape[0]
    with torch.inference_mode():
        P = (E @ Wsel).cpu().numpy()
    fold = fold_of[path]
    for si, s in enumerate(seeds):
        mdl = models[s][fold]
        with torch.inference_mode():
            pre = mdl.encoder[0](E)
            b_logit, att = pool(mdl, pre, None)
            base_logit[si, i] = float(b_logit)
            att_np = att.cpu().numpy()
            att_order = np.argsort(-att_np)
            att_asc = np.argsort(att_np)
            att_rank = np.empty(N, int); att_rank[att_asc] = np.arange(N)
            for bi, bud in enumerate(budgets):
                k = max(2, int(round(bud * N)))
                for ri, rule in enumerate(RULES):
                    for f in range(nf):
                        if rule == "real":       sel = np.argsort(-P[:, f])[:k]
                        elif rule == "shuffled": sel = np.argsort(-P[:, nf + f])[:k]
                        elif rule == "randdir":  sel = np.argsort(-P[:, 2 * nf + f])[:k]
                        elif rule == "attention":
                            if f:
                                logit[si, i, ri, f, bi] = logit[si, i, ri, 0, bi]; continue
                            sel = att_order[:k]
                        elif rule == "random":
                            if f:
                                logit[si, i, ri, f, bi] = logit[si, i, ri, 0, bi]; continue
                            vs = []
                            for _ in range(a.ndraw):
                                sl = rng.choice(N, k, replace=False)
                                lg, _ = pool(mdl, pre, torch.from_numpy(sl).to(dev))
                                vs.append(float(lg))
                            logit[si, i, ri, f, bi] = np.mean(vs)
                            continue
                        else:
                            sel = matched_by_attention(att_np, np.argsort(-P[:, f])[:k], k,
                                                       att_asc, att_rank)
                        lg, _ = pool(mdl, pre, torch.from_numpy(sel).to(dev))
                        logit[si, i, ri, f, bi] = float(lg)
            del pre
    del E
    if (i + 1) % a.chunk == 0:
        flush(i + 1); print(f"  {i+1}/{nS} (partial written)", flush=True)

flush(nS)
print(f"-> {dest}")
