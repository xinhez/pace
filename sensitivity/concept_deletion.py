"""Concept-guided patch deletion against the frozen MIL predictor. No surrogate.

For each factor and slide: delete the highest-scoring patches, re-run the FROZEN model,
measure the logit change. The factor map is only a patch RANKING here -- nothing is fitted
to the model's output, so this measures regional influence directly.

SELECTION RULES (same budget, same slide, same model)
    real      top-k by the factor's polarity direction
    shuffled  top-k by a shuffled-label direction      } arbitrary maps
    randdir   top-k by a random unit direction         }
    random    k random tissue patches (NDRAW draws, averaged WITHIN the patient)
    attention top-k by the model's own attention       model-based reference
    matched   attention-matched to `real`: for each real-selected patch, the nearest
              unselected patch by baseline attention (greedy, without replacement)

WHY `matched` IS THE ONE THAT MATTERS. Factor score and attention correlate within a
slide, so a factor-rich selection drawn from the attended tail removes more attention mass
and the prediction moves further for that reason alone. `matched` removes the same number
of patches carrying near-identical attention, so excess change over it is the part the
factor map earns beyond rediscovering attention.

CHEAP BY CONSTRUCTION. Deleting patches only drops ROWS of the first layer's
pre-activations, so `pre` is computed once per slide and every deletion is a re-pool over
a subset -- no re-read, no re-matmul over d.

Writes output/<enc>_deletion<seed>.npz:
    delta (n_slides, n_rule, n_factor, n_budget) signed logit change, controls averaged
    att_mass, n_patches, coords dispersion, base_logit, y, fold, stems

    python concept_deletion.py --encoder phikon_v2 --in_dim 1024 --feat_dir D --ckpt_dir C \
        [--n_slides 40] [--seeds 15213,...] [--gpu 0]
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
ap.add_argument("--ndraw", type=int, default=5, help="random-tissue draws, averaged per patient")
ap.add_argument("--n_slides", type=int, default=0, help="0 = all; else outcome-stratified pilot")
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
Wsel = torch.from_numpy(np.concatenate([W_real, W_shuf, W_rand], 1)).to(dev)   # (d, 3*nf)

feat_index = build_feat_index(a.feat_dir)
tr, te = load_split_items(li.TRAIN_CSV, li.ALL_CSV, feat_index)
sys.path.insert(0, f"{li.ROOT}/database/processed/work/abmilmorphtargets/code")
import train_target as tt  # noqa: E402
fmap = tt.common_fold_map()
items = [(p, l) for p, l in tr + te if os.path.basename(p).split(".")[0] in fmap]
if a.n_slides:                      # fixed, outcome-stratified pilot
    y0 = np.array([l for _, l in items]); g = np.random.default_rng(7)
    pos, neg = np.where(y0 == 1)[0], np.where(y0 == 0)[0]
    npos = max(1, round(a.n_slides * len(pos) / len(y0)))
    pick = np.r_[g.choice(pos, npos, replace=False),
                 g.choice(neg, a.n_slides - npos, replace=False)]
    items = [items[i] for i in np.sort(pick)]
y_all = np.array([l for _, l in items])
fold_of = {p: fmap[os.path.basename(p).split(".")[0]] for p, _ in items}
stems = [os.path.basename(p).split(".")[0] for p, _ in items]
nS = len(items)

models = {}
for s in seeds:
    sfx = "" if s == li.TRAIN_SEED_DEFAULT else f"_seed{s}"
    models[s] = {}
    for fold in range(1, li.FOLDS + 1):
        m = ABMIL(in_dim=a.in_dim).to(dev)
        m.load_state_dict(torch.load(
            f"{a.ckpt_dir}/{a.encoder}_relapse_fold{fold}{sfx}_common.pt",
            map_location=dev, weights_only=False))
        models[s][fold] = m.eval()
print(f"{a.encoder}: {nS} slides, {nf} factors, budgets={budgets}, seeds={seeds}", flush=True)


def attn_and_logit(mdl, pre, keep=None):
    """ABMIL pooling from pre-activations, optionally over a subset. Returns (logit, attn)."""
    h = torch.relu(pre if keep is None else pre[keep])
    A = torch.tanh(mdl.attn_V(h)) * torch.sigmoid(mdl.attn_U(h))
    A = torch.softmax(mdl.attn_w(A), dim=0)
    out = mdl.classifier((A * h).sum(dim=0, keepdim=True))
    return out.squeeze(-1).squeeze(0), A.squeeze(-1)


def matched_by_attention(att, target, k, order=None, rank=None):
    """k unselected patches whose attention distribution matches the target set.

    Walks the attention ordering once: for each target patch, take the nearest free
    patch in attention rank. O(N) with numpy bookkeeping rather than a scan per patch.
    """
    free = np.ones(len(att), bool); free[target] = False
    free_ranks = rank[free]                      # ranks still available, unsorted
    free_idx = order[np.sort(free_ranks)]        # free patches, ascending attention
    fr = np.sort(free_ranks)
    tr = np.sort(rank[target])
    pos = np.searchsorted(fr, tr)                # nearest free rank per target
    pos = np.clip(pos, 0, len(fr) - 1)
    # de-duplicate greedily: each free slot used at most once
    used = np.zeros(len(fr), bool)
    out = np.empty(len(tr), int); n = 0
    for p_ in pos:
        q = p_
        while q < len(fr) and used[q]:
            q += 1
        if q >= len(fr):
            q = p_
            while q >= 0 and used[q]:
                q -= 1
            if q < 0:
                break
        used[q] = True; out[n] = free_idx[q]; n += 1
        if n == k:
            break
    return out[:n]


nb, nr = len(budgets), len(RULES)
delta = np.full((len(seeds), nS, nr, nf, nb), np.nan, np.float32)
attmass = np.full((len(seeds), nS, nr, nf, nb), np.nan, np.float32)
base_logit = np.zeros((len(seeds), nS), np.float32)
npatch = np.zeros(nS, np.int32)
rng = np.random.default_rng(99)

for i, (path, _) in enumerate(items):
    with h5py.File(path, "r") as h:
        E = torch.from_numpy(h["features"][:].astype(np.float32)).to(dev)
    N = E.shape[0]; npatch[i] = N
    with torch.inference_mode():
        P = (E @ Wsel).cpu().numpy()            # (N, 3*nf) patch scores
    fold = fold_of[path]
    for si, s in enumerate(seeds):
        mdl = models[s][fold]
        with torch.inference_mode():
            pre = mdl.encoder[0](E)
            b_logit, att = attn_and_logit(mdl, pre)
            base_logit[si, i] = float(b_logit)
            att_np = att.cpu().numpy()
            att_order = np.argsort(-att_np)
            att_asc = np.argsort(att_np)
            att_rank = np.empty(N, int); att_rank[att_asc] = np.arange(N)
            for bi, bud in enumerate(budgets):
                k = max(1, int(round(bud * N)))
                if N - k < 2:
                    continue
                for ri, rule in enumerate(RULES):
                    for f in range(nf):
                        if rule == "real":      sel = np.argsort(-P[:, f])[:k]
                        elif rule == "shuffled":sel = np.argsort(-P[:, nf + f])[:k]
                        elif rule == "randdir": sel = np.argsort(-P[:, 2 * nf + f])[:k]
                        elif rule == "attention":
                            if f:                       # factor-independent: copy
                                delta[si, i, ri, f, bi] = delta[si, i, ri, 0, bi]
                                attmass[si, i, ri, f, bi] = attmass[si, i, ri, 0, bi]
                                continue
                            sel = att_order[:k]
                        elif rule == "random":
                            if f:
                                delta[si, i, ri, f, bi] = delta[si, i, ri, 0, bi]
                                continue
                            ds = []
                            for _ in range(a.ndraw):
                                sl = rng.choice(N, k, replace=False)
                                kp = np.ones(N, bool); kp[sl] = False
                                lg, _ = attn_and_logit(mdl, pre, torch.from_numpy(kp).to(dev))
                                ds.append(float(lg) - float(b_logit))
                            delta[si, i, ri, f, bi] = np.mean(ds)   # averaged WITHIN patient
                            continue
                        else:                  # matched
                            sel = matched_by_attention(att_np, np.argsort(-P[:, f])[:k], k,
                                                       att_asc, att_rank)
                        keep = np.ones(N, bool); keep[sel] = False
                        lg, _ = attn_and_logit(mdl, pre, torch.from_numpy(keep).to(dev))
                        delta[si, i, ri, f, bi] = float(lg) - float(b_logit)
                        attmass[si, i, ri, f, bi] = float(att_np[sel].sum())
            del pre
    del E
    if (i + 1) % 25 == 0:
        print(f"  {i+1}/{nS}", flush=True)

dest = f"{li.OUT}/{a.encoder}_deletion{'_pilot' if a.n_slides else ''}.npz"
np.savez(dest, delta=delta, attmass=attmass, base_logit=base_logit, npatch=npatch,
         stems=np.array(stems), y=y_all, fold=np.array([fold_of[p] for p, _ in items]),
         factors=np.array(facs), rules=np.array(RULES), budgets=np.array(budgets),
         seeds=np.array(seeds), encoder=a.encoder)
print(f"-> {dest}")
