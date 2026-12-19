"""Per-patch artifacts that make ANY deletion/selection budget free afterwards.

THE IDENTITY. ABMIL's head is Linear(hidden->1), so for any patch subset S

    logit(S) = sum_{i in S} exp(a_i) * g_i / sum_{i in S} exp(a_i) + b
    a_i = attention logit (pre-softmax)      g_i = w . relu(pre_i)

Both are per-patch and independent of S -- only the softmax denominator moves. So storing
(a, g) per patch per seed, plus the direction scores P, means every budget (1%, 5%, 10%,
20%, anything) and every rule over those directions is seconds of numpy afterwards: no
GPU, no model, no feature read. Verified exact per architecture before any artifact is
trusted (max |recon - forward| printed below; VisioMel ABMIL: 6.2e-07).

Only a NEW direction needs a fresh pass, because that requires the raw patch features.

Stored in float32 throughout: float16 loses 5.5e-05 on the reconstruction and, worse,
reorders patches whose factor scores are close, which changes top-k membership itself.

Writes output/artifacts/<enc>_<cohort>_<task>.npz, one row block per slide:
    a (per seed), g (per seed), P (24 dirs, seed-independent), coords, base_logit,
    plus the audit trail: stems, y, fold, seed ids, direction ids, patch counts, bias.

    python patch_artifacts.py --encoder virchow2 --in_dim 2560 --feat_dir D --ckpt_dir C
"""
import argparse, json, os, sys
import numpy as np, h5py, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import leace_intervene as li   # noqa: E402
sys.path.insert(0, li.V)
from src.dataset import build_feat_index, load_split_items  # noqa: E402
from src.model import ABMIL  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--encoder", required=True); ap.add_argument("--in_dim", type=int, required=True)
ap.add_argument("--feat_dir", required=True); ap.add_argument("--ckpt_dir", required=True)
ap.add_argument("--task", default="relapse")
ap.add_argument("--cohort", default="visiomel", choices=["visiomel", "coad", "read", "coadread", "coad2read"],
                help="visiomel keeps the original code path; coad/read go through cohorts.py")
ap.add_argument("--seeds", default="15213,20260917,31415926")
ap.add_argument("--gpu", default="0"); ap.add_argument("--chunk", type=int, default=250)
ap.add_argument("--tissue_mask", default="", help="npz; keep only mask-approved patches")
ap.add_argument("--tag", default="", help="checkpoint and output suffix, e.g. _tis")
ap.add_argument("--directions", default="polarity", choices=["polarity", "cav"],
                help="source of the per-factor directions. polarity = the benchmark's "
                     "present/absent directions. cav = unit L2-logistic CAVs in raw "
                     "encoder space (fit_cavs_raw.py); the CAV file ships its own "
                     "shuffled-label vectors, which become the shuffled control, so the "
                     "TCAV arm is controlled by fitted vectors rather than a random "
                     "rotation. Affects ONLY the directions and the output name -- the "
                     "checkpoints loaded are identical.")
ap.add_argument("--model", default="abmil", choices=["abmil", "pcbm"],
                help="pcbm = all-patch concept-preserving attention "
                     "(train_pcbm_allpatch.py); patches are projected to concept space "
                     "before pooling, and the same decomposition identity is checked")
ap.add_argument("--fold", type=int, default=0,
                help="process only this fold's slides and load only its seed-models. "
                     "Writes a partial <...>_f<N>.npz. Each fold's slides are disjoint, so "
                     "the five partials read every slide exactly once -- same total I/O as "
                     "one pass, but resumable and able to start before training finishes.")
a = ap.parse_args()
torch.cuda.set_device(int(a.gpu)); dev = torch.device("cuda")
seeds = [int(s) for s in a.seeds.split(",")]

pol = json.load(open(f"{li.POLDIR}/polarity_directions.json"))
facs = pol["factors"]; nf = len(facs)
if a.directions == "polarity":
    npz = np.load(f"{li.POLDIR}/polarity_directions.npz")
    W_real = np.stack([npz[f"{a.encoder}|{f}"] for f in facs], 1).astype(np.float32)
    sh = np.load(f"{li.OUT}/shuffled_dirs_{a.encoder}.npz")
    W_shuf = np.stack([sh[f] for f in facs], 1).astype(np.float32)
else:
    # TCAV: average the per-draw CAVs for each factor. The same 8 factors as the
    # polarity arm, so every downstream table lines up column for column.
    cz = np.load(f"{li.OUT}/cavs_raw/{a.encoder}.npz", allow_pickle=True)
    cfac = [str(x) for x in cz["factors"]]
    ckind = np.array([str(x) for x in cz["kind"]])
    cj = np.asarray(cz["j"]); V = np.asarray(cz["V"], np.float32)
    assert V.shape[1] == a.in_dim, f"CAV dim {V.shape[1]} != in_dim {a.in_dim}"
    miss = [f for f in facs if f not in cfac]
    assert not miss, f"factors absent from the CAV file: {miss}"

    def _mean_dir(f, kind):
        idx = np.where((ckind == kind) & (cj == cfac.index(f)))[0]
        assert len(idx) > 0, f"no {kind} CAV for {f}"
        v = V[idx].mean(0)
        n = np.linalg.norm(v)
        assert n > 1e-6, f"degenerate mean {kind} CAV for {f}"
        return (v / n).astype(np.float32)

    W_real = np.stack([_mean_dir(f, "concept") for f in facs], 1)
    W_shuf = np.stack([_mean_dir(f, "shuffled") for f in facs], 1)
    print(f"CAV directions: {nf} factors, "
          f"{int((ckind=='concept').sum())} concept / {int((ckind=='shuffled').sum())} "
          f"shuffled vectors, dim {V.shape[1]}", flush=True)
W_rand = np.linalg.qr(np.random.default_rng(20261110)
                      .standard_normal((a.in_dim, nf)))[0].astype(np.float32)
for M in (W_real, W_shuf, W_rand):
    M /= np.linalg.norm(M, axis=0, keepdims=True)
Wall = torch.from_numpy(np.concatenate([W_real, W_shuf, W_rand], 1)).to(dev)
dir_ids = ([f"real|{f}" for f in facs] + [f"shuffled|{f}" for f in facs]
           + [f"randdir|{i}" for i in range(nf)])

def _sid(path):
    """Case id from a feature path. VisioMel stems have no dot so this matches the old
    basename.split(".")[0]; TCGA slide ids DO contain dots and must keep all of them."""
    return os.path.splitext(os.path.basename(path))[0]


if a.cohort == "visiomel":
    idx = build_feat_index(a.feat_dir)
    tr, te = load_split_items(li.TRAIN_CSV, li.ALL_CSV, idx)
    sys.path.insert(0, f"{li.ROOT}/database/processed/work/abmilmorphtargets/code")
    import train_target as tt  # noqa: E402
    fmap = tt.common_fold_map()
    items = [(p, l) for p, l in tr + te if _sid(p) in fmap]
    # load_split_items carries the RELAPSE label. Every other VisioMel target must be
    # relabelled, exactly as leace_intervene.py does, or the artifact scores the right
    # model against the wrong y and every dAUC is measured on the wrong task.
    if a.task != "relapse":
        _lab = tt.labels_for(a.task)
        items = [(p, _lab[_sid(p)]) for p, _ in items if _lab.get(_sid(p)) is not None]
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cohorts as _co  # noqa: E402
    _c = _co.get(a.cohort)
    if a.task not in _c.tasks:
        sys.exit(f"--task {a.task!r} not valid for {a.cohort}; choose from {_c.tasks}")
    fmap = _c.fold_map()
    _lab = _c.labels(a.task)
    items = [(str(_c.feat_path(s_, a.encoder)), _lab[s_])
             for s_ in _c.labelled(a.task) if s_ in fmap]
fold_of = {p: fmap[_sid(p)] for p, _ in items}
gidx = np.arange(len(items))
if a.fold:
    keep_f = np.array([fold_of[p] == a.fold for p, _ in items])
    items = [it for it, k in zip(items, keep_f) if k]
    gidx = gidx[keep_f]
stems = [_sid(p) for p, _ in items]
y_all = np.array([l for _, l in items]); nS = len(items)

folds_loaded = [a.fold] if a.fold else list(range(1, li.FOLDS + 1))
models, bias = {}, {}
PCBM = a.model == "pcbm"
_CN = "" if a.cohort == "visiomel" else f"_{a.cohort}"   # cohort field in checkpoint names
_MSFX = "" if a.model == "abmil" else f"_{a.model}"   # keep ABMIL filenames unchanged
_pcbm_proj = {}
for s in seeds:
    sfx = "" if s == li.TRAIN_SEED_DEFAULT else f"_seed{s}"
    models[s] = {}
    for fold in folds_loaded:
        if PCBM:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import train_pcbm_allpatch as tp  # noqa: E402
            ck = torch.load(f"{a.ckpt_dir}/{a.encoder}{_CN}_{a.task}_fold{fold}"
                            f"_common_pcbm{a.tag}.pt", map_location=dev, weights_only=False)
            m = tp.model_cp(len(ck["factors"]), ck["cfg"]["a"]).to(dev)
            m.load_state_dict(ck["state"])
            models[s][fold] = m.eval()
            bias[(s, fold)] = float(m.head.bias)
            # the projection + standardisation the trainer used, needed to turn raw
            # patch features into the model's 23-d input
            _pcbm_proj[(s, fold)] = tuple(
                torch.from_numpy(np.asarray(ck[k], np.float32)).to(dev)
                for k in ("W", "b", "scaler_mean", "scaler_scale", "mu", "sd"))
        else:
            m = ABMIL(in_dim=a.in_dim).to(dev)
            m.load_state_dict(torch.load(
                f"{a.ckpt_dir}/{a.encoder}{_CN}_{a.task}_fold{fold}{sfx}_common{a.tag}.pt",
                map_location=dev, weights_only=False))
            models[s][fold] = m.eval()
            bias[(s, fold)] = float(m.classifier.bias)
print(f"{a.encoder}/{a.cohort}/{a.task}: {nS} slides, {len(seeds)} seeds", flush=True)


def _pz(E, key):
    """Raw patch features -> the standardised 23-d concept vector the PCBM model sees."""
    W, b, smu, ssd, mu, sd = _pcbm_proj[key]
    return (((E - smu) / ssd) @ W + b - mu) / sd


def ag(mdl, E, key=None):
    """Attention logits and head projections -- the two per-patch scalars.

    Both architectures pool a CONVEX combination of per-patch vectors and apply a LINEAR
    head, so logit(S) = sum_i e^{a_i} g_i / sum_i e^{a_i} + b holds for either. ABMIL
    pools hidden activations; PCBM pools the 23 concept coordinates themselves."""
    if key is not None:                       # PCBM
        z = _pz(E, key)
        at = mdl.w(mdl.V(z) * mdl.U(z)).squeeze(-1)
        gg = z @ mdl.head.weight.squeeze(0)
        return at, gg
    pre = mdl.encoder[0](E); h = torch.relu(pre)
    at = mdl.attn_w(torch.tanh(mdl.attn_V(h)) * torch.sigmoid(mdl.attn_U(h))).squeeze(-1)
    gg = h @ mdl.classifier.weight.squeeze(0)
    return at, gg


# ---- per-architecture verification: the identity must hold before artifacts are trusted
with h5py.File(items[0][0], "r") as h:
    E0 = torch.from_numpy(h["features"][:].astype(np.float32)).to(dev)
m0 = models[seeds[0]][fold_of[items[0][0]]]
with torch.inference_mode():
    _k0 = (seeds[0], fold_of[items[0][0]]) if PCBM else None
    a0, g0 = ag(m0, E0, _k0); b0 = bias[(seeds[0], fold_of[items[0][0]])]
    rng0 = np.random.default_rng(0); worst = 0.0
    for frac in (1.0, 0.2, 0.05, 0.01):
        k = max(2, int(frac * len(E0)))
        S = torch.from_numpy(rng0.choice(len(E0), k, replace=False)).to(dev)
        e = torch.exp(a0[S] - a0[S].max())
        rec = float((e * g0[S]).sum() / e.sum()) + b0
        if PCBM:
            zz = _pz(E0[S], _k0)
            AA = torch.softmax(m0.w(m0.V(zz) * m0.U(zz)), 0)
            tru = float(m0.head((AA * zz).sum(0, keepdim=True)))
        else:
            hh = torch.relu(m0.encoder[0](E0[S]))
            AA = torch.softmax(m0.attn_w(torch.tanh(m0.attn_V(hh)) * torch.sigmoid(m0.attn_U(hh))), 0)
            tru = float(m0.classifier((AA * hh).sum(0, keepdim=True)))
        worst = max(worst, abs(rec - tru))
print(f"ARCH CHECK {'PCBM(CPAttention)' if PCBM else 'ABMIL(Linear head)'}: "
      f"max |recon-forward| {worst:.3e} "
      f"-> {'OK' if worst < 1e-4 else 'FAIL'}", flush=True)
assert worst < 1e-4, "identity failed for this architecture -- refusing to write artifacts"
del E0

OUTD = f"{li.OUT}/artifacts"; os.makedirs(OUTD, exist_ok=True)
_DSFX = "_cav" if a.directions == "cav" else ""
dest = (f"{OUTD}/{a.encoder}_{a.cohort}_{a.task}{_MSFX}{_DSFX}{a.tag}"
        f"{f'_f{a.fold}' if a.fold else ''}.npz")
if os.path.exists(dest):
    print(f"exists, skipping: {dest}"); raise SystemExit(0)
TKEEP = None
if a.tissue_mask:
    _tm = np.load(a.tissue_mask, allow_pickle=True)
    _ts = [str(x) for x in _tm["stems"]]
    # the mask spans the whole cohort; a fold partial is a subset, so require
    # containment, not equality, and index by stem rather than position
    missing = [s_ for s_ in stems if s_ not in set(_ts)]
    assert not missing, f"tissue mask missing {len(missing)} slides, e.g. {missing[:3]}"
    _toff = np.r_[0, np.cumsum(_tm["npatch"])]
    _need = set(stems)
    TKEEP = {s_: np.where(~_tm["background"][_toff[j]:_toff[j + 1]])[0]
             for j, s_ in enumerate(_ts) if s_ in _need}
    print(f"tissue mask: {1 - _tm['background'].mean():.4f} of patches approved", flush=True)
A_, G_, P_, C_, N_ = [], [], [], [], []
base = np.zeros((len(seeds), nS), np.float32)
for i, (path, _) in enumerate(items):
    with h5py.File(path, "r") as h:
        E = torch.from_numpy(h["features"][:].astype(np.float32)).to(dev)
        co = h["coords"][:].astype(np.int32) if "coords" in h else np.zeros((len(E), 2), np.int32)
    if TKEEP is not None:
        kp = TKEEP[stems[i]]
        E = E[torch.from_numpy(kp).to(dev)]; co = co[kp]
    N = E.shape[0]; N_.append(N); C_.append(co)
    with torch.inference_mode():
        # float32, not float16. fp16 cost 5.5e-05 on the reconstruction AND flipped
        # top-k membership for patches with near-identical scores, giving a 2e-3 error
        # against the direct GPU run -- 25% of the weakest factors' 5% excess.
        P_.append((E @ Wall).cpu().numpy().astype(np.float32))
        aa = np.zeros((len(seeds), N), np.float32); gg = np.zeros((len(seeds), N), np.float32)
        for si, s in enumerate(seeds):
            mdl = models[s][fold_of[path]]
            at, g = ag(mdl, E, (s, fold_of[path]) if PCBM else None)
            aa[si] = at.cpu().numpy(); gg[si] = g.cpu().numpy()
            e = torch.exp(at - at.max())
            base[si, i] = float((e * g).sum() / e.sum()) + bias[(s, fold_of[path])]
    A_.append(aa); G_.append(gg)
    del E
    if (i + 1) % a.chunk == 0:
        print(f"  {i+1}/{nS}", flush=True)

np.savez(dest,
         a=np.concatenate(A_, axis=1), g=np.concatenate(G_, axis=1),
         P=np.concatenate(P_, axis=0), coords=np.concatenate(C_, axis=0),
         npatch=np.array(N_, np.int32), base_logit=base,
         stems=np.array(stems), y=y_all,
         fold=np.array([fold_of[p] for p, _ in items]),
         seeds=np.array(seeds), factors=np.array(facs), dir_ids=np.array(dir_ids),
         bias_folds=np.array(folds_loaded),
         bias=np.array([[bias[(s, f)] for f in folds_loaded] for s in seeds]),
         encoder=a.encoder, cohort=a.cohort, task=a.task, gidx=gidx, fold_arg=a.fold)
print(f"-> {dest}  ({os.path.getsize(dest)/2**30:.2f} GB)")
