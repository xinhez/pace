""" as a causal intervention: erase one factor from the representation and
re-run the frozen classifier.

    python leace_intervene.py --encoder uni_v2 \
        --feat_dir .../features_uni_v2 --in_dim 1536

WHY NOT MASKING. The first version of 5.5 deleted the patches carrying a factor and
measured the logit change. It found nothing, and the design is the reason: ABMIL pools
by z = sum_i a_i h_i with a = softmax(...), a CONVEX combination. Delete patches and the
softmax renormalises over those that remain, so the bag is reweighted rather than
impoverished. The dose we could deliver was 3.1% of attention mass and the model simply
routed around it.

LEACE removes no patches. Every patch stays in the bag with its attention intact; what
leaves is the factor's linearly decodable INFORMATION, in every patch at once. Attention
has nothing to route around. This is the amnesic-probing design of Belrose et al. (2023),
"LEACE: Perfect linear concept erasure in closed form" (arXiv:2306.03819): erase the
concept, let the rest of the frozen network run on the erased state, and see what breaks.

THE ERASER. With x the patch embedding (the encoder's own output, which is what the paper
is about) and z the patch's score for one factor, LEACE is

    r(x) = x - W^+ P_{W Sigma_xz} W (x - mu),    W = Sigma_xx^{-1/2}

which for a single scalar factor is rank one, so it costs two d-vectors and one dot
product per patch:

    a = W Sigma_xz,  u = W^+ a,  g = W a        (W symmetric)
    r_alpha(x) = x - alpha * u * <g, x - mu> / <a, a>

alpha interpolates from no intervention (0) to full erasure (1), which gives the
dose-response curve the masking design could never deliver: the knob is the amount of
information removed, not the number of patches deleted. At alpha=1 the guarantee is
Cov(r(x), z) = 0 exactly -- no linear probe can recover the factor -- while the change to
the representation is the smallest possible in least-squares terms. Both are checked
numerically at startup rather than trusted.

CONFOUNDING, which is the real threat. Goyal et al., "Explaining Classifiers with Causal
Concept Effect" (arXiv:1907.07165), make the point that a concept-effect estimate is
worthless if the concept is entangled with others: erasing mitotic_activity will drag
nuclear_pleomorphism with it, and the measured drop belongs to neither. Here the collateral
is exact rather than estimated. In whitened coordinates the erasure is the orthogonal
projection off direction a_j, so factor k's multiple correlation with the representation
goes from ||a_k|| to ||a_k - a_j <a_j,a_k>/||a_j||^2||, i.e. it retains exactly

    sqrt(1 - cos^2(a_j, a_k))

of its decodability. The whole collateral matrix is therefore the cosine matrix of the
whitened factor directions -- reported, not assumed away. A factor whose effect vanishes
under erasure of a DIFFERENT factor is not an independent finding.

CONTROLS. Two, both necessary. Erasing any direction perturbs the embedding, so
`n_random` random unit directions are erased the same way to establish that the effect is
not "poking the representation hurts" -- and note the projection P_{aa^T/a^Ta} is
scale-invariant, so a random control needs only a random direction, not a matched norm.
Second, factors with near-zero variance across patches (several architecture factors score
below 0.01) have concept directions estimated from almost no signal; they are flagged in
the output rather than silently reported as null effects.

LEAKAGE. The eraser is fitted per fold on that fold's TRAINING slides only, so a slide is
never scored with an eraser that saw it. The fold assignment is reconstructed exactly as
every other script in this round does and verified against each checkpoint's own logged
val AUC before anything is computed. One pass over the cohort accumulates a global moment
set plus per-fold validation moments; each fold's training moments are the difference,
which is exact because covariance accumulates additively.

WHAT IT CANNOT SHOW. The guarantee is linear. A factor encoded non-linearly survives
erasure, so a null result means "not linearly used by this model", never "not used". The
factor scores themselves come from nearest-neighbour retrieval against the literature
panels, not from pathologist annotation, so the concept subspace is fitted to a proxy.
"""
from paths import PACE_CODE
import argparse
import json
import os
import sys

# Cap BLAS threads BEFORE numpy is imported. The out-of-sample probe runs 69 least-squares
# fits on ~21k x d matrices; unrestricted, each process claims a large share of the 224
# cores and a dozen concurrent runs drove load average past 500, so every job slowed down
# together. Override with BLAS_THREADS if running one job alone.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, os.environ.get("BLAS_THREADS", "8"))

import h5py
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(PACE_CODE / "probes/sensitivity/abmil_model"))
from src.dataset import build_feat_index, load_split_items  # noqa: E402
from src.model import ABMIL  # noqa: E402

V = str(PACE_CODE / "sensitivity")
RAW = None        # --raw_slides
TRAIN_CSV = f"{V}/train_labels.csv"
ALL_CSV = None    # --labels
ROOT = None       # --work
PILOT = None      # --checkpoints
CKPT_DIR = None


def _sid(path):
    """Case id from a feature path: strips only the extension. VisioMel stems have no dot
    so this equals the old basename.split('.')[0]; TCGA slide ids contain dots."""
    import os as _os
    return _os.path.splitext(_os.path.basename(path))[0]
OUT = None        # --out

FOLDS, FOLD_SEED, AUC_TOL, SEED = 5, 15213, 0.02, 1309
# ABMIL training seed. The data split (FOLD_SEED) never varies; only the aggregator's
# init/shuffle seed does. Runs at the default keep their original filenames so the 16
# existing results are untouched; any other seed suffixes BOTH the checkpoints it reads
# and the outputs it writes.
TRAIN_SEED_DEFAULT = 15213
POLDIR = None     # --directions
# Factor eligibility for the polarity arm is a property of the dataset -- at least 30
# explicitly absent labels -- not of the outcome. The default therefore admits all eight
# eligible factors. --pol_min_auc reproduces the earlier 0.60 variant as a sensitivity
# analysis, and suffixes its outputs differently so both sets coexist.
POL_MIN_AUC_DEFAULT = 0.0
EIG_RTOL = 1e-8          # discard covariance directions below this * max eigenvalue
CHECK_PER_SLIDE = 14     # check patches taken from EVERY fold-1 training slide
MIN_FACTOR_SD = 0.01     # below this the concept direction is noise; flagged in output
# Relative Sigma_xz left outside the retained eigenspace. This is truncation arithmetic,
# not erasure quality: directions below EIG_RTOL carry no variance, so a probe cannot use
# what remains there, and whitening them would amplify noise. 1e-3 means the kept subspace
# holds 99.9% of the cross-covariance. The real gate is the out-of-sample probe below --
# a tighter value here only rejects encoders with slightly worse-conditioned covariance
# (kaiko sits at 4e-06) for a reason unrelated to whether the factor was erased.
XZ_RTOL = 1e-3


def score(y, v, multi):
    """AUC for the binary head; macro one-vs-rest AUC for the 4-way Breslow head, so
    L = metric - metric(erased) stays a single scalar drop in both cases."""
    if not multi:
        return float(roc_auc_score(y, v))
    p = np.exp(v - v.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return float(roc_auc_score(y, p, multi_class="ovr", average="macro"))


def finish_forward(mdl, pre):
    """ABMIL's forward from the first layer's PRE-ACTIVATION onward.

    The erasure is rank one, so Linear(x - alpha*p*u) = Linear(x) - alpha*p*(W1 u): the
    update can be applied to the (N, hidden) pre-activation instead of the (N, d)
    embedding. hidden is 256 against d up to 3072, so this holds ~12x less memory and
    skips the large matmul for all 92 variants per slide -- the (N, d) version OOMed on a
    card another process had filled. Dropout is identity in eval mode.
    """
    h = torch.relu(pre)
    A = torch.tanh(mdl.attn_V(h)) * torch.sigmoid(mdl.attn_U(h))
    A = torch.softmax(mdl.attn_w(A), dim=0)
    out = mdl.classifier((A * h).sum(dim=0, keepdim=True))    # (1, n_classes)
    return out.squeeze(0) if out.shape[-1] > 1 else out.squeeze(-1)


def moments(d, nf):
    return {"n": 0.0, "sx": np.zeros(d), "sxx": np.zeros((d, d)),
            "sz": np.zeros(nf), "szz": np.zeros(nf), "sxz": np.zeros((d, nf))}


def accumulate(m, X, Z):
    m["n"] += len(X)
    m["sx"] += X.sum(0)
    m["sxx"] += X.T @ X
    m["sz"] += Z.sum(0)
    m["szz"] += (Z ** 2).sum(0)
    m["sxz"] += X.T @ Z


def sub(a, b):
    return {k: a[k] - b[k] for k in a}


def fit_eraser(m, nf):
    """LEACE directions for every factor, from one fold's training moments."""
    n = m["n"]
    mu = m["sx"] / n
    cov = m["sxx"] / n - np.outer(mu, mu)
    cov = 0.5 * (cov + cov.T)
    zbar = m["sz"] / n
    zsd = np.sqrt(np.maximum(m["szz"] / n - zbar ** 2, 0.0))
    sxz = m["sxz"] / n - np.outer(mu, zbar)

    lam, Vv = np.linalg.eigh(cov)
    keep = lam > lam.max() * EIG_RTOL
    Vk, lk = Vv[:, keep], lam[keep]
    W = (Vk / np.sqrt(lk)) @ Vk.T           # Sigma^{-1/2}
    Wp = (Vk * np.sqrt(lk)) @ Vk.T          # its pseudoinverse
    A = W @ sxz                             # (d, nf) whitened concept directions
    return mu, zsd, sxz, A, W, Wp, int(keep.sum())


def main():
    global OUT, PILOT, CKPT_DIR, POLDIR, ALL_CSV, ROOT, RAW
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--bootstrap_directions", default="", help="bootstrap directions .npz")
    ap.add_argument("--checkpoints", required=True, help="trained aggregator checkpoints")
    ap.add_argument("--directions_dir", required=True, help="factor-direction directory")
    ap.add_argument("--labels", default="", help="clinical variables CSV")
    ap.add_argument("--work", default="", help="intermediate cache directory")
    ap.add_argument("--raw_slides", default="", help="raw slide directory")
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--feat_dir", required=True)
    ap.add_argument("--in_dim", type=int, required=True)
    ap.add_argument("--fit_patches", type=int, default=128,
                    help="patches sampled per slide for the covariance")
    ap.add_argument("--alphas", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--n_random", type=int, default=5)
    ap.add_argument("--train_seed", type=int, default=TRAIN_SEED_DEFAULT)
    ap.add_argument("--probe", choices=("run", "compare", "auto"), default="auto",
                    help="held-out probe check: run it, or compare the eraser against "
                         "the default-seed result (auto = compare on seed replicates)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--tissue_mask", default="",
                    help="npz; keep only mask-approved patches. MUST match the mask the "
                         "ABMIL checkpoints were trained with, or the fold AUC "
                         "reconstruction guard will fire.")
    ap.add_argument("--auc_tol_scale", type=float, default=1.0,
                    help="multiplier on the fold-reconstruction tolerance "
                         "0.30/sqrt(n+ n-). The reload path disagrees with the "
                         "training-time evaluation by ~0.01 AUC in every cohort; that "
                         "sits under the tolerance for small folds and over it for large "
                         "ones, so a pooled cohort can fail where its parts passed. "
                         "Recorded in the output json as auc_tol_scale.")
    ap.add_argument("--allow_probe_fail", action="store_true",
                    help="downgrade the held-out probe guard to a warning. For "
                         "diagnosing a guard failure only -- never for a reported run.")
    ap.add_argument("--only_factors", default="",
                    help="comma-separated subset to erase. The per-factor erasers are "
                         "independent -- shared fold covariance, independent directions, "
                         "and the patch sampling that fixes the covariance does not "
                         "depend on the factor count -- so a subset run reproduces those "
                         "columns of a full run. Suffixes its own outputs.")
    ap.add_argument("--pol_min_auc", type=float, default=POL_MIN_AUC_DEFAULT,
                    help="drop polarity factors below this mean probe AUC; 0.0 keeps all "
                         "eight eligible ones, which is the primary analysis")
    ap.add_argument("--directions", choices=("retrieval", "polarity", "bootstrap"),
                    default="retrieval",
                    help="retrieval: per-patch factor score from top-10 literature "
                         "neighbours, whose denominator counts caption-silent panels as "
                         "negatives. polarity: directions fitted on explicit "
                         "present-versus-absent panels, prespecified factor set.")
    ap.add_argument("--target", default="relapse",
                    help="relapse (the original task) or a morphology target from "
                         "AbmilMorphTargets/train_target.py")
    ap.add_argument("--cohort", choices=["full", "common"], default="full",
                    help="VisioMel slide set; ignored when --cohort_name is not visiomel")
    ap.add_argument("--cohort_name", default="visiomel", choices=["visiomel", "coad", "read", "coadread", "coad2read"],
                    help="visiomel keeps the original code path; coad/read use cohorts.py")
    ap.add_argument("--ckpt_dir", default=CKPT_DIR)
    a = ap.parse_args()
    OUT, PILOT, POLDIR = a.out, a.checkpoints, a.directions_dir
    CKPT_DIR = f'{PILOT}/checkpoints'
    ALL_CSV, ROOT, RAW = a.labels, a.work, a.raw_slides
    __import__('os').makedirs(OUT, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]
    ssfx = "" if a.train_seed == TRAIN_SEED_DEFAULT else f"_seed{a.train_seed}"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(SEED)
    d = a.in_dim

    # ---- cohort, folds, checkpoints (same reconstruction as score_all_folds.py) ----
    if a.cohort_name != "visiomel":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import cohorts as _co
        _c = _co.get(a.cohort_name)
        if a.target not in _c.tasks:
            sys.exit(f"--target {a.target!r} not valid for {a.cohort_name}; choose {_c.tasks}")
        _fm = _c.fold_map(); _lab = _c.labels(a.target)
        train_items = [(str(_c.feat_path(s_, a.encoder)), _lab[s_])
                       for s_ in _c.labelled(a.target) if s_ in _fm]
        test_items = []
    else:
        feat_index = build_feat_index(a.feat_dir)
        train_items, test_items = load_split_items(TRAIN_CSV, ALL_CSV, feat_index)
    items = train_items + test_items
    csfx = "" if a.cohort == "full" else "_common"
    dsfx = ("" if a.directions == "retrieval"
            else "_boot" if a.directions == "bootstrap"
            else "_pol8" if a.pol_min_auc <= 0 else "_polarity")
    if a.only_factors:
        dsfx += "only" + "".join(w[0] for f in a.only_factors.split(",")
                                 for w in f.split("_"))
    tsfx = "" if a.target == "relapse" else f"_{a.target}"
    multi = a.target == "breslow4way"
    if a.target == "relapse":
        assert len(items) == 1883, len(items)
        y_all = np.array([lbl for _, lbl in items])
        # the original relapse pilot writes <enc>_fold<N>, but train_target.py writes
        # <enc>_<target>_fold<N> for every target including relapse, so the common-cohort
        # relapse models carry the target in their name too
        name = (f"{a.encoder}_fold{{fold}}{ssfx}{a.tag}" if a.cohort == "full"
                else f"{a.encoder}_relapse_fold{{fold}}{ssfx}_common{a.tag}")
    else:
        # relabel with the morphology target, reusing train_target.py so the label and
        # fold definitions cannot drift between training and intervention
        if a.cohort_name == "visiomel":
            sys.path.insert(0, f"{PACE_CODE}/probes/sensitivity/abmil_training")
            import train_target as tt
            lab = tt.labels_for(a.target)
            items = [(p, lab[_sid(p)]) for p, _ in items if lab.get(_sid(p)) is not None]
        y_all = np.array([lbl for _, lbl in items])
        _cn = "" if a.cohort_name == "visiomel" else f"_{a.cohort_name}"
        name = f"{a.encoder}{_cn}_{a.target}_fold{{fold}}{ssfx}{csfx}{a.tag}"
    if a.cohort_name != "visiomel":
        fmap = _fm
        items = [(p, l) for p, l in items if _sid(p) in fmap]
        y_all = np.array([l for _, l in items])
        splits = None
    elif a.cohort == "common":
        sys.path.insert(0, f"{PACE_CODE}/probes/sensitivity/abmil_training")
        import train_target as tt
        fmap = tt.common_fold_map()
        items = [(p, l) for p, l in items if _sid(p) in fmap]
        y_all = np.array([l for _, l in items])
        splits = None
    else:
        skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=FOLD_SEED)
        splits = list(skf.split(np.zeros(len(items)), y_all))
    nc = int(y_all.max()) + 1 if multi else 1
    if multi:
        sys.path.insert(0, f"{PACE_CODE}/probes/sensitivity/abmil_training")
        from model_multi import ABMILMulti
    models, fold_of, logged = {}, {}, {}
    if a.cohort == "common":
        for p, _ in items:
            fold_of[p] = fmap[_sid(p)]
    for fold in range(1, FOLDS + 1):
        stem = name.format(fold=fold)
        if multi:
            m = ABMILMulti(in_dim=d, n_classes=nc).to(dev)
        else:
            m = ABMIL(in_dim=d).to(dev)
        m.load_state_dict(torch.load(f"{a.ckpt_dir}/{stem}.pt",
                                     map_location=dev, weights_only=False))
        models[fold] = m.eval()
        logged[fold] = json.load(open(f"{a.ckpt_dir}/{stem}.json"))["val_auc"]
        if splits is not None:
            for i in splits[fold - 1][1]:
                fold_of[items[i][0]] = fold

    if a.directions == "bootstrap":
        # Every bootstrap replicate of every factor is just another column of Wdir. The
        # covariance, its eigendecomposition and the feature pass are shared across all of
        # them -- only Sigma_xz carries a per-direction column -- so B replicates cost one
        # pass, not B. See bootstrap_directions.py for how the directions are refitted.
        BOOT = a.bootstrap_directions
        bz = np.load(BOOT)
        keys = sorted(k for k in bz.files if k.startswith(f"{a.encoder}|"))
        assert keys, f"no bootstrap directions for {a.encoder} in {BOOT}"
        factors = [k.split("|", 1)[1].replace("|", "__") for k in keys]
        Wdir = np.stack([bz[k] for k in keys], 1).astype(np.float64)
        assert Wdir.shape[0] == d, (Wdir.shape, d)
        pf = None
        print(f"bootstrap directions: {len(factors)} columns for {a.encoder}", flush=True)
    elif a.directions == "polarity":
        # z = w.x for each prespecified direction, so Sigma_xz = Sigma_xx w and the
        # rank-one eraser below is unchanged; only the direction's source differs.
        pol = json.load(open(f"{POLDIR}/polarity_directions.json"))
        keep = [f for f in pol["factors"]
                if np.mean([pol["auc"][e][f]["auc"] for e in pol["encoders"]])
                >= a.pol_min_auc]
        npz = np.load(f"{POLDIR}/polarity_directions.npz")
        if a.only_factors:
            want = [f.strip() for f in a.only_factors.split(",")]
            miss = [f for f in want if f not in keep]
            assert not miss, f"unknown factors {miss}; available {keep}"
            keep = [f for f in keep if f in want]     # keep the canonical order
        factors = keep
        Wdir = np.stack([npz[f"{a.encoder}|{f}"] for f in factors], 1).astype(np.float64)
        assert Wdir.shape[0] == d, (Wdir.shape, d)
        pf = None
        print(f"polarity directions: {len(factors)} factors "
              f"(mean polarity AUC >= {a.pol_min_auc}), excluded "
              f"{sorted(set(pol['factors'])-set(keep)) or 'none'}", flush=True)
    else:
        # the published patch_factors files cover VisioMel and the 16 vision encoders;
        # every other cohort/encoder is scored into a cohort-tagged file of the same shape
        _pfp = f"{PILOT}/{a.encoder}_patch_factors_{a.cohort_name}.h5"
        if not os.path.exists(_pfp):
            _pfp = f"{PILOT}/{a.encoder}_patch_factors.h5"
        pf = h5py.File(_pfp, "r")
        factors = [s.decode() if isinstance(s, bytes) else str(s)
                   for s in pf.attrs["factors"]]
        Wdir = None
    nf = len(factors)
    stem_of = {p: _sid(p) for p, _ in items}
    # ---- glass-out: the checkpoints were trained on mask-approved patches only, so
    # every forward pass here must see the same patches or the AUC guard fires.
    TKEEP = None
    if a.tissue_mask:
        _tm = np.load(a.tissue_mask, allow_pickle=True)
        _ts = [str(x) for x in _tm["stems"]]
        _miss = [s_ for s_ in stem_of.values() if s_ not in set(_ts)]
        assert not _miss, f"tissue mask missing {len(_miss)} slides, e.g. {_miss[:3]}"
        _toff = np.r_[0, np.cumsum(_tm["npatch"])]
        _need = set(stem_of.values())
        TKEEP = {s_: np.where(~_tm["background"][_toff[j]:_toff[j + 1]])[0]
                 for j, s_ in enumerate(_ts) if s_ in _need}
        print(f"tissue mask: {1 - _tm['background'].mean():.4f} of patches approved",
              flush=True)
    if pf is not None:
        missing = [s for s in stem_of.values() if s not in pf]
        assert not missing, f"{len(missing)} slides absent from patch_factors: {missing[:3]}"
    print(f"{a.encoder}: d={d}, {len(items)} slides, {nf} factors, alphas={alphas}, "
          f"train_seed={a.train_seed}", flush=True)

    # ---- pass 1: baseline logits (also verifies the fold reconstruction) + moments ----
    glob_m = moments(d, nf)
    val_m = {f: moments(d, nf) for f in range(1, FOLDS + 1)}
    base = np.zeros((len(items), nc)) if multi else np.zeros(len(items))
    chk_x, chk_z, chk_n = [], [], 0      # fold-1 TRAINING patches, for the erasure check
    for i, (path, _) in enumerate(items):
        with h5py.File(path, "r") as h:
            E = h["features"][:].astype(np.float32)
        kp = None if TKEEP is None else TKEEP[stem_of[path]]
        if kp is not None:
            E = E[kp]
        fold = fold_of[path]
        with torch.inference_mode():
            o = models[fold](torch.from_numpy(E).to(dev))
            base[i] = o.squeeze(0).cpu().numpy() if multi else float(o)
        # Wdir is applied to the already-masked E; the stored per-patch scores are
        # full-length, so they take the same index.
        Z = (E.astype(np.float64) @ Wdir) if Wdir is not None \
            else (pf[stem_of[path]]["sc"][:].astype(np.float64) if kp is None
                  else pf[stem_of[path]]["sc"][:].astype(np.float64)[kp])
        sel = rng.choice(len(E), min(a.fit_patches, len(E)), replace=False)
        Xd = E[sel].astype(np.float64)
        Zd = Z[sel]
        accumulate(glob_m, Xd, Zd)
        accumulate(val_m[fold], Xd, Zd)
        if fold != 1:
            # spread across every slide: a contiguous prefix of the cohort would carry
            # slide-level stain/batch structure that no per-patch erasure can remove,
            # and the check would fail for a reason unrelated to the eraser
            cs = sel[:CHECK_PER_SLIDE]
            chk_x.append(E[cs].copy())
            chk_z.append(Z[cs].astype(np.float32))
            chk_n += len(cs)
        if (i + 1) % 400 == 0:
            print(f"  moments {i+1}/{len(items)}", flush=True)
    for fold in range(1, FOLDS + 1):
        ix = [j for j, (p, _) in enumerate(items) if fold_of[p] == fold]
        auc = score(y_all[ix], base[ix], multi)
        dd = abs(auc - logged[fold])
        # A fixed 0.02 means different things per cohort: on a 28-slide READ fold one
        # swapped pair moves AUC by ~0.006, so it allows three swaps; on VisioMel's
        # 348-slide folds it allows five hundred. Observed deltas over 726 recorded
        # fold-checks scale as 1/sqrt(npos*nneg) -- max 0.0205 (READ), 0.0067 (COAD),
        # 0.0009 (VisioMel) -- so the tolerance follows the same law, with ~1.5x
        # headroom over the worst observed case in each cohort. This ADMITS the
        # marginal READ folds and TIGHTENS VisioMel from 0.02 to ~0.002.
        _yf = np.asarray(y_all)[ix]
        _np_, _nn_ = int((_yf == 1).sum()), int((_yf != 1).sum())
        tol = max(0.30 / max((_np_ * _nn_) ** 0.5, 1.0), 0.001) * a.auc_tol_scale
        print(f"  fold {fold}: reproduced {auc:.4f} logged {logged[fold]:.4f} "
              f"delta {dd:.4f} tol {tol:.4f}", flush=True)
        assert dd < tol, (f"fold {fold} AUC mismatch (delta {dd:.4f} >= tol {tol:.4f}, "
                          f"{_np_}+/{_nn_}-) -- do not trust this table")
    base_auc = score(y_all, base, multi)
    print(f"  baseline pooled OOF AUC {base_auc:.4f}\nFOLD ASSIGNMENT VERIFIED\n",
          flush=True)

    # ---- per-fold erasers on training moments only ----
    ers, diag = {}, {}
    for fold in range(1, FOLDS + 1):
        mu, zsd, sxz, A, W, Wp, rank = fit_eraser(sub(glob_m, val_m[fold]), nf)
        aa = (A ** 2).sum(0)
        U = Wp @ A                                    # (d, nf)
        G = W @ A                                     # (d, nf)
        # random controls: direction only -- the projection is scale invariant
        Ar = rng.standard_normal((d, a.n_random))
        Ar /= np.linalg.norm(Ar, axis=0, keepdims=True)
        W1 = models[fold].encoder[0].weight.detach()
        ers[fold] = {"mu": torch.from_numpy(mu).float().to(dev),
                     "DU": W1 @ torch.from_numpy(Wp @ A).float().to(dev),
                     "DUr": W1 @ torch.from_numpy(Wp @ Ar).float().to(dev),
                     "U": torch.from_numpy(U).float().to(dev),
                     "G": torch.from_numpy(G).float().to(dev),
                     "aa": torch.from_numpy(np.maximum(aa, 1e-30)).float().to(dev),
                     "Ur": torch.from_numpy(Wp @ Ar).float().to(dev),
                     "Gr": torch.from_numpy(W @ Ar).float().to(dev),
                     "aar": torch.from_numpy(
                         np.maximum((Ar ** 2).sum(0), 1e-30)).float().to(dev)}
        # exact residual decodability after erasing j: sqrt(1 - cos^2(a_j, a_k))
        An = A / np.maximum(np.linalg.norm(A, axis=0, keepdims=True), 1e-30)
        C = An.T @ An
        diag[fold] = {"cov_rank": rank, "z_sd": zsd.tolist(),
                      "R_multiple": (np.linalg.norm(A, axis=0)
                                     / np.maximum(zsd, 1e-30)).tolist(),
                      "cos_matrix": C.tolist(),
                      "retained_after_erasure": np.sqrt(
                          np.maximum(1.0 - C ** 2, 0.0)).tolist()}
        # numerical check of the guarantee: Cov(r(x), z_j) must vanish at alpha=1
        resid = []
        for j in range(nf):
            s = sxz[:, j] - (Wp @ A[:, j]) * float(A[:, j] @ A[:, j]) / aa[j]
            resid.append(float(np.linalg.norm(s) / max(np.linalg.norm(sxz[:, j]), 1e-30)))
        diag[fold]["residual_xz_norm"] = resid
        print(f"  fold {fold}: cov rank {rank}/{d}, max residual Cov(r(x),z) "
              f"{max(resid):.2e}", flush=True)
    worst_xz = max(max(diag[f]["residual_xz_norm"]) for f in diag)
    assert worst_xz < XZ_RTOL, (
        f"Sigma_xz residual {worst_xz:.2e} >= {XZ_RTOL}: too much of the cross-covariance "
        "lies outside the retained eigenspace for erasure to be meaningful")

    # The algebra above only proves the rank truncation kept Sigma_xz. What actually gets
    # reported depends on the torch path in pass 2, so run THAT on held-out fold-1
    # training patches and check no least-squares probe recovers the factor. R_before is
    # the multiple correlation of z_j on the raw embedding, R_after on the erased one.
    # The eraser is a function of the features, the factor scores and the fold split --
    # none of which depend on the ABMIL training seed, but ALL of which depend on the
    # target and the cohort (1883 relapse slides vs 1741 common ones, and different fold
    # partitions). The reference must therefore be the default-seed run of the SAME
    # target and cohort, not the relapse one. A seed replicate rebuilds a bit-identical
    # eraser to that run, which was already verified with the held-out probe. Re-running that probe costs 69 least-squares fits on ~21k x d
    # matrices per job; comparing the eraser diagnostics to the stored default-seed values
    # is free and is a STRICTER check, because it would catch any drift in the fit itself.
    do_probe = a.probe == "run" or (a.probe == "auto" and not ssfx)
    # The reference must be the SAME run at the default seed: same cohort, same
    # target, same tissue masking. Leaving the cohort name and the tag out compared a
    # glass-out replicate against the glass-IN default run, whose eraser legitimately
    # differs because it is fitted on different patches, and the guard then fired on
    # that difference rather than on any seed dependence.
    _cnsfx = "" if a.cohort_name == "visiomel" else f"_{a.cohort_name}"
    _tagsfx = ((a.tag if a.tag.startswith("_") else f"_{a.tag}") if a.tag else "")
    ref_path = f"{OUT}/{a.encoder}{_cnsfx}{tsfx}{csfx}{dsfx}{_tagsfx}_leace.json"
    if not do_probe and os.path.exists(ref_path):
        ref = json.load(open(ref_path))
        c_new = np.array(diag[1]["cos_matrix"])
        d_cos = float(np.abs(np.array(ref["cos_matrix_fold1"]) - c_new).max())
        # the stored value is the mean over folds, so aggregate the same way or the
        # comparison measures between-fold variation instead of seed dependence
        r_new = np.array([np.mean([diag[fd]["R_multiple"][j] for fd in diag])
                          for j in range(nf)])
        r_ref = np.array([ref["per_factor"][f]["R_multiple"] for f in factors])
        d_r = float(np.abs(r_new - r_ref).max())
        print(f"  eraser vs default-seed run: max |dcos| {d_cos:.2e}, "
              f"max |dR| {d_r:.2e}", flush=True)
        assert d_cos < 1e-6 and d_r < 1e-6, (
            "eraser differs from the default-seed run although it must not depend on the "
            f"training seed (dcos={d_cos:.2e}, dR={d_r:.2e}) -- refusing to report")
        print("ERASURE GUARANTEE VERIFIED (algebra + match to probe-verified run)\n",
              flush=True)
        rb = ref.get("probe_R_raw"); ra = ref.get("probe_R_erased")
        rnull = ref.get("probe_R_shuffled")
        n_chk = ref.get("probe_n_patches", 0)
        probe_source = f"inherited from {os.path.basename(ref_path)}"
        chk_x, chk_z = [], []
    elif not do_probe:
        print(f"  no default-seed reference at {ref_path}; running the probe", flush=True)
        do_probe = True
    if do_probe:
      probe_source = "measured in this run"
      Xc_ = np.concatenate(chk_x)
      Zc_ = np.concatenate(chk_z)
      e1 = ers[1]
      Xt = torch.from_numpy(Xc_).float().to(dev)
      P1 = (Xt - e1["mu"]) @ e1["G"] / e1["aa"]
      # OUT-OF-SAMPLE probe. A least-squares probe with d free parameters scores R ~
      # sqrt(d/n) in-sample on pure noise (0.28 at d=1536, n=20k), so an in-sample check
      # cannot distinguish successful erasure from overfitting. Fit on half the patches,
      # score on the other half, and calibrate against a shuffled-label floor.
      rs = np.random.default_rng(SEED + 1)
      perm = rs.permutation(len(Xc_))
      tr, te = perm[:len(perm) // 2], perm[len(perm) // 2:]

      def probe(Xm, z):
          b = np.linalg.lstsq(np.c_[Xm[tr], np.ones(len(tr))], z[tr], rcond=None)[0]
          pr = np.c_[Xm[te], np.ones(len(te))] @ b
          return 0.0 if pr.std() < 1e-12 else float(abs(np.corrcoef(pr, z[te])[0, 1]))

      Xr = Xc_.astype(np.float64)
      rb, ra, rnull = [], [], []
      for j in range(nf):
          z = Zc_[:, j].astype(np.float64)
          if z.std() < 1e-9:
              rb.append(0.0); ra.append(0.0); rnull.append(0.0); continue
          Xe = (Xt - torch.outer(P1[:, j], e1["U"][:, j])).cpu().numpy().astype(np.float64)
          rb.append(probe(Xr, z))
          ra.append(probe(Xe, z))
          rnull.append(probe(Xr, rs.permutation(z)))
      floor = float(np.mean(rnull))
      print(f"  out-of-sample probe, {len(Xc_)} patches over "
            f"{len(chk_x)} slides (fold-1 eraser):")
      print(f"    R(z | raw x)       mean {np.mean(rb):.3f}  max {np.max(rb):.3f}")
      print(f"    R(z | erased x)    mean {np.mean(ra):.3f}  max {np.max(ra):.3f}")
      print(f"    R(shuffled z)      mean {floor:.3f}  max {np.max(rnull):.3f}  <- floor")
      thresh = max(0.15, 3.0 * max(floor, 0.01))
      msg = (f"a linear probe still recovers a factor after erasure (max R={np.max(ra):.3f} "
             f">= {thresh:.3f}) -- the torch erasure path is wrong, refusing to report")
      if a.allow_probe_fail:
          if np.max(ra) >= thresh:
              print(f"  WARNING, GUARD BYPASSED: {msg}", flush=True)
      else:
          assert np.max(ra) < thresh, msg
      n_chk = len(Xc_)
      print("ERASURE GUARANTEE VERIFIED (algebra + held-out probe)\n", flush=True)

    # ---- pass 2: erased logits for every factor x alpha, plus random controls ----
    L = (np.zeros((len(items), nf, len(alphas), nc), np.float32) if multi
         else np.zeros((len(items), nf, len(alphas)), np.float32))
    Lr = (np.zeros((len(items), a.n_random, nc), np.float32) if multi
          else np.zeros((len(items), a.n_random), np.float32))
    for i, (path, _) in enumerate(items):
        with h5py.File(path, "r") as h:
            _Ef = h["features"][:].astype(np.float32)
        if TKEEP is not None:
            _Ef = _Ef[TKEEP[stem_of[path]]]
        E = torch.from_numpy(_Ef).to(dev)
        e = ers[fold_of[path]]
        mdl = models[fold_of[path]]
        with torch.inference_mode():
            pre = mdl.encoder[0](E)                          # (N, hidden)
            if i == 0:
                assert float(torch.abs(finish_forward(mdl, pre)
                                       - mdl(E).squeeze(0)).max()) < 1e-4, \
                    "finish_forward does not reproduce ABMIL.forward -- refusing to run"
            Xc = E - e["mu"]
            P = (Xc @ e["G"]) / e["aa"]                      # (N, nf)
            for j in range(nf):
                D = torch.outer(P[:, j], e["DU"][:, j])      # (N, hidden), not (N, d)
                for k, al in enumerate(alphas):
                    v = finish_forward(mdl, pre - al * D)
                    L[i, j, k] = v.cpu().numpy() if multi else float(v)
            Pr = (Xc @ e["Gr"]) / e["aar"]
            for r in range(a.n_random):
                v = finish_forward(mdl, pre - torch.outer(Pr[:, r], e["DUr"][:, r]))
                Lr[i, r] = v.cpu().numpy() if multi else float(v)
            del pre, Xc, P, Pr
        if (i + 1) % 200 == 0:
            print(f"  erase {i+1}/{len(items)}", flush=True)
    if pf is not None:
        pf.close()

    # ---- report ----
    # For the 4-way head "positive"/"negative" is not defined, so the signed logit
    # summaries are reported on the top Breslow bin against the rest; the AUC drop is
    # the quantity the paper uses and is unaffected.
    pos, neg = (y_all == nc - 1, y_all != nc - 1) if multi else (y_all == 1, y_all == 0)
    res = {}
    print(f"\n{'factor':<34}{'sd':>7}{'dAUC@1':>9}{'dlogit+':>9}{'dlogit-':>9}{'flag':>6}")
    for j, f in enumerate(factors):
        zsd = float(np.mean([diag[fd]["z_sd"][j] for fd in diag]))
        row = {"z_sd": zsd, "low_variance": zsd < MIN_FACTOR_SD,
               "R_multiple": float(np.mean([diag[fd]["R_multiple"][j] for fd in diag])),
               "by_alpha": {}}
        for k, al in enumerate(alphas):
            dl = L[:, j, k] - base
            if multi:                       # collapse the class axis for logit summaries
                dl = dl[np.arange(len(dl)), y_all]
            au = score(y_all, L[:, j, k], multi)
            row["by_alpha"][str(al)] = {
                "auc": au,
                "d_auc": au - base_auc,
                "d_logit_mean": float(dl.mean()),
                "d_logit_relapse_pos": float(dl[pos].mean()),
                "d_logit_relapse_neg": float(dl[neg].mean()),
                "d_logit_abs_mean": float(np.abs(dl).mean())}
        top = row["by_alpha"][str(alphas[-1])]
        res[f] = row
        print(f"{f:<34}{zsd:>7.3f}{top['d_auc']:>9.4f}"
              f"{top['d_logit_relapse_pos']:>9.4f}{top['d_logit_relapse_neg']:>9.4f}"
              f"{'  LOWVAR' if row['low_variance'] else '':>6}")

    rauc = [score(y_all, Lr[:, r], multi) for r in range(a.n_random)]
    # collapse to the true-class logit for multi, matching d_logit_abs_mean above --
    # otherwise the band averages nc classes while the factor effect averages one
    rdl = [float(np.abs((Lr[:, r] - base)[np.arange(len(y_all)), y_all]
                        if multi else Lr[:, r] - base).mean())
           for r in range(a.n_random)]
    print(f"\nrandom-direction control ({a.n_random} dirs, alpha=1):")
    print(f"  d_auc      mean {np.mean(rauc)-base_auc:+.4f}  "
          f"range {min(rauc)-base_auc:+.4f}..{max(rauc)-base_auc:+.4f}")
    print(f"  |d_logit|  mean {np.mean(rdl):.4f}  range {min(rdl):.4f}..{max(rdl):.4f}")
    print("  a factor effect must exceed this band to mean anything")

    real = [f for f in factors if not res[f]["low_variance"]]
    print(f"\n{len(real)}/{nf} factors clear sd >= {MIN_FACTOR_SD}; "
          f"{nf-len(real)} flagged LOWVAR (direction fitted on near-zero signal)")

    # --tag carries its own leading underscore (it is also appended to the checkpoint
    # stem, which is "..._common_tis"), so do not add a second one.
    # COAD and READ share the target names li/n, so without the cohort the two
    # cohorts write the SAME file and silently overwrite each other. VisioMel keeps
    # its historic naming (empty suffix) so existing results stay valid.
    cnsfx = "" if a.cohort_name == "visiomel" else f"_{a.cohort_name}"
    tag = cnsfx + tsfx + csfx + dsfx + ssfx + ((a.tag if a.tag.startswith("_")
                                        else f"_{a.tag}") if a.tag else "")
    os.makedirs(OUT, exist_ok=True)
    json.dump({"encoder": a.encoder, "in_dim": d, "alphas": alphas,
               "train_seed": a.train_seed, "target": a.target, "cohort": a.cohort,
               "multiclass": multi, "n_classes": nc, "n_slides": len(items),
               "baseline_auc": base_auc, "factors": factors, "per_factor": res,
               "random_control": {"auc": rauc, "d_auc": [r - base_auc for r in rauc],
                                  "abs_d_logit": rdl},
               "cov_rank": {str(f): diag[f]["cov_rank"] for f in diag},
               "cos_matrix_fold1": diag[1]["cos_matrix"],
               "retained_after_erasure_fold1": diag[1]["retained_after_erasure"],
               "max_residual_xz": worst_xz,
               "probe_R_raw": rb, "probe_R_erased": ra, "probe_R_shuffled": rnull,
               "probe_n_patches": n_chk, "probe_source": probe_source},
              open(f"{OUT}/{a.encoder}{tag}_leace.json", "w"), indent=1)
    np.savez_compressed(f"{OUT}/{a.encoder}{tag}_leace_logits.npz",
                        stems=np.array([stem_of[p] for p, _ in items]), y=y_all,
                        base=base, erased=L, random=Lr,
                        factors=np.array(factors), alphas=np.array(alphas))
    print(f"\n-> {OUT}/{a.encoder}{tag}_leace.json")
    print(f"-> {OUT}/{a.encoder}{tag}_leace_logits.npz")


if __name__ == "__main__":
    main()
