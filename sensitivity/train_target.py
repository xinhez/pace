"""Train ABMIL to predict a MORPHOLOGY target (ulceration, Breslow) rather than relapse.

    python train_target.py --encoder uni_v2 --feat_dir ... --in_dim 1536 \
        --target ulceration --fold 1

Relapse saturates: all 16 encoders land in 0.787-0.807 and 40 of 120 pair orderings
reverse across seeds, because the achievable signal is essentially tumour depth. Breslow
and ulceration are morphology recorded from the same slide, so they have real signal and
one of them -- ulceration -- IS one of the 23 factors, which makes factor reliance directly
testable instead of inferred.

ISOLATION. This round writes only under the output directory. Checkpoints are named
<encoder>_<target>_fold<N>[_seed<S>].pt, which cannot collide with the relapse round's
<encoder>_fold<N>[_seed<S>].pt even if the directories were ever merged. Nothing here
reads or writes AbmilTaskContrastPilot.

COHORT. Each target excludes slides whose label is missing (48 for Breslow, 118 for
ulceration), so the cohort differs from the relapse round and the folds are NOT the same
partition. Missingness is informative -- slides without a recorded Breslow relapse at 2.1%
against 17.4% -- so these results describe the labelled subset and must say so.

Architecture, optimiser and pos_weight are inherited unchanged from VisioMel/src so the
comparison to the relapse round is like for like.
"""
from paths import PACE_CODE
import argparse
import csv
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, cohen_kappa_score

sys.path.insert(0, str(PACE_CODE / "probes/sensitivity/abmil_model"))
from src.dataset import build_feat_index, load_split_items, preload_features  # noqa: E402
from src.engine import train_epoch, evaluate  # noqa: E402
from src.model import ABMIL  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_multi import ABMILMulti, train_epoch_multi, evaluate_multi  # noqa: E402



def _sid(path):
    """Case id from a feature path. VisioMel stems contain no dot, so this is the same as
    the old basename.split(".")[0]; TCGA slide ids DO contain dots (…DX1.8923A151-…), and
    splitting on the first dot truncated them so nothing matched the fold map."""
    import os as _os
    return _os.path.splitext(_os.path.basename(path))[0]


_FI_CODE = str(PACE_CODE / "sensitivity")   # cohorts.py lives here
CLIN = None        # --labels
TRAIN_CSV = None   # --train_labels
ALL_CSV = None     # --labels
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{HERE}/output/checkpoints"

EPOCHS, LR, WD, HIDDEN, ATTN_DIM, DROPOUT = 30, 1e-4, 1e-5, 256, 128, 0.25
FOLDS, FOLD_SEED, EVAL_EVERY, SEED = 5, 15213, 5, 15213
BRES = {"<1": 0, "[1 : 2[": 1, "[2 : 4[": 2, ">=4": 3}


def common_fold_map():
    """Slide stem -> fold 1..5, computed ONCE on the common cohort and shared by every
    target, so the same slide is held out for ulceration, Breslow and relapse alike.

    Stratification is on the joint (relapse, ulcerated, Breslow bin) cell -- 16 strata.
    One partition has to serve every target, so balancing any single one would unbalance
    the rest. The 4-way Breslow bin is used rather than a cut because the bin determines
    all three cumulative cuts at once: stratifying on >=2mm alone left >=1mm spanning
    0.514-0.570 across folds, which the bin reduces to 0.546-0.552.

    One cell (relapse and ulcerated at <1mm) has a single member and lands in one fold
    arbitrarily; that is the correct behaviour for an n=1 stratum and sklearn warns about
    it. Depends on nothing but the clinical table and FOLD_SEED, so every job
    reconstructs the identical map without a shared file.
    """
    rows = {}
    for r in csv.DictReader(open(CLIN), delimiter=";"):
        s = r["filename"].replace(".tif", "")
        b = BRES.get(r["breslow"])
        u = {"YES": 1, "NO": 0}.get(r["ulceration"])
        rel = {"YES": 1, "NO": 0}.get(r["global_relapse"])
        if b is None or u is None or rel is None:
            continue
        rows[s] = (rel, u, b)
    stems = sorted(rows)
    strata = np.array([rows[s][0] * 8 + rows[s][1] * 4 + rows[s][2] for s in stems])
    skf = StratifiedKFold(FOLDS, shuffle=True, random_state=FOLD_SEED)
    out = {}
    for k, (_, va) in enumerate(skf.split(np.zeros(len(stems)), strata), 1):
        for i in va:
            out[stems[i]] = k
    return out


def labels_for(target):
    """Binary label per slide stem, or None where the target is not recorded.

    Breslow is ordinal with four recorded bins (<1, 1-2, 2-4, >=4 mm), and the three
    CUMULATIVE cutpoints together carry the same information as a four-way label while
    keeping the inherited single-output BCE head, so L = AUC - AUC(erased) stays defined
    and comparable to the relapse round. A four-way softmax would need a different head and
    loss, would break that comparability, and would treat <1 mm and >=4 mm as equally
    different from 1-2 mm when the scale is ordinal.

    Reporting all three cutpoints also removes the threshold-selection problem entirely:
    >=1 mm is the T1/T2 and sentinel-node-biopsy boundary, >=2 mm scored higher in a pilot
    (0.834 vs 0.798 from mean-pooled factor scores), and >=4 mm is the T4 boundary. With
    all three reported there is nothing left to choose.
    """
    out = {}
    for r in csv.DictReader(open(CLIN), delimiter=";"):
        s = r["filename"].replace(".tif", "")
        if target == "relapse":
            # the original endpoint, retrained here on the COMMON cohort and the shared
            # fold map so it forms the third column of the cross-task comparison; the
            # full-cohort relapse models live in AbmilTaskContrastPilot and are unchanged
            v = {"YES": 1, "NO": 0}.get(r["global_relapse"])
        elif target == "ulceration":
            v = {"YES": 1, "NO": 0}.get(r["ulceration"])
        elif target == "breslow1":
            b = BRES.get(r["breslow"])
            v = None if b is None else int(b >= 1)
        elif target == "breslow2":
            b = BRES.get(r["breslow"])
            v = None if b is None else int(b >= 2)
        elif target == "breslow4":
            b = BRES.get(r["breslow"])
            v = None if b is None else int(b >= 3)      # bin 3 is the ">=4 mm" bin
        elif target == "breslow4way":
            v = BRES.get(r["breslow"])                  # 0..3, the ordinal bin itself
        else:
            raise SystemExit(f"unknown target {target}")
        out[s] = v
    return out


_CACHE = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="clinical variables CSV")
    ap.add_argument("--train_labels", required=True, help="training labels CSV")
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--feat_dir", required=True)
    ap.add_argument("--in_dim", type=int, required=True)
    # VisioMel targets keep their original validated list; other cohorts declare their
    # own tasks in cohorts.py, so the choice set depends on --cohort_name and is checked
    # after parsing rather than by argparse.
    ap.add_argument("--target", required=True)
    ap.add_argument("--fold", type=int, required=True,
                    help="single fold, or -1 with --folds/--seeds to loop in-process")
    ap.add_argument("--folds", default="", help="e.g. 1,2,3,4,5 -- loop, sharing one preload")
    ap.add_argument("--targets", default="",
                    help="e.g. relapse,ulceration,breslow2 -- loop IN-PROCESS over tasks, "
                         "sharing ONE feature cache. The cohort and fold map are identical "
                         "across a cohort's tasks, so three separate processes would each "
                         "hold their own copy of the same ~113 GB VisioMel cache.")
    ap.add_argument("--seeds", default="", help="e.g. 15213,20260917,31415926")
    ap.add_argument("--cohort", choices=["full", "common"], default="full",
                    help="'common' restricts to slides with relapse, ulceration AND "
                         "Breslow recorded, and uses ONE fold map shared by every "
                         "target so a reliance profile on one task is comparable "
                         "with another")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--cohort_name", default="visiomel",
                    choices=["visiomel", "coad", "read", "coadread", "coad2read"],
                    help="visiomel keeps the original VisioMel code path byte-for-byte; "
                         "coad/read route labels and folds through cohorts.py")
    ap.add_argument("--tissue_mask", default="",
                    help="npz with background/npatch/stems; drops glass patches from every "
                         "bag before training and evaluation. Checkpoints get a _tis suffix "
                         "so glass-in models are never overwritten.")
    a = ap.parse_args()
    global CLIN, ALL_CSV, TRAIN_CSV
    CLIN = ALL_CSV = a.labels
    TRAIN_CSV = a.train_labels
    tl = [t.strip() for t in a.targets.split(",") if t.strip()] or [a.target]
    if a.folds or a.seeds:
        import itertools, copy
        fl = [int(x) for x in (a.folds or str(a.fold)).split(",")]
        sl = [int(x) for x in (a.seeds or str(a.seed)).split(",")]
        for fd, sd in itertools.product(fl, sl):
            b = copy.copy(a); b.fold, b.folds, b.seed, b.seeds = fd, "", sd, ""
            for _t in tl:
                b.target = _t
                _run(b)
        return
    _run(a)


def _run(a):
    os.makedirs(OUT, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed)
    torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sfx = "" if a.seed == SEED else f"_seed{a.seed}"
    csfx = "" if a.cohort == "full" else "_common"
    tsfx = "_tis" if a.tissue_mask else ""
    # COAD and READ share task names ("li", "n"), so the cohort MUST be in the filename
    # or training one would overwrite the other. VisioMel keeps its historical name.
    _cn = "" if a.cohort_name == "visiomel" else f"_{a.cohort_name}"
    ckpt = f"{OUT}/{a.encoder}{_cn}_{a.target}_fold{a.fold}{sfx}{csfx}{tsfx}.pt"
    meta_p = ckpt.replace(".pt", ".json")
    if os.path.exists(meta_p):
        print(f"exists, skipping: {meta_p}"); return

    _VM_TARGETS = ["relapse", "ulceration", "breslow1", "breslow2", "breslow4", "breslow4way"]
    if a.cohort_name == "visiomel":
        if a.target not in _VM_TARGETS:
            sys.exit(f"--target {a.target!r} not valid for visiomel; choose from {_VM_TARGETS}")
        # untouched original path -- published  behaviour
        feat_index = build_feat_index(a.feat_dir)
        tr_items, te_items = load_split_items(TRAIN_CSV, ALL_CSV, feat_index)
        lab = labels_for(a.target)
        items = [(p, lab[os.path.basename(p).split(".")[0]])
                 for p, _ in tr_items + te_items
                 if lab.get(os.path.basename(p).split(".")[0]) is not None]
    else:
        # other cohorts: ids, labels and the shared fold map come from cohorts.py
        sys.path.insert(0, str(_FI_CODE))
        import cohorts as _co
        _c = _co.get(a.cohort_name)
        if a.target not in _c.tasks:
            sys.exit(f"--target {a.target!r} not valid for {a.cohort_name}; choose from {_c.tasks}")
        lab = _c.labels(a.target)
        items = [(str(_c.feat_path(s_, a.encoder)), lab[s_])
                 for s_ in _c.labelled(a.target)]
        missing = [p for p, _ in items if not os.path.exists(p)]
        if missing:
            sys.exit(f"ABORT {a.cohort_name}/{a.encoder}: {len(missing)} feature files absent, "
                     f"e.g. {missing[:2]}")
    y = np.array([l for _, l in items])
    if a.target == "breslow4way":
        print(f"{a.encoder} {a.target} fold {a.fold}: {len(items)} labelled slides, "
              f"bins {np.bincount(y).tolist()}", flush=True)
    else:
        print(f"{a.encoder} {a.target} fold {a.fold}: {len(items)} labelled slides, "
              f"{int(y.sum())} positive ({y.mean():.1%})", flush=True)

    if a.cohort == "common":
        if a.cohort_name == "visiomel":
            fmap = common_fold_map()
        else:
            sys.path.insert(0, str(_FI_CODE))
            import cohorts as _co
            fmap = _co.get(a.cohort_name).fold_map()
        items = [(p, l) for p, l in items
                 if _sid(p) in fmap]
        y = np.array([l for _, l in items])
        fo = np.array([fmap[_sid(p)] for p, _ in items])
        tr_idx = np.flatnonzero(fo != a.fold)
        va_idx = np.flatnonzero(fo == a.fold)
        print(f"  common cohort: {len(items)} slides, shared fold map, "
              f"val fold {a.fold} = {len(va_idx)}", flush=True)
    else:
        skf = StratifiedKFold(FOLDS, shuffle=True, random_state=FOLD_SEED)
        tr_idx, va_idx = list(skf.split(np.zeros(len(items)), y))[a.fold - 1]
    train_fold = [items[i] for i in tr_idx]
    val_fold = [items[i] for i in va_idx]

    multi = a.target == "breslow4way"
    nc = int(y.max()) + 1 if multi else 1
    if multi:
        model = ABMILMulti(in_dim=a.in_dim, hidden=HIDDEN, attn_dim=ATTN_DIM,
                           dropout=DROPOUT, n_classes=nc).to(dev)
    else:
        model = ABMIL(in_dim=a.in_dim, hidden=HIDDEN, attn_dim=ATTN_DIM,
                      dropout=DROPOUT).to(dev)
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    if multi:
        # inverse-frequency weights, the multiclass analogue of pos_weight = neg/pos
        cnt = np.bincount(y[tr_idx], minlength=nc).astype(np.float64)
        cw = torch.tensor(len(tr_idx) / (nc * np.maximum(cnt, 1)),
                          dtype=torch.float32, device=dev)
    else:
        pos = int(y[tr_idx].sum()); neg = len(tr_idx) - pos
        pos_weight = torch.tensor([neg / max(pos, 1)], device=dev)

    # Read every slide's features from weka ONCE instead of once per epoch. The h5
    # features are already float16 and _load_feats returns the whole array with no
    # subsampling or per-read randomness, so the cached tensors are bit-identical to the
    # re-read ones and the only randomness (random.shuffle over slide order) is seeded and
    # unaffected. Purely an I/O change: 30 epochs previously meant 30 full passes over the
    # cohort, ~390 GB of weka reads per fold.
    cache = _CACHE.get("c")
    fresh = cache is None
    if fresh:
        if a.tissue_mask:
            # MASK DURING LOAD, not after. Building the full cache and then dropping ~28%
            # of it pays 100% of the memory to keep 72%, and makes peak RSS the full
            # cohort width. Reading one slide, masking it, then storing keeps peak at one
            # slide above the final size.
            import h5py as _h5
            _tm = np.load(a.tissue_mask, allow_pickle=True)
            _off = np.r_[0, np.cumsum(_tm["npatch"])]
            _rows = {str(s_): (_off[j], _off[j + 1]) for j, s_ in enumerate(_tm["stems"])}
            _bg = _tm["background"]
            cache, _kept, _drop = {}, 0, 0
            for _p, _ in (train_fold + val_fold):
                if _p in cache:
                    continue
                with _h5.File(_p, "r") as _h:
                    _x = _h["features"][:]
                _st = _sid(_p)
                if _st not in _rows:
                    raise SystemExit(f"tissue mask has no entry for slide {_st}")
                _lo, _hi = _rows[_st]
                if _hi - _lo != len(_x):
                    raise SystemExit(f"{_st}: mask has {_hi-_lo} patches, bag has {len(_x)}")
                _k = ~_bg[_lo:_hi]
                if int(_k.sum()) < 20:
                    raise SystemExit(f"{_st}: only {int(_k.sum())} tissue patches")
                _drop += len(_x) - int(_k.sum()); _kept += int(_k.sum())
                cache[_p] = torch.from_numpy(_x[_k])
            print(f"  tissue mask applied at load: kept {_kept:,}, dropped {_drop:,} "
                  f"({_drop/(_kept+_drop):.1%} glass)", flush=True)
        else:
            cache = preload_features(train_fold + val_fold)
        _CACHE["c"] = cache

    if a.tissue_mask and fresh and False:   # applied at load above
        tm = np.load(a.tissue_mask, allow_pickle=True)
        t_stems = [str(x) for x in tm["stems"]]
        t_off = np.r_[0, np.cumsum(tm["npatch"])]
        t_bg = tm["background"]
        rows = {s_: (t_off[j], t_off[j + 1]) for j, s_ in enumerate(t_stems)}
        kept = dropped = 0
        for p_ in list(cache):
            st = _sid(p_)
            if st not in rows:
                raise SystemExit(f"tissue mask has no entry for slide {st}")
            lo, hi = rows[st]
            if hi - lo != len(cache[p_]):
                raise SystemExit(f"{st}: mask has {hi-lo} patches, bag has {len(cache[p_])}")
            keep = torch.from_numpy(~t_bg[lo:hi])
            if int(keep.sum()) < 20:
                raise SystemExit(f"{st}: only {int(keep.sum())} tissue patches")
            dropped += len(cache[p_]) - int(keep.sum()); kept += int(keep.sum())
            cache[p_] = cache[p_][keep]
        print(f"  tissue mask: kept {kept:,} patches, dropped {dropped:,} "
              f"({dropped/(kept+dropped):.1%} glass)", flush=True)

    best, best_kappa, t0 = -1.0, float("nan"), time.time()
    for ep in range(1, EPOCHS + 1):
        if multi:
            loss = train_epoch_multi(model, train_fold, opt, cw, dev)
        else:
            loss = train_epoch(model, train_fold, opt, pos_weight, dev, cache=cache)
        if ep % EVAL_EVERY == 0 or ep == EPOCHS:
            if multi:
                probs, labs = evaluate_multi(model, val_fold, dev)
                # macro one-vs-rest AUC: the multiclass analogue, so L = AUC - AUC(erased)
                # stays a scalar drop and remains comparable to the binary targets
                auc = roc_auc_score(labs, probs, multi_class="ovr", average="macro")
                # ordinal-aware companion: penalises confusing <1 mm with >=4 mm more than
                # adjacent bins, which macro AUC does not
                kappa = cohen_kappa_score(labs, probs.argmax(1), weights="quadratic")
            else:
                probs, labs = evaluate(model, val_fold, dev, cache=cache)
                auc = roc_auc_score(labs, probs)
            print(f"  epoch {ep:>2}  loss {loss:.4f}  val AUC {auc:.4f}", flush=True)
            if auc > best:
                best = auc
                if multi:
                    best_kappa = kappa   # must come from the SAME epoch as best
                torch.save(model.state_dict(), ckpt + ".part")
                os.replace(ckpt + ".part", ckpt)
    json.dump({"encoder": a.encoder, "target": a.target, "in_dim": a.in_dim,
               "fold": a.fold, "seed": a.seed, "fold_seed": FOLD_SEED,
               "n_labelled": len(items), "n_pos": int(y.sum()),
               "prevalence": float(y.mean()), "n_train": len(train_fold),
               "n_val": len(val_fold), "val_auc": best, "epochs": EPOCHS,
               "cohort": a.cohort,
               "multiclass": multi, "n_classes": nc,
               "val_quadratic_kappa": (None if best_kappa != best_kappa
                                       else float(best_kappa)),
               "lr": LR, "wd": WD, "hidden": HIDDEN, "attn_dim": ATTN_DIM,
               "dropout": DROPOUT, "wall_time_min": round((time.time()-t0)/60, 1)},
              open(meta_p, "w"), indent=1)
    print(f"best val AUC {best:.4f} -> {ckpt}", flush=True)


if __name__ == "__main__":
    main()
