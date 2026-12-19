"""Shared data access for the COAD/READ study.

Patient bags: a fixed random subsample of at most MAXBAG patches from the union of the
patient's eligible slides (rng seed = crc32(patient)); identical across methods and encoders.
"""
import os
from pathlib import Path


def _dir(var):
    v = os.environ.get(var)
    if v is None:
        raise SystemExit(f"set ${var}")
    return Path(v)
import json
import zlib
from pathlib import Path

import h5py
import numpy as np
from sklearn.model_selection import StratifiedKFold

A = _dir("PACE_WORK")
STUDY = _dir("PACE_CBM") / "COAD_READ"
MAN = _dir("PACE_COHORTS")
OUT = _dir("PACE_CBM") / "COAD_READ/output"
MAXBAG, REPEATS, FOLDS = 8192, 5, 5
ENDPOINTS = {"li": ("lymphatic_invasion", "li_status"), "n": ("nodal_positive", "n_status")}
ENCODERS = ["dinov3", "gigapath", "hoptimus0", "kaiko-vit_base_patch16_224",
            "kaiko-vit_base_patch8_224", "kaiko-vit_small_patch16_224",
            "kaiko-vit_small_patch8_224", "lunit-vits8", "midnight12k", "phikon", "phikon_v2",
            "resnet50", "uni_v1", "uni_v2", "virchow", "virchow2"]


def manifest(cohort):
    return json.load(open(MAN / f"{cohort}_manifest.json"))


def matched(cohort, endpoint, encoders=ENCODERS):
    """`cohort` may be "joint": the pooled COAD+READ cohort for the fifth arm.

    The two frozen lists are concatenated COAD-then-READ, the same order build_joint_bag.py
    writes into joint_<enc>_meta.npz, so a patient's row in the joint bag matches its index
    here. They are disjoint (verified: 0 overlap on both endpoints), so pooling cannot
    double-count."""
    if cohort == "joint":
        pc, yc = matched("coad", endpoint, encoders)
        pr, yr = matched("read", endpoint, encoders)
        assert not (set(pc) & set(pr)), "COAD/READ overlap: joint cohort would double-count"
        return list(pc) + list(pr), np.concatenate([yc, yr])

    """Patients with a usable label and full feature coverage for every encoder in `encoders`.
    For COAD with the default encoders, the frozen list manifest/matched_coad_<ep>.json is used
    once it exists (written by freeze_and_launch.sh), so the cohort cannot drift."""
    key, st = ENDPOINTS[endpoint]
    m = manifest(cohort)
    frozen = MAN / f"matched_{cohort}_{endpoint}.json"
    if encoders == ENCODERS and frozen.exists():
        pats = json.load(open(frozen))["patients"]
        return pats, np.array([m[p][key] for p in pats], dtype=np.float32)
    pats = [p for p, v in sorted(m.items())
            if v[st] == "ok" and all(v["feature_coverage"][e] for e in encoders)]
    return pats, np.array([m[p][key] for p in pats], dtype=np.float32)


def bag(cohort, encoder, patient, m=None, tissue=True):
    """Return (features fp16 (n, d), coords (n, 2), slide index (n,), slide names).

    tissue=True restricts the sampling universe to patches inside the 2026-11-11 otsu
    tissue mask (holes removed, min_tissue_proportion 0.10) -- see database/masks/keep.
    The <=MAXBAG cap and the per-patient seeded RNG are unchanged; only the universe the
    sample is drawn from is smaller, so a patient still gets MAXBAG patches whenever it
    has that many TISSUE patches. tissue=False reproduces the frozen (glass-in) bags.
    """
    m = m or manifest(cohort)
    slides = m[patient]["slides_with_coords"]
    fdir = A / f"database/embeddings/TCGA/{cohort.upper()}/{encoder}"
    kdir = A / f"database/masks/keep/{cohort.upper()}"
    sizes, keep_idx = [], []
    for s in slides:
        if tissue:
            # the keep mask has one entry per patch, so it also gives the row count:
            # opening the feature file just to read .shape is a wasted weka metadata op
            idx = np.flatnonzero(np.load(kdir / f"{s}.npy"))
        else:
            with h5py.File(fdir / f"{s}.h5", "r") as h:
                idx = np.arange(h["features"].shape[0])
        keep_idx.append(idx); sizes.append(len(idx))
    tot = sum(sizes)
    rng = np.random.default_rng(zlib.crc32(patient.encode()))
    pick = np.sort(rng.choice(tot, min(MAXBAG, tot), replace=False))
    feats, coords, sidx, off = [], [], [], 0
    for k, (s, n) in enumerate(zip(slides, sizes)):
        loc = pick[(pick >= off) & (pick < off + n)] - off
        off += n
        if len(loc) == 0:
            continue
        loc = keep_idx[k][loc]                     # into the slide's own row order
        with h5py.File(fdir / f"{s}.h5", "r") as h:
            feats.append(h["features"][loc])       # read only the rows kept, not the whole slide
            coords.append(h["coords"][loc])
        sidx.append(np.full(len(loc), k))
    if not feats:
        raise ValueError(f"{patient}: no tissue patches")
    return np.concatenate(feats), np.concatenate(coords), np.concatenate(sidx), slides


RUN = "glassout_2026-11-11"          # every artifact of the glass-removed rerun carries this tag


def cache_path(cohort, encoder, tissue=True):
    """Glass-removed bags live in their OWN directory, tagged with RUN. The frozen glass-in
    caches in bags/ are 337 GB, are never written by this code path, and cannot be read as
    glass-removed by accident (the tissue flag is stored in the meta and checked on load)."""
    return OUT / (f"bags_{RUN}" if tissue else "bags") / f"{cohort}_{encoder}"


def build_cache(cohort, encoder, patients, tissue=True):
    """One-time per-encoder cache of the fixed bags (same rows as bag()): features fp16 in one
    .npy, plus coords, slide index and offsets. Workers memory-map it instead of re-reading
    every slide file. Written atomically; patients list stored for a consistency check."""
    base = cache_path(cohort, encoder, tissue)
    base.parent.mkdir(parents=True, exist_ok=True)
    m = manifest(cohort)
    out = [bag(cohort, encoder, p, m, tissue=tissue) for p in patients]
    off = np.cumsum([0] + [len(o[0]) for o in out])
    tmp = base.with_name("_tmp_" + base.name)
    np.save(f"{tmp}.npy", np.concatenate([o[0] for o in out]))
    np.savez(f"{tmp}_meta.npz", offsets=off, patients=np.array(patients),
             coords=np.concatenate([o[1] for o in out]), slide_idx=np.concatenate([o[2] for o in out]),
             tissue=np.array(tissue))
    Path(f"{tmp}_meta.npz").rename(f"{base}_meta.npz")
    Path(f"{tmp}.npy").rename(f"{base}.npy")


def load_bags(cohort, encoder, patients, tissue=True):
    """Fixed bags for `patients`, from the per-encoder cache (built on first use)."""
    base = cache_path(cohort, encoder, tissue)
    if not Path(f"{base}.npy").exists():
        build_cache(cohort, encoder, patients, tissue)
    meta = np.load(f"{base}_meta.npz")
    was = bool(meta["tissue"]) if "tissue" in meta.files else False   # pre-2026-11-11 caches are glass-in
    if was != bool(tissue):                        # cache built under the other rule
        raise ValueError(f"{base}: cache tissue={was}, asked tissue={tissue}")
    X = np.load(f"{base}.npy", mmap_mode="r")
    pos = {p: k for k, p in enumerate(meta["patients"])}
    off, co, si = meta["offsets"], meta["coords"], meta["slide_idx"]
    sel = [pos[p] for p in patients]                 # KeyError if the cache lacks a patient
    return ([X[off[k]:off[k + 1]] for k in sel], [co[off[k]:off[k + 1]] for k in sel],
            [si[off[k]:off[k + 1]] for k in sel])


def folds(y):
    out = []
    for r in range(REPEATS):
        skf = StratifiedKFold(FOLDS, shuffle=True, random_state=r)
        for f, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
            out.append((r, f, tr, te))
    return out
