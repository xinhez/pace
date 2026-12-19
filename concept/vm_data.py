"""VisioMel data access: the  common cohort, labels, the paper's fold map,
fixed <= 8,192-patch slide bags, and verified per-encoder memory-mapped caches.
Same API as COAD_READ/code/crc_data.py (matched, load_bags, folds, build_cache)."""
import os
from pathlib import Path


def _dir(var):
    v = os.environ.get(var)
    if v is None:
        raise SystemExit(f"set ${var}")
    return Path(v)
import csv
import zlib
from pathlib import Path

import h5py
import numpy as np
from sklearn.model_selection import StratifiedKFold

A = _dir("PACE_WORK")
STUDY = _dir("PACE_CBM") / "VisioMel"
OUT = _dir("PACE_CBM") / "VisioMel/output"
CLIN = _dir("PACE_LABELS") / "visiomel_clinical_variables.csv"
FEAT = _dir("PACE_EMBEDDINGS") / "VisioMel"
MAXBAG, FOLDS, FOLD_SEED = 8192, 5, 15213
RUN = "glassout_2026-11-11"      # tag for every artifact of the glass-removed rerun
KEEP = _dir("PACE_WORK") / "masks/keep/VisioMel"
CACHE_JOBS = 16          # parallel slide readers when building a cache (one slide in RAM each)
BRES = {"<1": 0, "[1 : 2[": 1, "[2 : 4[": 2, ">=4": 3}
ENDPOINTS = ["relapse", "ulceration", "breslow2"]
ENCODERS = ["dinov3", "gigapath", "hoptimus0", "kaiko-vit_base_patch16_224",
            "kaiko-vit_base_patch8_224", "kaiko-vit_small_patch16_224",
            "kaiko-vit_small_patch8_224", "lunit-vits8", "midnight12k", "phikon", "phikon_v2",
            "resnet50", "uni_v1", "uni_v2", "virchow", "virchow2"]


def _rows():
    rows = {}
    for r in csv.DictReader(open(CLIN), delimiter=";"):
        s = r["filename"].replace(".tif", "")
        b = BRES.get(r["breslow"])
        u = {"YES": 1, "NO": 0}.get(r["ulceration"])
        rel = {"YES": 1, "NO": 0}.get(r["global_relapse"])
        if b is None or u is None or rel is None:
            continue
        rows[s] = (rel, u, b)
    return rows


def matched(endpoint):
    """The 1,741-slide common cohort (sorted stems) and binary labels for `endpoint`."""
    rows = _rows()
    stems = sorted(rows)
    k = {"relapse": 0, "ulceration": 1}
    y = np.array([rows[s][k[endpoint]] if endpoint in k else int(rows[s][2] >= 2) for s in stems],
                 dtype=np.float32)
    return stems, y


def folds():
    """The paper's single shared partition (train_target.common_fold_map), as (0, f, tr, te)."""
    rows = _rows()
    stems = sorted(rows)
    strata = np.array([rows[s][0] * 8 + rows[s][1] * 4 + rows[s][2] for s in stems])
    skf = StratifiedKFold(FOLDS, shuffle=True, random_state=FOLD_SEED)
    return [(0, f, tr, te) for f, (tr, te) in enumerate(skf.split(np.zeros(len(stems)), strata))]


def coverage(encoder):
    stems, _ = matched("relapse")
    return all((FEAT / encoder / f"{s}.h5").exists() for s in stems)


def bag(encoder, stem, tissue=True):
    """tissue=True draws the <=MAXBAG sample from patches inside the 2026-11-11 otsu mask
    (holes removed, min_tissue_proportion 0.10). The cap and the per-slide seeded RNG are
    unchanged; only the universe sampled from is smaller. tissue=False = frozen behaviour."""
    with h5py.File(FEAT / encoder / f"{stem}.h5", "r") as h:
        n = h["features"].shape[0]
        if tissue:
            km = np.load(KEEP / f"{stem}.npy")
            if len(km) != n:
                raise ValueError(f"{stem}: keep mask {len(km)} != {n} patches")
            idx = np.flatnonzero(km)
        else:
            idx = np.arange(n)
        if len(idx) == 0:
            raise ValueError(f"{stem}: no tissue patches")
        pick = np.sort(np.random.default_rng(zlib.crc32(stem.encode()))
                       .choice(len(idx), min(MAXBAG, len(idx)), replace=False))
        loc = idx[pick]
        return h["features"][loc], h["coords"][loc]


def cache_path(encoder, tissue=True):
    """Glass-removed bags get their own tagged directory; the frozen bags/ are untouched."""
    return OUT / (f"bags_{RUN}" if tissue else "bags") / encoder


def build_cache(encoder, stems, tissue=True):
    """Stream the fixed bags into one disk-backed .npy (np.lib.format.open_memmap), one slide at a
    time, so peak RAM is about one slide rather than the whole cohort. Written under a temporary
    name and renamed into place only when complete."""
    base = cache_path(encoder, tissue)
    base.parent.mkdir(parents=True, exist_ok=True)
    sizes, dim, dtype = [], None, None
    for s in stems:
        with h5py.File(FEAT / encoder / f"{s}.h5", "r") as h:
            n = h["features"].shape[0]
            dim, dtype = h["features"].shape[1], h["features"].dtype
        # row count must match what bag() returns: with the tissue mask the universe is
        # the KEPT patches, so a slide can contribute fewer than MAXBAG rows.
        avail = int(np.load(KEEP / f"{s}.npy").sum()) if tissue else n
        sizes.append(min(MAXBAG, avail))
    off = np.cumsum([0] + sizes)
    tmp = base.with_name(f"_tmp_{encoder}_cache")         # unique per encoder (no prefix clashes)
    X = np.lib.format.open_memmap(f"{tmp}.npy", mode="w+", dtype=dtype, shape=(int(off[-1]), dim))
    del X
    # HDF5 reads are CPU-bound (decompression): slides are written in parallel into disjoint
    # row ranges of the same disk-backed array; each worker holds one slide at a time.
    from joblib import Parallel, delayed

    def write(ks):
        Xw = np.load(f"{tmp}.npy", mmap_mode="r+")
        out = []
        for k in ks:
            f, c = bag(encoder, stems[k], tissue=tissue)
            Xw[off[k]:off[k + 1]] = f
            out.append((k, c))
        Xw.flush()
        return out
    chunks = np.array_split(np.arange(len(stems)), 64)
    C = np.empty((int(off[-1]), 2), dtype=np.int64)
    for part in Parallel(n_jobs=CACHE_JOBS)(delayed(write)(ks) for ks in chunks):
        for k, c in part:
            C[off[k]:off[k + 1]] = c
    np.savez(f"{tmp}_meta.npz", offsets=off, stems=np.array(stems), coords=C,
             tissue=np.array(tissue))
    Path(f"{tmp}_meta.npz").rename(f"{base}_meta.npz")
    Path(f"{tmp}.npy").rename(f"{base}.npy")


def load_bags(encoder, stems, tissue=True):
    base = cache_path(encoder, tissue)
    if not Path(f"{base}.npy").exists():
        build_cache(encoder, stems, tissue)
    meta = np.load(f"{base}_meta.npz")
    was = bool(meta["tissue"]) if "tissue" in meta.files else False   # pre-2026-11-11 = glass-in
    if was != bool(tissue):
        raise ValueError(f"{base}: cache tissue={was}, asked tissue={tissue}")
    X = np.load(f"{base}.npy", mmap_mode="r")
    pos = {s: k for k, s in enumerate(meta["stems"])}
    off = meta["offsets"]
    sel = [pos[s] for s in stems]
    # Materialise coords ONCE. np.load on an .npz decompresses on every __getitem__, and
    # each returned slice is a VIEW that keeps its parent array alive -- so calling
    # meta["coords"] inside the comprehension built 1,741 separate (11.8M, 2) int64 arrays
    # (~189 MB each, ~329 GB retained) per worker. COAD_READ/crc_data.load_bags already
    # hoists it the same way.
    co = meta["coords"]
    return [X[off[k]:off[k + 1]] for k in sel], [co[off[k]:off[k + 1]] for k in sel]
