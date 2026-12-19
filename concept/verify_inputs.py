"""Verify the slide / label / feature joins before anything is fit.

    python verify_inputs.py --dataset tiger --encoder midnight12k

Halts (non-zero exit) on any missing, duplicate, malformed or unfinished feature file, so a
partial cohort is never evaluated silently. Writes <out>/inputs/<encoder>_inputs.json.
"""
import argparse
import sys
from collections import Counter

import h5py
import numpy as np

from common import DATASETS, PANEL_EMB, V3, dump_json, load_panels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tiger")
    ap.add_argument("--encoder", default="midnight12k")
    a = ap.parse_args()
    D = DATASETS[a.dataset]
    rows = D["rows"]()
    ids = [r[0] for r in rows]
    fdir = D["features"](a.encoder)
    problems, slides = [], {}
    if len(set(ids)) != len(ids):
        problems.append(f"duplicate slide ids: {[k for k, v in Counter(ids).items() if v > 1]}")
    dims = set()
    for sid in ids:
        p = fdir / f"{sid}.h5"
        if not p.exists():
            problems.append(f"missing features: {sid}")
            continue
        try:
            with h5py.File(p, "r") as h:
                f, c = h["features"], h["coords"]
                n = f.shape[0]
                if c.shape[0] != n:
                    problems.append(f"{sid}: features {n} rows vs coords {c.shape[0]}")
                enc = h["features"].attrs.get("encoder")
                if enc is not None and enc != a.encoder:
                    problems.append(f"{sid}: file says encoder={enc}")
                x = f[: min(n, 2000)].astype(np.float32)
                if not np.isfinite(x).all():
                    problems.append(f"{sid}: non-finite values in first rows")
                dims.add(f.shape[1])
                slides[sid] = {"n_patches": int(n), "dtype": f.dtype.str,
                               "mag": int(c.attrs.get("level0_magnification", -1)),
                               "patch_size": int(c.attrs.get("patch_size", -1)),
                               "bytes": p.stat().st_size}
        except OSError as e:
            problems.append(f"{sid}: unreadable ({e})")
    extra = sorted(p.stem for p in fdir.glob("*.h5") if p.stem not in set(ids))
    panel = np.load(PANEL_EMB / f"{a.encoder}.npy", mmap_mode="r")
    recs, factors, Y, M, groups = load_panels()
    if panel.shape[0] != len(recs):
        problems.append(f"panel embedding rows {panel.shape[0]} != panels.jsonl {len(recs)}")
    if dims and dims != {panel.shape[1]}:
        problems.append(f"dim mismatch: slides {dims} vs panels {panel.shape[1]}")
    by_g = Counter(r[2] for r in rows)
    report = {
        "dataset": a.dataset, "encoder": a.encoder, "feature_dir": str(fdir),
        "n_labelled": len(ids), "n_with_features": len(slides), "groups": by_g,
        "patients": len({D["patient"](i) for i in ids}),
        "patches_total": sum(s["n_patches"] for s in slides.values()),
        "patches_min_median_max": [int(np.min([s["n_patches"] for s in slides.values()])),
                                   int(np.median([s["n_patches"] for s in slides.values()])),
                                   int(np.max([s["n_patches"] for s in slides.values()]))]
        if slides else None,
        "slide_dims": sorted(dims), "panel_dim": int(panel.shape[1]),
        "panel_rows": int(panel.shape[0]), "panels_jsonl": str(V3 / "panels.jsonl"),
        "factors": factors, "positives_per_factor": dict(zip(factors, Y.sum(0).tolist())),
        "masked_per_factor": dict(zip(factors, M.sum(0).tolist())),
        "magnifications": sorted({s["mag"] for s in slides.values()}),
        "patch_sizes": sorted({s["patch_size"] for s in slides.values()}),
        "feature_files_not_in_label_table": extra,
        "problems": problems, "slides": slides,
    }
    dump_json(report, D["out"] / "inputs" / f"{a.encoder}_inputs.json")
    print({k: v for k, v in report.items() if k not in ("slides", "positives_per_factor",
                                                        "masked_per_factor", "factors")})
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
