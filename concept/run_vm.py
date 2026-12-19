from pathlib import Path
"""ABMIL / PCBM on VisioMel, the paper's single 5-fold partition.

    python run_vm.py --method abmil --endpoint relapse --encoder uni_v2 --device cuda
    python run_vm.py --method pcbm  --endpoint relapse --encoder uni_v2 --reps concept
    python run_vm.py --method cache --encoder uni_v2        # build + verify the bag cache

Reuses COAD_READ/code/run_bin.py (run_abmil, run_pcbm, pcbm_scores) unchanged; outputs
output/<endpoint>/cv/<encoder>/<cond>/r0f<f>.{npz,pt,done}.
"""
import argparse
import importlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vm_data as V  # noqa: E402

rb = importlib.import_module("run_bin")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["abmil", "pcbm", "cache"], required=True)
    ap.add_argument("--endpoint", choices=V.ENDPOINTS)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--folds", default="0,1,2,3,4",
                    help="subset of folds, so several workers can share one encoder's "
                         "page cache instead of each pulling a different one")
    ap.add_argument("--glass", default="out", choices=["out", "in"],
                    help="out = glass-removed rerun (tissue mask 2026-11-11), own output "
                         "tree; in = frozen glass-in bags and frozen output paths")
    ap.add_argument("--reps", default="concept," + ",".join([f"shuffled{k}" for k in range(1, 6)] +
                                                           [f"random{k}" for k in range(1, 6)]))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    stems, _ = V.matched("relapse")
    if a.method == "cache":
        if V.cache_path(a.encoder).with_name(f"{a.encoder}.npy").exists():
            print("cache exists")
        else:
            V.build_cache(a.encoder, stems)
        X, co = V.load_bags(a.encoder, stems, tissue=(a.glass == "out"))
        chk = np.random.default_rng(0).choice(len(stems), 5, replace=False)
        for k in chk:
            f, c = V.bag(a.encoder, stems[k])
            assert (f == X[k]).all() and (c == co[k]).all(), stems[k]
        print(f"cache ok {a.encoder}: {len(stems)} slides; 5 random slides verified against bag()")
        return
    stems, y = V.matched(a.endpoint)
    tissue = a.glass == "out"
    bags, _ = V.load_bags(a.encoder, stems, tissue=tissue)
    # glass-removed results get their own tagged tree; frozen results are never touched
    ep_dir = f"{a.endpoint}_{V.RUN}" if tissue else a.endpoint
    odir = V.OUT / ep_dir / "cv" / a.encoder
    if a.method == "pcbm":
        Zs = rb.pcbm_scores(bags, np.load(rb.PROBES / a.encoder / "probes.npz"), a.reps.split(","))
        bags = None
    wanted = {int(x) for x in a.folds.split(",")}
    for r, f, tr, te in V.folds():
        if f not in wanted:
            continue
        if a.method == "abmil":
            rb.run_abmil(bags, y, stems, r, f, tr, te, odir, a.device)
        else:
            rb.run_pcbm(Zs, y, stems, r, f, tr, te, odir)
        print(f"[{a.method} {a.endpoint} {a.encoder}] r{r}f{f}", flush=True)
    print("complete", flush=True)


if __name__ == "__main__":
    main()
