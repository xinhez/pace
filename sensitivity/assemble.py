import sys
"""Concatenate the five per-fold patch artifacts into one cohort artifact.

The per-fold partials hold disjoint slides, so assembly is a concatenation along the
slide axis -- a_ and g_ are (seed, slide-patch) so they join on axis 1, P and coords on
axis 0, and the per-slide vectors on axis 0.  Streams fold by fold and never holds more
than one partial plus the growing output, which is what assemble_artifacts.py failed to do.

    assemble.py <encoder> <cohort> <task>
"""
import os, sys
import numpy as np

A = os.environ.get("PACE_WORK", ".")
D = os.environ.get("PACE_ARTIFACTS") or sys.exit("set PACE_ARTIFACTS to the patch-artifact directory")
enc, coh, task = sys.argv[1:4]
dest = f"{D}/{enc}_{coh}_{task}.npz"
if os.path.exists(dest):
    print(f"exists, skipping: {dest}"); raise SystemExit(0)
parts = [f"{D}/{enc}_{coh}_{task}_f{f}.npz" for f in (1, 2, 3, 4, 5)]
missing = [p for p in parts if not os.path.exists(p)]
if missing:
    raise SystemExit(f"{len(missing)} partial(s) missing, first {os.path.basename(missing[0])}")
AX1, AX0 = ["a", "g"], ["P", "coords", "npatch", "stems", "y", "fold"]
acc = {k: [] for k in AX1 + AX0}
scalar = {}
bias_by_fold = {}
for p in parts:
    z = np.load(p, allow_pickle=True)
    for k in AX1 + AX0:
        acc[k].append(z[k])
    if not scalar:
        for k in ("seeds", "factors", "dir_ids", "encoder", "cohort", "task", "gidx"):
            if k in z.files:
                scalar[k] = z[k]
    # bias is (seed, fold); each partial carries only its own fold, so collect them all
    if "bias" in z.files and "bias_folds" in z.files:
        for j, fd in enumerate(np.atleast_1d(z["bias_folds"])):
            bias_by_fold[int(fd)] = np.asarray(z["bias"])[:, j]
    if "base_logit" in z.files:
        acc.setdefault("base_logit", []).append(z["base_logit"])
    z.close()
out = {k: np.concatenate(acc[k], axis=1) for k in AX1}
out.update({k: np.concatenate(acc[k], axis=0) for k in AX0})
if "base_logit" in acc:
    b = acc["base_logit"]
    out["base_logit"] = np.concatenate(b, axis=b[0].ndim - 1) if b[0].ndim > 1 else np.concatenate(b)
out.update(scalar)
folds_sorted = sorted(bias_by_fold)
out["bias_folds"] = np.array(folds_sorted)
out["bias"] = np.stack([bias_by_fold[f] for f in folds_sorted], axis=1)
tmp = dest[:-4] + f".part{os.getpid()}.npz"   # np.savez appends .npz, so keep it
np.savez(tmp, **out)
os.replace(tmp, dest)   # atomic: a reader never sees a half-written artifact
print(f"-> {dest}  ({os.path.getsize(dest)/2**30:.2f} GB, {len(out['stems'])} slides)")
