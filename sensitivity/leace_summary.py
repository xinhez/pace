"""Do the 16 encoders rely on the same factors to reach the same prediction?

    python leace_summary.py

The third axis of the  comparison, and the one the intervention makes available.
We already know the encoders are indistinguishable in what they PREDICT (out-of-fold
prediction correlation +0.915 between encoders vs +0.925 between seeds of one encoder)
and clearly distinguishable in WHERE THEY ATTEND (top-5% overlap 0.414 between encoders
vs a 0.739 same-encoder seed floor). Neither says what the models actually use. Erasure
does, because it reports what the prediction loses when a factor's information is taken
away.

Each encoder contributes a 23-vector of dAUC at full erasure. Two readings:

    consistency   Spearman between two encoders' dAUC profiles. High means the models
                  converge on the same morphology despite attending elsewhere -- the
                  interesting version of the paper's claim.
    significance  a factor counts for an encoder only if its |dAUC| clears that
                  encoder's own random-direction control band, which is measured per
                  encoder rather than assumed.

The entanglement caveat travels with every number here: where two factors' whitened
concept directions are close, their effects are not independent. cos is reported for the
pairs that matter so no factor is credited with an effect that belongs to its neighbour.
"""
import glob
import itertools
import json
import os

import numpy as np
from scipy.stats import spearmanr



def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", help="directory of <encoder>_leace.json from leace_intervene.py")
    OUT = ap.parse_args().runs
    fs = sorted(glob.glob(f"{OUT}/*_leace.json"))
    if not fs:
        raise SystemExit(f"no *_leace.json in {OUT}")
    D = {}
    for f in fs:
        d = json.load(open(f))
        D[d["encoder"]] = d
    encs = sorted(D)
    factors = D[encs[0]]["factors"]
    nf = len(factors)
    print(f"{len(encs)} encoders, {nf} factors\n")

    A = np.full((len(encs), nf), np.nan)      # dAUC at alpha=1
    band = {}
    for i, e in enumerate(encs):
        d = D[e]
        al = str(d["alphas"][-1])
        for j, f in enumerate(factors):
            A[i, j] = d["per_factor"][f]["by_alpha"][al]["d_auc"]
        band[e] = max(abs(x) for x in d["random_control"]["d_auc"])

    # --- verification status, before any interpretation ---
    print(f"{'encoder':<30}{'baseAUC':>9}{'probeR_er':>11}{'ctrl band':>11}{'rank':>7}")
    for e in encs:
        d = D[e]
        pr = max(d.get("probe_R_erased") or [0.0])
        print(f"{e:<30}{d['baseline_auc']:>9.4f}{pr:>11.3f}{band[e]:>11.4f}"
              f"{min(d['cov_rank'].values()):>7}")
    bad = [e for e in encs if max(D[e].get("probe_R_erased") or [0.0]) > 0.15]
    if bad:
        print(f"\n  WARNING: erasure incomplete for {bad}")

    # --- which factors matter, and for how many encoders ---
    print(f"\n{'factor':<34}{'mean dAUC':>11}{'min':>9}{'max':>9}{'n_sig':>7}")
    nsig = np.zeros(nf, int)
    for j in range(nf):
        for i, e in enumerate(encs):
            if abs(A[i, j]) > max(band[e], 1e-4) * 3:
                nsig[j] += 1
    order = np.argsort(np.nanmean(A, 0))
    for j in order:
        print(f"{factors[j]:<34}{np.nanmean(A[:, j]):>11.4f}{np.nanmin(A[:, j]):>9.4f}"
              f"{np.nanmax(A[:, j]):>9.4f}{nsig[j]:>7}")

    # --- do encoders agree on which factors they use? ---
    rs = [spearmanr(A[i], A[k]).statistic
          for i, k in itertools.combinations(range(len(encs)), 2)]
    print(f"\n=== agreement between encoders on the factor-reliance profile ===")
    print(f"  Spearman over {nf} factors: mean {np.mean(rs):+.3f}  "
          f"range {np.min(rs):+.3f}..{np.max(rs):+.3f}  ({len(rs)} pairs)")
    # top factor per encoder -- the blunt version of the same question
    tops = {e: factors[int(np.nanargmin(A[i]))] for i, e in enumerate(encs)}
    from collections import Counter
    print("  most-relied-on factor per encoder:")
    for f, c in Counter(tops.values()).most_common():
        print(f"    {f:<34}{c:>3}/{len(encs)} encoders")

    # --- entanglement for the factors that carry the effect ---
    print("\n=== entanglement (cos of whitened concept directions, mean over encoders) ===")
    C = np.nanmean([np.array(D[e]["cos_matrix_fold1"]) for e in encs], 0)
    keyj = list(order[:5])
    print("            " + "".join(f"{factors[j][:11]:>13}" for j in keyj))
    for j in keyj:
        print(f"{factors[j][:11]:<12}" + "".join(f"{C[j, k]:>13.3f}" for k in keyj))
    print("\n  effects of two factors with |cos| > 0.5 are NOT independent findings")

    json.dump({"encoders": encs, "factors": factors,
               "d_auc_alpha1": {e: A[i].tolist() for i, e in enumerate(encs)},
               "control_band": band, "n_significant": nsig.tolist(),
               "profile_spearman": {"mean": float(np.mean(rs)),
                                    "min": float(np.min(rs)),
                                    "max": float(np.max(rs)), "n_pairs": len(rs)},
               "top_factor_per_encoder": tops,
               "cos_mean": C.tolist()},
              open(f"{OUT}/leace_summary.json", "w"), indent=1)
    print(f"\n-> {OUT}/leace_summary.json")


if __name__ == "__main__":
    main()
