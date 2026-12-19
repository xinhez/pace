"""Summarise probe results: one row per encoder.

    python collect.py results/
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="directory written by probe.py")
    ap.add_argument("--csv", help="also write a CSV here")
    a = ap.parse_args()

    runs = []
    for p in sorted(Path(a.results).glob("*.json")):
        d = json.load(open(p))
        runs.append(d)
    if not runs:
        raise SystemExit(f"no result files in {a.results}")

    runs.sort(key=lambda d: -(d["macro_auc"] or 0))
    w = max(len(d["encoder"]) for d in runs)
    print(f"{'encoder':<{w}}  {'dim':>5}  {'macro AUC':>9}  {'factors':>7}")
    for d in runs:
        print(f"{d['encoder']:<{w}}  {d['dim']:>5}  {d['macro_auc']:>9.3f}  "
              f"{d['n_factors_scored']:>7}")

    if a.csv:
        import csv
        factors = sorted({f for d in runs for f in d["per_factor"]})
        with open(a.csv, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["encoder", "dim", "macro_auc"] + factors)
            for d in runs:
                wr.writerow([d["encoder"], d["dim"], d["macro_auc"]]
                            + [d["per_factor"].get(f) for f in factors])
        print(f"\n{a.csv}")


if __name__ == "__main__":
    main()
