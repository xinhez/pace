"""Apply the two shipping filters to the CoT output.

    python filter_shipping.py <cot_out.jsonl> <out.jsonl>

the dataset README: keep `present` and `absent`, drop
`uncertain` and `not_about_panel`; then keep only unanimous 5-vote rows. Both are
free -- neither needs new annotation. Reports what each filter costs, since the previous run's cost
(5.6% to unanimity, concentrated on `not_about_panel`) is the comparison this round's
numbers should be read against.
"""
import collections
import json
import sys

SHIP = ("present", "absent")


def main(inp, outp):
    rows = [json.loads(l) for l in open(inp)]
    keep1 = [r for r in rows if r["polarity_cot"] in SHIP]
    keep2 = [r for r in keep1 if r["polarity_unanimous"]]
    with open(outp, "w") as fh:
        for r in keep2:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"{len(rows):,} CoT rows")
    print(f"  present/absent only   {len(keep1):>7,}  "
          f"(-{len(rows)-len(keep1):,}, {1-len(keep1)/max(len(rows),1):.1%})")
    print(f"  unanimous 5-vote      {len(keep2):>7,}  "
          f"(-{len(keep1)-len(keep2):,}, "
          f"{1-len(keep2)/max(len(keep1),1):.1%} of the class-filtered rows)")
    c = collections.Counter(r["polarity_cot"] for r in keep2)
    print("  shipped: " + "  ".join(f"{k} {v:,}" for k, v in c.most_common()))
    per = collections.Counter(r["factor_slug"] for r in keep2)
    print(f"\n{'coordinate':<44}{'shipped':>9}")
    for f, v in per.most_common():
        print(f"{f[:42]:<44}{v:>9,}")
    print(f"\n-> {outp}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
