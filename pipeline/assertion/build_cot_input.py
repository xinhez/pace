import os
"""Build the CoT top-up input from the greedy output.

    python build_cot_input.py <greedy_out.jsonl> <out.jsonl> [--strict]

Subsets the greedy *output*, not the assertion input, for the reason
`build_cot_input.py` gives: the output carries `polarity`, which `run_full_cot.py`
reports a greedy-vs-CoT agreement against. `factor` is passed through untouched --
folding it would ask a different question than greedy answered and would break the
resume key.

Every greedy row goes through, including `uncertain` and `not_about_panel`: ran
CoT over those too, and recovering them is most of what CoT bought (217 rows net out
of `not_about_panel`, 47% of the class). The two shipping filters are applied after
CoT, by `filter_shipping.py`.

`--strict` intersects with the 103,647-panel release universe
(`work/panelfiltering/human_clinical`). Pass it only if the candidate list has not
already been restricted to that universe -- `work/factorterms` reports its yields
over it, so it most likely has.

`canonical_factor` is set to `factor_slug`: the coordinates are the canonical
names already, having just been split out.
"""
import json
import sys

STRICT = os.environ.get("PACE_HUMAN_PANELS", "panels_human_clinical.jsonl")


def main(greedyp, outp, *flags):
    panels = None
    if "--strict" in flags:
        panels = set()
        for l in open(STRICT):
            d = json.loads(l)
            panels.add((d["image"], d["panel"]))
        print(f"strict universe {len(panels):,} panels")

    n_in = n_out = 0
    with open(outp, "w") as fh:
        for l in open(greedyp):
            n_in += 1
            r = json.loads(l)
            if panels is not None and (r["image"], r["panel"]) not in panels:
                continue
            r["canonical_factor"] = r["factor_slug"]
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n_out += 1
    print(f"{n_in:,} greedy rows -> {n_out:,} rows -> {outp}")


if __name__ == "__main__":
    main(*sys.argv[1:])
