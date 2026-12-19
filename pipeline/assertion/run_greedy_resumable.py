"""Greedy assertion labelling, resume-safe, for the full 69,518-pair run.

    python run_greedy_resumable.py <in.jsonl> <out.jsonl>

Why not the shared run_full.py: it holds every result in memory and writes once at
the end, so an interruption 10 hours in loses everything. This appends as it goes
and skips rows already present, the same contract run_full_cot.py offers.

Why greedy and not CoT+SC x5, measured on this corpus and this GPU:

    method        rate              full 69,518 run   acc   macroF1
    CoT+SC x5     ~5 labels/min     ~10 days          0.90     0.91
    greedy        108 labels/min    10.7 hours        0.87     0.88

The 21x gap is five samples each generating hundreds of reasoning tokens against
one sample generating about twelve. CoT remains available as a top-up pass over any
subset -- rows already labelled here are not re-done by it, and its extra value is
the unanimity flag, which is worth spending on the factors that survive rather than
on all 111 up front.
"""
import collections
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

CODE = __file__.rsplit("/", 1)[0]
sys.path.insert(0, CODE)
from exp_sampling import call  # noqa: E402

MAXTOK = 16
WORKERS = 32


def one(r):
    return dict(r, polarity=call(r, False, 0.0, MAXTOK, 0))


def main(inp, outp):
    rows = [json.loads(l) for l in open(inp)]
    done = set()
    if os.path.exists(outp):
        for l in open(outp):
            try:
                d = json.loads(l)
                done.add((d["image"], d["panel"], d["factor"]))
            except Exception:
                pass
    todo = [r for r in rows if (r["image"], r["panel"], r["factor"]) not in done]
    print(f"{len(rows):,} labels, {len(done):,} already done, {len(todo):,} to run",
          flush=True)
    with open(outp, "a") as fh, ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for i, res in enumerate(ex.map(one, todo), 1):
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            if i % 200 == 0:
                fh.flush()
                print(f"[{i:,}/{len(todo):,}]", flush=True)
    allrows = [json.loads(l) for l in open(outp)]
    c = collections.Counter(r.get("polarity") for r in allrows)
    print(f"\n{len(allrows):,} rows")
    for k, v in c.most_common():
        print(f"  {str(k):<18}{v:>7,}  {v/len(allrows):>6.1%}")
    per = collections.defaultdict(collections.Counter)
    for r in allrows:
        per[r["factor"]][r.get("polarity")] += 1
    print(f"\n{'factor':<40}{'present':>9}{'absent':>8}{'uncert':>8}{'notpanel':>10}")
    for f in sorted(per, key=lambda k: -per[k]["present"]):
        p = per[f]
        print(f"{f[:38]:<40}{p['present']:>9,}{p['absent']:>8,}"
              f"{p['uncertain']:>8,}{p['not_about_panel']:>10,}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
