"""Apply CoT + self-consistency to every factor label.

    python run_full_cot.py <in.jsonl> <out.jsonl>

Chosen by measurement on 100 hand-annotated cases:

    method              acc   macroF1   not_about_panel
    llm greedy         0.87      0.88              0.63
    llm vote x5        0.86      0.88              0.61
    llm CoT+SC x5      0.90      0.91              0.71
    bert finetuned     0.80      0.51              0.35

Thinking is ON because self-consistency votes over reasoning chains: with a
12-token answer there is nothing to diversify, which is why plain 5-sample
voting scored no better than one greedy call.

The vote split is kept per row and matters more than the small accuracy gain.
Measured on the gold set: unanimous rows are right 97% of the time, split rows
46%, and flagging splits catches 7 of 10 errors while touching 13% of the data.
`polarity_unanimous` is what a review pass should be sorted by.

Resume-safe: rows already present in the output are skipped, so the run can be
interrupted for the GPU and restarted.
"""
import collections
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from exp_sampling import call, N  # noqa: E402

MAXTOK = 1024
# The 32 in the shared runner matches the A100's KV-cache ceiling, where vLLM sat at
# 98-100% cache with 25 running and 7 queued. An H100 80 GiB is not that machine, so
# this round makes it measurable. Each worker issues its 5 samples in sequence, so
# in-flight requests == workers; keep it at or below the server's --max-num-seqs.
WORKERS = int(os.environ.get("COT_WORKERS", "32"))


def one(r):
    votes = [v for v in (call(r, True, 0.7, MAXTOK, i) for i in range(N)) if v]
    c = collections.Counter(votes)
    top = c.most_common(1)[0][0] if c else None
    return dict(r, polarity_cot=top, polarity_votes=dict(c),
                polarity_unanimous=(len(c) == 1 and len(votes) == N))


def main(inp, outp):
    rows = [json.loads(l) for l in open(inp)]
    done = {}
    if os.path.exists(outp):
        for l in open(outp):
            d = json.loads(l)
            done[(d["image"], d["panel"], d["factor"])] = d
    todo = [r for r in rows
            if (r["image"], r["panel"], r["factor"]) not in done]
    print(f"{len(rows):,} labels, {len(done):,} already done, "
          f"{len(todo):,} to run", flush=True)

    with open(outp, "a") as fh, ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for i, res in enumerate(ex.map(one, todo), 1):
            fh.write(json.dumps(res) + "\n")
            if i % 100 == 0:
                fh.flush()
                print(f"[{i:,}/{len(todo):,}]", flush=True)

    allrows = [json.loads(l) for l in open(outp)]
    c = collections.Counter(r["polarity_cot"] for r in allrows)
    u = sum(1 for r in allrows if r["polarity_unanimous"])
    print(f"\n{len(allrows):,} rows")
    for k, v in c.most_common():
        print(f"  {str(k):<18}{v:>6,}  {v/len(allrows):>6.1%}")
    print(f"\nunanimous {u:,} ({u/len(allrows):.1%})  "
          f"split {len(allrows)-u:,} -> review these first")

    print(f"\n{'factor':<34}{'present':>9}{'absent':>8}{'uncert':>8}{'notpanel':>10}")
    per = collections.defaultdict(collections.Counter)
    for r in allrows:
        per[r["factor"]][r["polarity_cot"]] += 1
    for f in sorted(per, key=lambda k: -(per[k]["present"] + per[k]["absent"])):
        p = per[f]
        print(f"{f:<34}{p['present']:>9,}{p['absent']:>8,}"
              f"{p['uncertain']:>8,}{p['not_about_panel']:>10,}")

    agree = sum(1 for r in allrows
                if r.get("polarity") == r["polarity_cot"])
    print(f"\nagreement with the greedy pass: {agree:,}/{len(allrows):,} "
          f"({agree/len(allrows):.1%})")
    print(f"-> {outp}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
