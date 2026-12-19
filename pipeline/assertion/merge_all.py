"""Union every shard output from both passes and assert full coverage of the input.

    python merge_all.py <input.jsonl> <out.jsonl> <dir> [<dir> ...]

The run was redistributed as endpoints came and went, so completed rows live across
cot_run/ (the first four-way pass) and cot_run2/ (the six-way pass over what was
outstanding). A row may appear twice if two passes both finished it before the
redistribution cut; the first occurrence wins and the duplicate count is reported rather
than hidden. Fatal if any input row is missing -- a silent gap would be a label set that
does not cover the dataset it claims to.
"""
import collections
import json
import sys
from pathlib import Path


def key(r):
    return (r.get("image"), r.get("panel"), r.get("factor_slug") or r.get("factor"))


inp, out, *dirs = sys.argv[1:]
rows = [json.loads(l) for l in open(inp)]
want = {key(r) for r in rows}
seen, dup, extra = {}, 0, 0
for d in dirs:
    for f in sorted(Path(d).glob("cot.shard*.jsonl")):
        for l in open(f):
            l = l.strip()
            if not l:
                continue
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            k = key(r)
            if k not in want:
                extra += 1
                continue
            if k in seen:
                dup += 1
                continue
            seen[k] = r
missing = want - set(seen)
print(f"input {len(want):,} | labelled {len(seen):,} | duplicates dropped {dup:,} | "
      f"rows not in input {extra:,} | MISSING {len(missing):,}")
if missing:
    print("first missing:", list(missing)[:3])
    sys.exit(f"FATAL: {len(missing)} input rows have no label")
with open(out, "w") as fh:
    for r in rows:
        fh.write(json.dumps(seen[key(r)], ensure_ascii=False) + "\n")
c = collections.Counter(r.get("polarity_cot") for r in seen.values())
u = sum(1 for r in seen.values() if r.get("polarity_unanimous"))
print(f"wrote {out}\nlabels: {dict(c)}\nunanimous: {u:,} of {len(seen):,} "
      f"({100*u/max(len(seen),1):.1f}%)")
