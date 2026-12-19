"""Assertion labelling over one shard of the input, resume-safe.

    python run_assert.py greedy <in.jsonl> <outdir> --shard 0 --of 4
    python run_assert.py cot    <in.jsonl> <outdir> --shard 0 --of 6 \
        --weights 1,1,1,1,5.4,5.4

    VLLM_BASE    this replica's endpoint, default http://localhost:8000
    WORKERS      default 32 (the A100-40G KV ceiling; see README)

Writes `<outdir>/<method>.shard{i}of{n}.jsonl`. A replica owns exactly one such
file and never reads or writes another's, so replicas on different machines share
only the input and the directory.

**Sharding** is `shards.assign`: a deterministic proportional split of the input
in file order, which with equal weights is the stride i, i+n, i+2n, ... Pass
`--weights` (cases/h per endpoint, in shard order) when the replicas are not
alike -- an H100-80G is worth ~5.4 A100-40Gs on CoT, and an even split would idle
it. Every replica computes the same assignment from the row count and the weights
alone, so there is no shared queue and no claim protocol; `merge_all.py`
asserts the union is exactly the input rather than trusting it. A hash of the
panel id would also be deterministic but would not balance -- coordinates differ
in cost, and a hash can pile the expensive ones on one replica where a
proportional split interleaves them.

**Resume** is per shard: rows already in this shard's output are skipped, matched
on (image, panel, factor), and results are appended and flushed as they complete.
A replica killed 10 hours in restarts at the row it reached. This is the contract
`run_greedy_resumable.py` was written for; it is kept here for both methods.

**Methods** are the production calls, unchanged, from `exp_sampling.call`:
greedy is one call at T=0, thinking off, 16 max tokens; cot is 5 samples at
T=0.7, thinking on, 1024 max tokens, majority vote, with `polarity_unanimous`
requiring all 5 to return and agree. Measured on this A100: greedy 132
labels/min, cot 5.6 labels/min per replica.

One replica per GPU rather than tensor parallelism: the model settles near 30 GiB
of the 40 GiB card, so it fits whole, every row is an independent request, and
replicating multiplies throughput where TP would mainly cut per-request latency.
"""
import collections
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from exp_sampling import call, N  # noqa: E402
from shards import assign, parse_weights  # noqa: E402

WORKERS = int(os.environ.get("WORKERS", "32"))
KEY = ("image", "panel", "factor")


def greedy(r):
    return dict(r, polarity=call(r, False, 0.0, 16, 0))


def cot(r):
    votes = [v for v in (call(r, True, 0.7, 1024, i) for i in range(N)) if v]
    c = collections.Counter(votes)
    return dict(r, polarity_cot=(c.most_common(1)[0][0] if c else None),
                polarity_votes=dict(c),
                polarity_unanimous=(len(c) == 1 and len(votes) == N))


def key(d):
    return tuple(d[k] for k in KEY)


def main(argv):
    method, inp, outdir = argv[0], argv[1], argv[2]
    kw = dict(zip(argv[3::2], argv[4::2]))
    shard = int(kw.get("--shard", os.environ.get("SHARD", 0)))
    of = int(kw.get("--of", os.environ.get("OF", 1)))
    fn = {"greedy": greedy, "cot": cot}[method]
    assert 0 <= shard < of, f"--shard {shard} out of range for --of {of}"
    weights = parse_weights(kw.get("--weights", os.environ.get("WEIGHTS")), of)

    rows = [json.loads(l) for l in open(inp)]
    owner = assign(len(rows), weights)
    mine = [r for r, o in zip(rows, owner) if o == shard]
    os.makedirs(outdir, exist_ok=True)
    outp = f"{outdir}/{method}.shard{shard}of{of}.jsonl"

    done = set()
    if os.path.exists(outp):
        for l in open(outp):
            try:
                done.add(key(json.loads(l)))
            except Exception:
                pass          # a torn last line from a kill; it gets redone
    todo = [r for r in mine if key(r) not in done]
    print(f"endpoint {os.environ.get('VLLM_BASE', 'http://localhost:8000')}, "
          f"weights {weights}", flush=True)
    print(f"{len(rows):,} input rows, shard {shard} of {of} = {len(mine):,}, "
          f"{len(done):,} already done, {len(todo):,} to run -> {outp}",
          flush=True)

    t0 = time.time()
    every = 200 if method == "greedy" else 20
    with open(outp, "a") as fh, ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for i, res in enumerate(ex.map(fn, todo), 1):
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            if i % every == 0:
                fh.flush()
                el = time.time() - t0
                print(f"[{i:,}/{len(todo):,}] {i/el*60:.1f} labels/min "
                      f"eta {(len(todo)-i)*el/i/3600:.2f} h", flush=True)
    el = max(time.time() - t0, 1e-9)
    print(f"\nshard {shard}: {len(todo):,} rows in {el/60:.1f} min = "
          f"{len(todo)/el*60:.1f} labels/min", flush=True)

    pol = "polarity" if method == "greedy" else "polarity_cot"
    allrows = [json.loads(l) for l in open(outp)]
    c = collections.Counter(r.get(pol) for r in allrows)
    print(f"{len(allrows):,} rows in this shard")
    for k, v in c.most_common():
        print(f"  {str(k):<18}{v:>7,}  {v/len(allrows):>6.1%}")
    if method == "cot":
        u = sum(1 for r in allrows if r["polarity_unanimous"])
        print(f"  unanimous {u:,} ({u/len(allrows):.1%})")


if __name__ == "__main__":
    main(sys.argv[1:])
