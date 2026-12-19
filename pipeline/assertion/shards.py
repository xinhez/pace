"""Deterministic weighted assignment of input rows to replicas.

Both the runner and the merge check import `assign` from here, so there is one
definition of who owns which row and the merge check cannot drift from the run.

    assign(n, [1, 1, 1, 1, 5.4, 5.4]) -> [owner of row 0, owner of row 1, ...]

Weighted because the replicas are not alike: an A100-40G runs CoT+SC x5 at ~300
cases/h measured here and an H100-80G at ~1,990 (`work/negationdetection/
README.md`), so an even split would finish the fast cards and leave them idle while
the slow ones grind. Weights are cases/h per endpoint, or anything proportional.

The rule is proportional greedy: row i goes to the replica furthest behind its own
share, `w_e * (i+1) - count_e`. Ties go to the lowest index. It depends on nothing
but the row count and the weights, so every replica and the merger compute the same
assignment without communicating -- no shared queue, no lock file on weka, no claim
protocol to get wrong. With equal weights it is exactly the stride i, i+n, i+2n.

It is also positional, so the input file must not be rewritten between the run and
the merge; `merge_all.py` checks each row landed in the shard this function
assigns it to, which catches that.
"""


def assign(n, weights):
    w = [float(x) for x in weights]
    assert w and all(x > 0 for x in w), f"weights must be positive: {weights}"
    tot = sum(w)
    w = [x / tot for x in w]
    count = [0] * len(w)
    out = []
    for i in range(n):
        e = max(range(len(w)), key=lambda k: (w[k] * (i + 1) - count[k], -k))
        count[e] += 1
        out.append(e)
    return out


def parse_weights(spec, of):
    """"1,1,5.4" -> [1.0, 1.0, 5.4]; None -> equal weights."""
    if not spec:
        return [1.0] * of
    w = [float(x) for x in str(spec).split(",")]
    assert len(w) == of, f"--weights has {len(w)} entries, --of is {of}"
    return w
