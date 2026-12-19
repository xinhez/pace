"""Build the greedy/CoT assertion input from the candidate list.

    python build_assert_input.py <candidates_final.jsonl> <out.jsonl>

The input contract the runners need is `input/llm_input.jsonl`: one row per
(panel, coordinate) carrying `image`, `panel`, `factor`, `factor_slug` and
`subcaption`. `run_greedy_resumable.py` and `run_full_cot.py` both resume on
(image, panel, factor), so those three must be present and stable.

`work/factorterms` identifies a panel by `panel_id` = sha1("<image>|<idx>")[:16]
and carries no caption text, so when a candidate row gives only the id, the pool at
`work/captiondecomposition/output/subcaptions.jsonl` is scanned once to resolve
id -> (image, panel index, subcaption, pmcid, fig_id). A row that already carries
`image` + `panel` + `subcaption` skips the scan.

One row per (panel, coordinate), not per (panel, coordinate, term): a panel matched
by three terms of one coordinate is one assertion, and found 1,620 rows colliding
on `id` when that was not done. The matched terms are unioned into `terms`.

`factor` is the coordinate name with underscores as spaces, matching the wording the previous run's
production input used ("histologic type", not "histologic_type"); `factor_slug` keeps
the coordinate name verbatim, so downstream joins key on the coordinate.
"""
import collections
import hashlib
import json
import os
import sys

SUB = os.environ.get("PACE_SUBCAPTIONS", "subcaptions.jsonl")

COORD_KEYS = ("coord", "coordinate", "factor_slug", "factor")
PANEL_KEYS = ("panel_id", "pid")
TERM_KEYS = ("terms", "matched_terms", "term")


def first(r, keys):
    for k in keys:
        if r.get(k) is not None:
            return k, r[k]
    return None, None


def pid_of(image, idx):
    return hashlib.sha1(f"{image}|{idx}".encode()).hexdigest()[:16]


def read_candidates(path):
    """-> {(panel_key, coord): {"terms": set, "row": raw row}}, needed panel ids."""
    out = collections.OrderedDict()
    need = set()
    for ln, line in enumerate(open(path), 1):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        ck, coord = first(r, COORD_KEYS)
        if not coord:
            raise SystemExit(f"line {ln}: no coordinate field, tried {COORD_KEYS}: "
                             f"{sorted(r)}")
        _, terms = first(r, TERM_KEYS)
        terms = [terms] if isinstance(terms, str) else list(terms or [])

        if r.get("image") is not None and r.get("panel") is not None:
            pk = (r["image"], r["panel"])
        else:
            _, pid = first(r, PANEL_KEYS)
            if not pid:
                raise SystemExit(f"line {ln}: no panel identity, need image+panel "
                                 f"or one of {PANEL_KEYS}: {sorted(r)}")
            pk = pid
            need.add(pid)
        e = out.setdefault((pk, coord), {"terms": set(), "row": r})
        e["terms"].update(terms)
    return out, need


def resolve(need):
    """panel_id -> (image, idx, subcaption, pmcid, fig_id), one pass over the pool."""
    got = {}
    for line in open(SUB, encoding="utf-8"):
        d = json.loads(line)
        img = d.get("image")
        subs = d.get("subcaptions") or []
        npan = len(d.get("panels") or [])
        for i, s in enumerate(subs):
            if i >= npan or not isinstance(s, str) or not s:
                continue
            p = pid_of(img, i)
            if p in need:
                got[p] = (img, i, s, d.get("pmcid"), d.get("fig_id_nxml"))
        if len(got) == len(need):
            break
    return got


def main(candp, outp):
    cand, need = read_candidates(candp)
    print(f"{len(cand):,} (panel, coordinate) candidates, "
          f"{len(need):,} panel ids to resolve", flush=True)
    res = resolve(need) if need else {}
    if need - set(res):
        print(f"WARNING {len(need - set(res)):,} panel ids not found in the pool",
              flush=True)

    os.makedirs(os.path.dirname(outp) or ".", exist_ok=True)
    n = 0
    with open(outp, "w") as fh:
        for (pk, coord), e in cand.items():
            r = e["row"]
            if isinstance(pk, tuple):
                img, idx = pk
                sub, pmcid, fig = (r.get("subcaption"), r.get("pmcid"),
                                   r.get("fig_id"))
            else:
                if pk not in res:
                    continue
                img, idx, sub, pmcid, fig = res[pk]
                sub = r.get("subcaption") or sub
            if not sub:
                continue
            fh.write(json.dumps({
                "id": n, "image": img, "panel": idx,
                "factor": coord.replace("_", " "), "factor_slug": coord,
                "panel_id": pk if isinstance(pk, str) else pid_of(img, idx),
                "pmcid": pmcid, "fig_id": fig,
                "terms": sorted(e["terms"]), "subcaption": sub,
            }, ensure_ascii=False) + "\n")
            n += 1
    per = collections.Counter(c for _, c in cand)
    print(f"-> {outp} ({n:,} rows over {len(per)} coordinates)")
    for c, v in per.most_common(10):
        print(f"  {c:<44}{v:>7,}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
