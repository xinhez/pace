"""Experiments 1 and 2: does sampling and voting beat one greedy call?

    python exp_sampling.py gold/gold.jsonl output/exp_sampling.jsonl

exp1  cot_sc   thinking ON, N samples at T=0.7, majority vote.
               This is self-consistency as published (Wang et al. used exactly
               T=0.7, top-k=40). Its premise is that separate reasoning chains
               converge on the right answer and scatter on wrong ones, so it
               needs reasoning to exist -- hence thinking on.

exp2  vote     thinking OFF, N samples at T=0.7, majority vote.
               NOT self-consistency: with a 12-token answer there is no chain to
               diversify, so this samples the output distribution. Measured
               because vote disagreement is still a usable "the model is unsure"
               flag even if accuracy does not move.

baseline is the greedy thinking-off call already measured at 0.87.

Reported alongside accuracy: how often the vote was unanimous, and accuracy
split by unanimity. If split votes are where the errors live, disagreement is a
triage signal regardless of whether the vote itself helps.
"""
import collections
import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from run_methods import PROMPT, SHOTS, target_text  # noqa: E402

LABELS = ("present", "absent", "uncertain", "not_about_panel")
# Port 8000 on this box is held by another service -- one that answers /health with
# 200 but is not vLLM -- so the endpoint has to be settable rather than hardcoded.
BASE = os.environ.get("VLLM_BASE", "http://localhost:8000")
URL = f"{BASE}/v1/chat/completions"
_MODEL = None


def model_id():
    """Ask the server for its model id on first use, not at import."""
    global _MODEL
    if _MODEL is None:
        _MODEL = json.load(urllib.request.urlopen(f"{BASE}/v1/models"))["data"][0]["id"]
    return _MODEL
N = 5

SHOT_MSGS = []
for _f, _t, _l in SHOTS:
    SHOT_MSGS += [{"role": "user", "content": PROMPT.format(factor=_f, text=_t)},
                  {"role": "assistant", "content": _l}]


def parse(c):
    tail = c.split("</think>")[-1].lower()
    w = "".join(ch if ch.isalpha() or ch == "_" else " " for ch in tail).split()
    return next((x for x in reversed(w) if x in LABELS), None)


def call(r, think, temp, maxtok, seed):
    txt, _, _ = target_text(r)
    body = {
        "model": model_id(),
        "messages": SHOT_MSGS + [{"role": "user", "content": PROMPT.format(
            factor=r["factor"], text=txt[:1500])}],
        "temperature": temp, "top_p": 0.95, "max_tokens": maxtok, "seed": seed,
        "chat_template_kwargs": {"enable_thinking": think},
    }
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for a in range(3):
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                return parse(json.load(resp)["choices"][0]["message"]["content"])
        except Exception:
            if a == 2:
                return None


def run(rows, name, think, maxtok):
    jobs = [(r, i) for r in rows for i in range(N)]
    with ThreadPoolExecutor(max_workers=32) as ex:
        got = list(ex.map(lambda j: call(j[0], think, 0.7, maxtok, j[1]), jobs))
    out = []
    for k, r in enumerate(rows):
        votes = [v for v in got[k * N:(k + 1) * N] if v]
        c = collections.Counter(votes)
        top = c.most_common(1)[0] if c else (None, 0)
        out.append({"pred": top[0], "votes": dict(c),
                    "unanimous": len(c) == 1 and len(votes) == N})
    print(f"{name} done", flush=True)
    return out


def main(goldp, outp):
    rows = [json.loads(l) for l in open(goldp)]
    res = {"cot_sc": run(rows, "cot_sc", True, 1024),
           "vote": run(rows, "vote", False, 12)}
    with open(outp, "w") as fh:
        for i, r in enumerate(rows):
            fh.write(json.dumps({
                "id": r["id"], "factor": r["factor"], "gold": r["label"],
                **{f"{k}": res[k][i]["pred"] for k in res},
                **{f"{k}_votes": res[k][i]["votes"] for k in res},
                **{f"{k}_unanimous": res[k][i]["unanimous"] for k in res},
            }) + "\n")

    print()
    for k in res:
        rs = [(r["label"], res[k][i]) for i, r in enumerate(rows)]
        acc = sum(1 for g, p in rs if g == p["pred"]) / len(rs)
        uni = [x for x in rs if x[1]["unanimous"]]
        spl = [x for x in rs if not x[1]["unanimous"]]
        ua = sum(1 for g, p in uni if g == p["pred"]) / max(len(uni), 1)
        sa = sum(1 for g, p in spl if g == p["pred"]) / max(len(spl), 1)
        print(f"{k:<8} acc {acc:.2f} | unanimous {len(uni):>3} (acc {ua:.2f}) "
              f"| split {len(spl):>3} (acc {sa:.2f})")
    print(f"-> {outp}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
