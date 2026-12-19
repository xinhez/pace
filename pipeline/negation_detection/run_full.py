"""Apply the winning method to every factor label.

    python run_full.py <in.jsonl> <out.jsonl>

The method is the 6-shot LLM from run_methods.py, chosen by measurement on 100
hand-annotated cases: 4-class accuracy 0.87 / macro-F1 0.88, and 15 of 15
negations correct. The released clinical assertion BERT missed 12 of 15 and the
rule system cannot express `not_about_panel` at all.

Known weakness, carried into this output: `not_about_panel` scored F1 0.63. Terms
used in an unrelated sense -- "brisk mitotic activity" against a TIL anchor,
"intravascular conidiophores" against vascular invasion -- still slip through as
`present`. Those are wrong labels rather than missing ones, so the polarity field
is written alongside the original label rather than replacing it, and nothing is
deleted here.

Requests run concurrently against the local vLLM. Each is independent, so a
failure is recorded on its own row instead of taking the batch down.
"""
import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from run_methods import PROMPT, SHOTS, target_text  # noqa: E402

LABELS = ("present", "absent", "uncertain", "not_about_panel")
URL = "http://localhost:8000/v1/chat/completions"


def shots():
    out = []
    for fac, txt, lab in SHOTS:
        out.append({"role": "user", "content": PROMPT.format(factor=fac, text=txt)})
        out.append({"role": "assistant", "content": lab})
    return out


SHOT_MSGS = shots()
_MODEL = None


def model_id():
    """Ask the server for its model id on first use, not at import."""
    global _MODEL
    if _MODEL is None:
        _MODEL = json.load(urllib.request.urlopen(f"{BASE}/v1/models"))["data"][0]["id"]
    return _MODEL


def one(r):
    txt, _, _ = target_text(r)
    body = json.dumps({
        "model": model_id(),
        "messages": SHOT_MSGS + [{"role": "user", "content": PROMPT.format(
            factor=r["factor"], text=txt[:1500])}],
        "temperature": 0.0, "max_tokens": 12,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                c = json.load(resp)["choices"][0]["message"]["content"]
            break
        except Exception as e:
            if attempt == 2:
                return dict(r, polarity=None, polarity_error=str(e)[:120])
    tail = c.split("</think>")[-1].lower()
    words = "".join(ch if ch.isalpha() or ch == "_" else " " for ch in tail).split()
    pred = next((w for w in reversed(words) if w in LABELS), None)
    return dict(r, polarity=pred, polarity_raw=c.strip()[:60] if pred is None else None)


def main(inp, outp):
    rows = [json.loads(l) for l in open(inp)]
    print(f"{len(rows):,} labels", flush=True)
    done = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for i, r in enumerate(ex.map(one, rows), 1):
            done.append(r)
            if i % 250 == 0:
                print(f"[{i:,}/{len(rows):,}]", flush=True)
    with open(outp, "w") as fh:
        for r in done:
            fh.write(json.dumps(r) + "\n")

    import collections
    c = collections.Counter(r.get("polarity") for r in done)
    print("\npolarity over all labels")
    for k, v in c.most_common():
        print(f"  {str(k):<18}{v:>6,}  {v/len(done):>6.1%}")
    print("\nkept (present + absent) per factor")
    per = collections.defaultdict(collections.Counter)
    for r in done:
        per[r["factor"]][r.get("polarity")] += 1
    print(f"{'factor':<34}{'present':>9}{'absent':>8}{'uncert':>8}{'not_panel':>11}")
    for f in sorted(per, key=lambda k: -(per[k]["present"] + per[k]["absent"])):
        p = per[f]
        print(f"{f:<34}{p['present']:>9,}{p['absent']:>8,}"
              f"{p['uncertain']:>8,}{p['not_about_panel']:>11,}")
    print(f"\n-> {outp}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
