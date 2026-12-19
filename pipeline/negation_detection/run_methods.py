from pathlib import Path
"""Run three assertion methods over the gold set.

    python run_methods.py gold/gold.jsonl output/preds.jsonl [method ...]

negex   Reimplementation of Chapman's NegEx. medspaCy could not be installed
        (no pip in this environment), so this is the algorithm, not the library:
        negation triggers with a forward/backward scope that stops at a
        termination term. Published medspaCy scores F1 0.492 on radiology
        negation, so this is a floor, not a candidate.

bert    bvanaken/clinical-assertion-negation-bert -- ClinicalBERT fine-tuned on
        i2b2 2010 assertion data, 108M params, classes PRESENT/ABSENT/POSSIBLE.
        Expects the target span wrapped in [entity] markers.

llm     Few-shot prompting on the local vLLM. Published work puts few-shot at
        0.929 against zero-shot GPT-4o's 0.901 on i2b2, and few-shot is the
        recommended route when labelled data is scarce. The examples below are
        hand-written and drawn from NO gold case, so nothing leaks.

Only the LLM can return `not_about_panel`. The other two answer "is this term
negated", which is a different question -- they have no way to say the term is
not describing this image. That gap is the point of measuring them together.
"""
import json
import re
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # noqa: E402
from matching import RX, LOOK, norm  # noqa: E402

# ---------------------------------------------------------------- shared

def target_text(r):
    """The text the factor term actually appears in, preferring the subcaption."""
    for t in (r.get("subcaption"), r.get("evidence")):
        if not t:
            continue
        for m in RX.finditer(t):
            if LOOK.get(norm(m.group(0).lower())) == r["factor"]:
                return t, m.start(), m.end()
    t = r.get("subcaption") or r.get("evidence") or ""
    return t, 0, 0


# ---------------------------------------------------------------- negex

NEG_PRE = [
    "no", "not", "without", "absence of", "absent", "negative for", "denies",
    "free of", "lack of", "lacking", "lacks", "no evidence of", "no sign of",
    "no signs of", "devoid of", "failed to reveal", "failed to show",
    "rather than", "cannot be", "unremarkable for", "neither", "never",
    "no significant", "not identified", "not seen", "not observed", "none",
]
NEG_POST = ["was absent", "were absent", "is absent", "are absent",
            "was negative", "were negative", "not identified", "not seen",
            "not observed", "not noted", "was not", "were not", "negative"]
PSEUDO = ["not only", "no increase", "not enough", "no further", "cannot exclude",
          "not certain", "not necessarily", "no change"]
TERM = ["but", "however", "although", "though", "yet", "while", "whereas",
        ";", ".", "nevertheless", "apart from", "except", "aside from"]
HEDGE = ["suggestive of", "suspicious for", "possible", "possibly", "may",
         "might", "cannot be excluded", "cannot be ruled out", "questionable",
         "equivocal", "not enough distinct", "probable", "likely", "consistent with"]


def negex(r):
    txt, s, e = target_text(r)
    low = " " + re.sub(r"\s+", " ", txt.lower()) + " "
    off = low.find(re.sub(r"\s+", " ", txt[s:e].lower()))
    if off < 0:
        off = s
    left, right = low[:off], low[off + (e - s):]

    for p in PSEUDO:
        if p in low:
            left = left.replace(p, " ")

    def scoped(seg, cues, reverse):
        """A cue counts only if no termination term sits between it and the target."""
        for c in cues:
            for m in re.finditer(r"\b" + re.escape(c) + r"\b", seg):
                between = seg[m.end():] if not reverse else seg[:m.start()]
                if len(between.split()) > 30:
                    continue
                if any(t in between for t in TERM):
                    continue
                return True
        return False

    if scoped(left, NEG_PRE, False) or scoped(right, NEG_POST, True):
        return "absent"
    if any(h in low for h in HEDGE):
        return "uncertain"
    return "present"


# ---------------------------------------------------------------- bert

_BERT = {}


def bert(r):
    if not _BERT:
        import torch
        from transformers import (AutoTokenizer,
                                  AutoModelForSequenceClassification)
        m = "bvanaken/clinical-assertion-negation-bert"
        _BERT["tok"] = AutoTokenizer.from_pretrained(m)
        _BERT["mod"] = AutoModelForSequenceClassification.from_pretrained(m).eval()
        _BERT["torch"] = torch
    torch = _BERT["torch"]
    txt, s, e = target_text(r)
    marked = txt[:s] + " [entity] " + txt[s:e] + " [entity] " + txt[e:]
    enc = _BERT["tok"](marked, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        out = _BERT["mod"](**enc).logits.argmax(-1).item()
    return {0: "present", 1: "absent", 2: "uncertain"}[out]


# ---------------------------------------------------------------- llm

SHOTS = [
    ("ulceration",
     "(A) Skin biopsy showing intact epidermis with no surface ulceration (H&E, x40).",
     "absent"),
    ("mitotic_figures_present_in_field",
     "(C) The tumour is densely cellular with numerous mitotic figures (arrows).",
     "present"),
    ("lymphovascular_invasion",
     "Abbreviations: LVI, lymphovascular invasion; IHC, immunohistochemistry.",
     "not_about_panel"),
    ("perineural_invasion",
     "Tumour size, depth of invasion, perineural invasion and margin status were "
     "recorded for every case (Figure 1).",
     "not_about_panel"),
    ("tumour_regression",
     "(B) Focal fibrosis with scattered melanophages, in keeping with partial "
     "tumour regression.",
     "present"),
    ("lymphovascular_invasion",
     "(D) Occasional clusters are seen close to vessels, but the appearances are "
     "not sufficient for a definitive diagnosis of vascular invasion.",
     "uncertain"),
]

PROMPT = """You are labelling a panel of a figure from a pathology paper.

The factor is: {factor}
The text describing this panel is:
{text}

Decide which ONE of these describes the factor in THIS panel:
present          - the text says this finding is there, in this image
absent           - the text says this finding is NOT there
uncertain        - the text hedges; it may or may not be there
not_about_panel  - the term appears, but is not describing what this image shows
                   (an abbreviation list, a list of variables the study recorded,
                   a different panel, or the word used in an unrelated sense)

Answer with one word only."""


def llm_batch(rows):
    import urllib.request
    msgs_shots = []
    for fac, txt, lab in SHOTS:
        msgs_shots.append({"role": "user",
                           "content": PROMPT.format(factor=fac, text=txt)})
        msgs_shots.append({"role": "assistant", "content": lab})
    out = []
    for r in rows:
        txt, _, _ = target_text(r)
        body = json.dumps({
            "model": MODEL,
            "messages": msgs_shots + [{"role": "user", "content": PROMPT.format(
                factor=r["factor"], text=txt[:1500])}],
            "temperature": 0.0, "max_tokens": 12,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode()
        req = urllib.request.Request(
            "http://localhost:8000/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            c = json.load(resp)["choices"][0]["message"]["content"]
        w = re.split(r"</think>", c)[-1].strip().lower()
        w = re.sub(r"[^a-z_]", " ", w).split()
        pred = next((x for x in reversed(w)
                     if x in ("present", "absent", "uncertain", "not_about_panel")),
                    "present")
        out.append(pred)
    return out


MODEL = None


def main(goldp, outp, methods):
    global MODEL
    rows = [json.loads(l) for l in open(goldp)]
    preds = {}
    if "negex" in methods:
        preds["negex"] = [negex(r) for r in rows]
        print("negex done")
    if "bert" in methods:
        preds["bert"] = [bert(r) for r in rows]
        print("bert done")
    if "llm" in methods:
        import urllib.request
        with urllib.request.urlopen("http://localhost:8000/v1/models") as resp:
            MODEL = json.load(resp)["data"][0]["id"]
        preds["llm"] = llm_batch(rows)
        print("llm done")
    with open(outp, "w") as fh:
        for i, r in enumerate(rows):
            fh.write(json.dumps({
                "id": r["id"], "factor": r["factor"], "gold": r["label"],
                **{m: preds[m][i] for m in preds}}) + "\n")
    print(f"-> {outp}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2],
         sys.argv[3:] or ["negex", "bert", "llm"])
