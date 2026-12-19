"""Factor-term matching: the regex, the term lookup and the normaliser.

Built from the adopted term list, `pipeline/factor_terms.json` by default. Both
sides of a match normalise identically: captions write "well differentiated",
guidelines write "well-differentiated", and the panel tokenizer spaces
punctuation out, so case and the dash/underscore/slash family fold to one space.
"""
import json
import re
from pathlib import Path

_DASHES = re.compile(r"[\u2010-\u2015\u2212]")
_TOSPACE = re.compile(r"[-_/\\]+")
_WS = re.compile(r"\s+")

TERMS = Path(__file__).resolve().parent / "factor_terms.json"


def norm(s):
    return _WS.sub(" ", _TOSPACE.sub(" ", _DASHES.sub("-", s))).strip().lower()


def build(terms=TERMS):
    """Return (RX, LOOK): one regex over every adopted term, and term -> factor."""
    spec = json.load(open(terms))["coordinates"]
    look = {}
    for factor, d in spec.items():
        for entry in d.get("adopt", []):
            t = entry["term"] if isinstance(entry, dict) else entry
            look[norm(t)] = factor
    if not look:
        raise ValueError(f"no adopted terms in {terms}")
    alts = sorted(look, key=len, reverse=True)
    rx = re.compile(r"\b(?:%s)\b" % "|".join(re.escape(a) for a in alts), re.I)
    return rx, look


RX, LOOK = build()
