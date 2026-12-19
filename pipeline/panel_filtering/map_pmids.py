import os
"""Map each gate-positive article's PMCID to its PubMed PMID.

    python map_pmids.py --gate .../gate_positive.jsonl --out work/pmcid_pmid.tsv

PMIDs come from the article's own nxml (`<article-id pub-id-type="pmid">`), not from
a network lookup -- we already have the XML, and a local read is both faster and not
subject to an API being unavailable. Only the first 20 KB of each file is scanned;
article-id elements live in the front matter.
"""
import argparse
import json
import re
from pathlib import Path

XML = Path(os.environ.get("PACE_XML", "xml"))
RX = re.compile(r'<article-id pub-id-type="pmid">\s*(\d+)')


def nxml_path(pmcid):
    n = int(pmcid[3:])
    lo = (n // 100000) * 100000
    return XML / f"PMC{lo:09d}-{lo+99999:09d}" / f"{pmcid}.nxml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True)
    ap.add_argument("--out", default="work/pmcid_pmid.tsv")
    a = ap.parse_args()

    pmcids = set()
    for line in open(a.gate):
        pmcids.add(json.loads(line)["pmcid"])
    print(f"{len(pmcids):,} distinct gate-positive articles", flush=True)

    found = missing = nofile = 0
    with open(a.out, "w") as fh:
        for i, p in enumerate(sorted(pmcids), 1):
            f = nxml_path(p)
            if not f.exists():
                nofile += 1
                continue
            with open(f, errors="ignore") as src:
                head = src.read(20000)
            m = RX.search(head)
            if m:
                fh.write(f"{p}\t{m.group(1)}\n")
                found += 1
            else:
                missing += 1
            if i % 20000 == 0:
                print(f"  {i:,}/{len(pmcids):,}", flush=True)
    print(f"PMID found {found:,}  no PMID {missing:,}  nxml missing {nofile:,}")


if __name__ == "__main__":
    main()
