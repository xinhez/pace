"""Fetch MeSH check tags from PubMed for a list of PMIDs.

    python fetch_mesh.py --map work/pmcid_pmid.tsv --out work/mesh.jsonl

Why MeSH rather than text mining: `Humans` and `Animals` are *check tags* -- MeSH
headings NLM indexers consider for every article as a routine step. They are
human-curated, so they are more reliable than any automated tagger, all of which are
themselves validated against curated labels. Measured alternatives at document level
(LINNAEUS 98% recall / 90% precision) would mislabel roughly 1 article in 10, which
propagates to every panel in it.

The cost is coverage: ~47% of PMC articles are not MEDLINE-indexed and carry no MeSH
at all. That is accepted deliberately -- there are 495,967 gate-positive panels and
the downstream work needs far fewer, so certainty is worth more than volume.

Politeness: NCBI permits 3 requests/s without an API key. This sleeps 0.4 s between
requests (2.5/s) and posts 200 PMIDs per request, so ~670 requests cover the corpus.
Set NCBI_API_KEY to raise the ceiling to 10/s. Resume-safe: PMIDs already recorded in
the output are skipped, so an interrupted run continues.
"""
import argparse
import json
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
BATCH = 200
SLEEP = 0.4
RX_ART = re.compile(r"<PubmedArticle>.*?</PubmedArticle>", re.S)
RX_PMID = re.compile(r"<PMID[^>]*>(\d+)</PMID>")
RX_DESC = re.compile(r'<DescriptorName UI="[^"]*"(?: MajorTopicYN="[YN]")?>([^<]*)</DescriptorName>')
RX_JOUR = re.compile(r"<Title>([^<]*)</Title>")


def fetch(pmids, key=None):
    data = {"db": "pubmed", "retmode": "xml", "id": ",".join(pmids)}
    if key:
        data["api_key"] = key
    req = urllib.request.Request(
        EUTILS, data=urllib.parse.urlencode(data).encode(),
        headers={"User-Agent": "work/1.0 (research; panel species filter)"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            if attempt == 3:
                raise
            # exponential backoff: a transient 429/500 must not lose a whole batch
            time.sleep(2 ** attempt * 2)
    return ""


def parse(xml):
    out = []
    for block in RX_ART.findall(xml):
        pm = RX_PMID.search(block)
        if not pm:
            continue
        indexed = "<MeshHeading>" in block
        desc = set(RX_DESC.findall(block)) if indexed else set()
        jt = RX_JOUR.search(block)
        out.append({"pmid": pm.group(1), "mesh_indexed": indexed,
                    "humans": "Humans" in desc, "animals": "Animals" in desc,
                    "species_terms": sorted(d for d in desc if d in SPECIES),
                    "journal": jt.group(1) if jt else None})
    return out


SPECIES = {"Humans", "Animals", "Mice", "Rats", "Rabbits", "Dogs", "Cats", "Swine",
           "Sheep", "Cattle", "Chickens", "Zebrafish", "Guinea Pigs", "Macaca",
           "Horses", "Goats", "Primates", "Hamsters", "Xenopus", "Drosophila",
           "Caenorhabditis elegans", "Mice, Inbred C57BL", "Mice, Inbred BALB C",
           "Mice, Nude", "Mice, Transgenic", "Mice, Knockout", "Rats, Wistar",
           "Rats, Sprague-Dawley", "Disease Models, Animal"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="work/pmcid_pmid.tsv")
    ap.add_argument("--out", default="work/mesh.jsonl")
    a = ap.parse_args()
    key = os.environ.get("NCBI_API_KEY")

    pmids = [l.rstrip("\n").split("\t")[1] for l in open(a.map)]
    done = set()
    p = Path(a.out)
    if p.exists():
        for l in open(p):
            done.add(json.loads(l)["pmid"])
    todo = [x for x in pmids if x not in done]
    print(f"{len(pmids):,} pmids, {len(done):,} already fetched, {len(todo):,} to do",
          flush=True)
    if key:
        print("using NCBI_API_KEY", flush=True)

    t0, n = time.perf_counter(), 0
    with p.open("a") as fh:
        for i in range(0, len(todo), BATCH):
            chunk = todo[i:i + BATCH]
            recs = parse(fetch(chunk, key))
            for r in recs:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            n += len(recs)
            if (i // BATCH) % 20 == 0:
                el = time.perf_counter() - t0
                rate = n / max(el, 1e-9)
                print(f"  {i+len(chunk):,}/{len(todo):,}  {rate:.0f} pmid/s  "
                      f"ETA {(len(todo)-i-len(chunk))/max(rate,1e-9)/60:.1f} min",
                      flush=True)
            time.sleep(SLEEP)
    print(f"fetched {n:,} records in {(time.perf_counter()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
