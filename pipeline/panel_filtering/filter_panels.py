"""Filter gate-positive panels to curated-human articles using MeSH check tags.

    python filter_panels.py --gate .../gate_positive.jsonl --mesh work/mesh.jsonl \
        --map work/pmcid_pmid.tsv --out .../human

Rule:  keep a panel iff its article has  Humans AND NOT Animals.

`Humans ∧ ¬Animals` rather than just `Humans` on purpose. Articles carrying both are
comparative or xenograft studies, and MeSH has a documented quirk here: indexing
guidelines withhold `Humans` from animal models of human disease, so a mouse bearing
a human tumour may be tagged either way. Requiring the absence of `Animals` sidesteps
the ambiguity instead of trying to adjudicate it -- at the cost of discarding ~10% of
articles, which we can afford.

Every output record carries `species_source` and the raw flags, so a downstream
consumer can see exactly why a panel was kept and can re-derive a looser rule without
re-fetching anything.
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True)
    ap.add_argument("--mesh", default="work/mesh.jsonl")
    ap.add_argument("--map", default="work/pmcid_pmid.tsv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    pmid = {}
    for l in open(a.map):
        p, m = l.rstrip("\n").split("\t")
        pmid[p] = m
    mesh = {}
    for l in open(a.mesh):
        r = json.loads(l)
        mesh[r["pmid"]] = r
    print(f"{len(pmid):,} pmcid->pmid, {len(mesh):,} mesh records", flush=True)

    cls = Counter()
    art_cls = {}
    for pc, pm in pmid.items():
        r = mesh.get(pm)
        if r is None:
            k = "no_pubmed_record"
        elif not r["mesh_indexed"]:
            k = "not_mesh_indexed"
        elif r["humans"] and not r["animals"]:
            k = "human"
        elif r["animals"] and not r["humans"]:
            k = "animal"
        elif r["humans"] and r["animals"]:
            k = "both"
        else:
            k = "neither"
        art_cls[pc] = k

    n_panel = Counter()
    kept = 0
    fh = (out / "panels_human.jsonl").open("w")
    for l in open(a.gate):
        p = json.loads(l)
        k = art_cls.get(p["pmcid"], "no_pmid")
        n_panel[k] += 1
        if k == "human":
            r = mesh[pmid[p["pmcid"]]]
            fh.write(json.dumps({**p, "pmid": r["pmid"],
                                 "species": "human", "species_source": "mesh_check_tag",
                                 "mesh_humans": True, "mesh_animals": False,
                                 "mesh_species_terms": r["species_terms"],
                                 "journal": r["journal"]}) + "\n")
            kept += 1
    fh.close()

    tot = sum(n_panel.values())
    print(f"\npanels by article species class:")
    for k, v in n_panel.most_common():
        print(f"  {k:20s} {v:9,}  {100*v/tot:5.1f}%")
    print(f"\nKEPT {kept:,} panels -> {out/'panels_human.jsonl'}")
    art = Counter(art_cls.values())
    json.dump({"rule": "Humans AND NOT Animals",
               "panels_total": tot, "panels_kept": kept,
               "panels_by_class": dict(n_panel),
               "articles_by_class": dict(art),
               "articles_total": len(art_cls),
               "articles_kept": art.get("human", 0)},
              open(out / "filter_stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
