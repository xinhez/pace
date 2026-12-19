"""Second pass: drop xenograft / animal-host panels from the human-filtered set.

    python drop_xenograft.py --panels .../panels_human.jsonl \
        --mesh-full work/mesh_full.jsonl --out .../human_clinical

A xenograft figure shows human tumour cells growing in a mouse: the cells are human,
the host and stroma are not. `Humans AND NOT Animals` lets these through because MeSH
records that a human cell line was studied. The 100-panel verification found exactly
one failure and it was this -- a U87 xenograft dosed at 5 mg/kg.

For a knowledge base meant to retrieve against patient slides, a xenograft is not a
clinical specimen, so it is dropped.

Two independent signals, unioned:

  MeSH     curated terms that mark a transplantation study: Heterografts,
           Xenograft Model Antitumor Assays, Transplantation Heterologous,
           Neoplasm Transplantation, Mice Nude, Mice SCID, Mice Inbred NOD.
           Article level. Preferred, because it is curated rather than inferred.

  caption  author language: xenograft, nude mice, orthotopic, mg/kg, athymic,
           NOD-SCID, PDX. Catches studies MeSH did not index this way.

Applied at ARTICLE level, not figure level: if a paper is a xenograft study, its
histology figures are likely xenograft even when an individual caption does not say
so. That is the conservative direction for a clinical corpus.

Every dropped panel is written to panels_dropped_xenograft.jsonl with the reason, so
the decision is auditable and reversible without re-fetching.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

# MEASURED on the 28,549 human-classified articles: the mouse-strain terms are
# STRUCTURALLY IMPOSSIBLE here. MeSH always applies `Animals` alongside `Mice`, and
# the upstream rule already required NOT Animals -- so `Mice, Nude`, `Mice, SCID`,
# `Mice` and `Animals` all occur 0 times. The only MeSH terms that actually fire are
# the transplantation ones, and they are rare (~35 articles total):
#     Heterografts 11 | Xenograft Model Antitumor Assays 19
#     Transplantation, Heterologous 4 | Neoplasm Transplantation 5 | Mice, Inbred NOD 1
# So MeSH is the WEAKER signal for this subset, not the stronger one -- the expectation
# was wrong, and the caption regex does most of the work. MeSH is kept because those
# ~35 are curated and free.
MESH_XENO = {"Heterografts", "Xenograft Model Antitumor Assays",
             "Transplantation, Heterologous", "Neoplasm Transplantation",
             "Mice, Inbred NOD"}
CAP_XENO = re.compile(
    r"xenograft|\bnude mice\b|\bnude mouse\b|orthotopic|\bmg/kg\b|athymic|"
    r"NOD[- ]SCID|patient[- ]derived xenograft|\bPDX\b|"
    r"subcutaneous(?:ly)? (?:injected|implanted|inoculated)", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", required=True)
    ap.add_argument("--mesh-full", default="work/mesh_full.jsonl")
    ap.add_argument("--figures", required=True, help="all_figures.jsonl from panel splitting")
    ap.add_argument("--out", required=True)
    ap.add_argument("--level", choices=["article", "figure"], default="article",
                    help="article: drop every panel from a flagged article (conservative, "
                         "over-fires on mixed papers). figure: drop only panels whose own "
                         "figure caption is flagged (keeps human figures in mixed papers, "
                         "misses xenograft figures with silent captions).")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    mesh = {}
    for l in open(a.mesh_full):
        r = json.loads(l)
        mesh[r["pmid"]] = set(r["mesh"])

    rows = [json.loads(l) for l in open(a.panels)]
    want = {r["image"] for r in rows}
    cap = {}
    for l in open(a.figures):
        d = json.loads(l)
        if d["image"] in want:
            cap[d["image"]] = d.get("caption") or ""

    # article-level flags
    art_mesh, art_cap = {}, {}
    for r in rows:
        pc = r["pmcid"]
        hit = MESH_XENO & mesh.get(r["pmid"], set())
        if hit:
            art_mesh[pc] = sorted(hit)
        if CAP_XENO.search(cap.get(r["image"], "")):
            art_cap.setdefault(pc, []).append(
                CAP_XENO.search(cap[r["image"]]).group(0).lower())

    kept, dropped = [], []
    why = Counter()
    for r in rows:
        pc = r["pmcid"]
        if a.level == "article":
            m, c = pc in art_mesh, pc in art_cap
        else:
            # figure level: MeSH is article-scoped so it still applies article-wide,
            # but the caption signal is restricted to this panel's own figure
            m = pc in art_mesh
            c = bool(CAP_XENO.search(cap.get(r["image"], "")))
        if m or c:
            reason = "mesh+caption" if (m and c) else "mesh" if m else "caption"
            why[reason] += 1
            dropped.append({**r, "drop_reason": reason,
                            "mesh_xeno_terms": art_mesh.get(pc, []),
                            "caption_xeno_match": sorted(set(art_cap.get(pc, [])))})
        else:
            kept.append({**r, "clinical_human": True})

    with (out / "panels_human_clinical.jsonl").open("w") as fh:
        for r in kept:
            fh.write(json.dumps(r) + "\n")
    with (out / "panels_dropped_xenograft.jsonl").open("w") as fh:
        for r in dropped:
            fh.write(json.dumps(r) + "\n")

    print(f"in     {len(rows):,}")
    print(f"kept   {len(kept):,}  ({100*len(kept)/len(rows):.1f}%)")
    print(f"dropped{len(dropped):8,}  ({100*len(dropped)/len(rows):.1f}%)")
    for k, v in why.most_common():
        print(f"    by {k:14s} {v:7,}")
    print(f"articles flagged: mesh {len(art_mesh):,}  caption {len(art_cap):,}")
    json.dump({"panels_in": len(rows), "panels_kept": len(kept),
               "panels_dropped": len(dropped), "dropped_by_reason": dict(why),
               "articles_flagged_mesh": len(art_mesh),
               "articles_flagged_caption": len(art_cap),
               "mesh_terms": sorted(MESH_XENO),
               "caption_regex": CAP_XENO.pattern,
               "level": a.level},
              open(out / "xenograft_drop_stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
