"""Patient-slide-feature-label manifests for TCGA-COAD (development) and TCGA-READ (held-out).

    python cohort.py

Rules (fixed 2026-11-07, before any model is fitted on these cohorts):
- Slides: GDC diagnostic slides whose barcode sample field is 01 (primary tumour) and portion
  "Z-00-DX" (formalin-fixed diagnostic slide). Patient = first 12 barcode characters.
- Index diagnosis records: a case's diagnosis records whose tissue_or_organ_of_origin is a
  colorectal site or missing/"Not Reported", and whose primary_diagnosis is not a non-colorectal
  histology (squamous, basal cell, melanoma, etc.). Other records describe other malignancies.
- Endpoint values are pooled over index records:
    lymphatic invasion (pathology_details.lymphatic_invasion_present): Yes -> 1, No -> 0;
    nodal status (ajcc_pathologic_n): N0 -> 0; N1, N1a, N1b, N1c, N2, N2a, N2b -> 1.
  Missing, Unknown, NX and indeterminate values are excluded. If index records disagree after
  mapping, the patient is flagged as conflicting and excluded for that endpoint.
  Vascular invasion is recorded separately and never merged with lymphatic invasion.
- Feature coverage per encoder: every eligible slide of the patient must have a feature file;
  patients with partial coverage are excluded for that encoder and listed.
Writes ../manifest/{coad,read}_manifest.json and ../manifest/COHORT_AUDIT.md.
"""
import os
from pathlib import Path


def _dir(var):
    v = os.environ.get(var)
    if v is None:
        raise SystemExit(f"set ${var}")
    return Path(v)
import json
import re
from collections import Counter
from pathlib import Path

ROOT = _dir("PACE_WORK")
A = _dir("PACE_WORK")
OUT = _dir("PACE_COHORTS")
ENCODERS = ["dinov3", "gigapath", "hoptimus0", "kaiko-vit_base_patch16_224",
            "kaiko-vit_base_patch8_224", "kaiko-vit_small_patch16_224",
            "kaiko-vit_small_patch8_224", "lunit-vits8", "midnight12k", "phikon", "phikon_v2",
            "resnet50", "uni_v1", "uni_v2", "virchow", "virchow2"]
CRC_SITE = re.compile(r"colon|rect|cecum|caecum|flexure|appendix|large intestine", re.I)
NON_CRC_HIST = re.compile(r"squamous|basal cell|melanoma|lymphoma|leukemia|sarcoma|ductal|lobular|"
                          r"urothelial|transitional|hepatocellular|neuroendocrine|small cell", re.I)
LI_MAP = {"Yes": 1, "No": 0}
N_MAP = {"N0": 0, "N1": 1, "N1a": 1, "N1b": 1, "N1c": 1, "N2": 1, "N2a": 1, "N2b": 1}


def index_records(case):
    out = []
    for d in case.get("diagnoses") or []:
        site = d.get("tissue_or_organ_of_origin")
        hist = d.get("primary_diagnosis") or ""
        site_ok = site in (None, "Not Reported", "Unknown") or bool(CRC_SITE.search(site))
        if site_ok and not NON_CRC_HIST.search(hist):
            out.append(d)
    return out


def endpoint(records, kind):
    raw, mapped = [], set()
    for d in records:
        if kind == "li":
            vals = [pd.get("lymphatic_invasion_present") for pd in d.get("pathology_details") or []]
            m = LI_MAP
        elif kind == "vi":
            vals = [pd.get("vascular_invasion_present") for pd in d.get("pathology_details") or []]
            m = LI_MAP
        else:
            vals = [d.get("ajcc_pathologic_n")]
            m = N_MAP
        for v in vals:
            if v is not None:
                raw.append(v)
            if v in m:
                mapped.add(m[v])
    if len(mapped) == 1:
        return mapped.pop(), raw, "ok"
    if len(mapped) > 1:
        return None, raw, "conflict"
    return None, raw, "missing"


def build(project):
    cases = json.load(open(ROOT / f"data/raw/TCGA/{project}/clinical/gdc_cases.json"))
    man = json.load(open(ROOT / f"data/raw/TCGA/{project}/clinical/manifest.json"))
    wsi_dir = ROOT / f"data/raw/TCGA/{project}/wsi/diagnostic"
    coords_dir = ROOT / f"data/preprocessed/TCGA/{project}/trident/20x_224px_0px_overlap/patches"
    feat = {e: A / f"database/embeddings/TCGA/{project}/{e}" for e in ENCODERS}
    slides_by_pat, slide_excl = {}, Counter()
    for f in man:
        name = f["file_name"]
        stem = name[:-4] if name.endswith(".svs") else name
        bc = stem.split(".")[0]                     # TCGA-XX-XXXX-01Z-00-DX1
        parts = bc.split("-")
        if len(parts) < 6 or not parts[5].startswith("DX"):
            slide_excl["not_diagnostic_DX"] += 1
            continue
        if parts[3][:2] != "01":
            slide_excl["not_primary_tumour_01"] += 1
            continue
        if not (wsi_dir / name).exists():
            slide_excl["wsi_missing"] += 1
            continue
        slides_by_pat.setdefault(bc[:12], []).append(stem)
    by_case = {c["submitter_id"]: c for c in cases}
    pats = {}
    for p, slides in sorted(slides_by_pat.items()):
        c = by_case.get(p)
        recs = index_records(c) if c else []
        li, li_raw, li_s = endpoint(recs, "li")
        vi, vi_raw, vi_s = endpoint(recs, "vi")
        n, n_raw, n_s = endpoint(recs, "n")
        has_coords = [s for s in slides if (coords_dir / f"{s}_patches.h5").exists()]
        cov = {e: all((feat[e] / f"{s}.h5").exists() for s in has_coords) and len(has_coords) > 0
               for e in ENCODERS}
        pats[p] = {"slides": sorted(slides), "slides_with_coords": sorted(has_coords),
                   "n_index_records": len(recs), "n_diagnosis_records": len((c or {}).get("diagnoses") or []),
                   "lymphatic_invasion": li, "li_raw": li_raw, "li_status": li_s,
                   "vascular_invasion": vi, "vi_raw": vi_raw, "vi_status": vi_s,
                   "nodal_positive": n, "n_raw": n_raw, "n_status": n_s,
                   "feature_coverage": cov, "clinical_found": c is not None}
    return pats, slide_excl


def summarise(name, pats, slide_excl):
    L = [f"## {name}", ""]
    n_sl = sum(len(v["slides"]) for v in pats.values())
    n_co = sum(len(v["slides_with_coords"]) for v in pats.values())
    L += [f"- Patients with ≥1 eligible primary-tumour diagnostic slide: {len(pats)}; slides: {n_sl}; "
          f"slides with tissue coordinates: {n_co}",
          f"- Slide exclusions: {dict(slide_excl) or 'none'}",
          f"- Patients without a clinical record: {sum(not v['clinical_found'] for v in pats.values())}",
          f"- Patients with >1 slide: {sum(len(v['slides']) > 1 for v in pats.values())}; "
          f"with >1 diagnosis record: {sum(v['n_diagnosis_records'] > 1 for v in pats.values())}", ""]
    for key, st, lab in [("lymphatic_invasion", "li_status", "Lymphatic invasion (primary)"),
                         ("nodal_positive", "n_status", "Nodal status N0 vs N+ (secondary)"),
                         ("vascular_invasion", "vi_status", "Vascular invasion (recorded separately, not an endpoint)")]:
        s = Counter(v[st] for v in pats.values())
        cls = Counter(v[key] for v in pats.values() if v[st] == "ok")
        L += [f"**{lab}:** usable {s['ok']} (positive {cls.get(1, 0)}, negative {cls.get(0, 0)}); "
              f"missing/unknown {s['missing']}; conflicting records {s['conflict']}"]
        conf = [p for p, v in pats.items() if v[st] == "conflict"]
        if conf:
            L.append(f"  - conflicting: {', '.join(conf)}")
    L += ["", "| encoder | patients with full feature coverage | LI-usable | N-usable |", "|---|---|---|---|"]
    for e in ENCODERS:
        cov = [p for p, v in pats.items() if v["feature_coverage"][e]]
        L.append(f"| {e} | {len(cov)} | {sum(pats[p]['li_status'] == 'ok' for p in cov)} | "
                 f"{sum(pats[p]['n_status'] == 'ok' for p in cov)} |")
    return L


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    coad, ce = build("COAD")
    read, re_ = build("READ")
    overlap = sorted(set(coad) & set(read))
    tss = lambda ps: Counter(p.split("-")[1] for p in ps)  # noqa: E731
    for n, d in [("coad", coad), ("read", read)]:
        json.dump(d, open(OUT / f"{n}_manifest.json", "w"), indent=1)
    shared_sites = sorted(set(tss(coad)) & set(tss(read)))
    L = ["# COAD / READ cohort audit (generated by cohort.py; rules in its docstring)", ""]
    L += summarise("TCGA-COAD (development)", coad, ce) + [""]
    L += summarise("TCGA-READ (held-out validation; outcomes not used for development)", read, re_) + [""]
    L += ["## Disjointness and contributing centres", "",
          f"- Patients in both cohorts: {len(overlap)} {overlap if overlap else ''}",
          f"- Tissue source sites: COAD {len(tss(coad))}, READ {len(tss(read))}, shared {len(shared_sites)} "
          f"({', '.join(shared_sites)})"]
    (_dir("PACE_COHORTS") / "COHORT_AUDIT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
