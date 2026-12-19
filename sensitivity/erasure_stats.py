""" numbers: the distribution of factor-erasure effects, per endpoint.

    erasure_stats.py

Reads the completed glass-out polarity grid (21 encoders x 7 settings x 8 factors) and
reports, per setting: median and IQR of the signed AUC loss in percentage points, how many
effects exceed one point, how many exceed their own random-direction reference, and the
split between losses and gains. Also the three model-version families on VisioMel relapse.

dAUC = 100 * (AUC_original - AUC_erased) at alpha 1.0, so positive means discrimination
deteriorated. The random reference for an encoder-setting is the largest absolute change
over its five random directions, which is the band used in the published appendix.
"""
import argparse, json, glob, os
import numpy as np

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("runs", help="directory of <encoder>_leace.json from leace_intervene.py")
_ap.add_argument("--out", required=True, help="output directory")
_ap.add_argument("--tag", default="", help="run tag in the filenames, e.g. _tis for tissue-masked")
_a = _ap.parse_args()
O, OUT, TAG = _a.runs, _a.out, _a.tag
os.makedirs(OUT, exist_ok=True)
SETTINGS = [("", "VisioMel relapse"), ("_ulceration", "VisioMel ulceration"),
            ("_breslow2", "VisioMel Breslow >=2mm"), ("_coad_li", "COAD lymphatic invasion"),
            ("_coad_n", "COAD nodal status"), ("_read_li", "READ lymphatic invasion"),
            ("_read_n", "READ nodal status"),
            ("_coadread_li", "COADREAD lymphatic invasion"),
            ("_coadread_n", "COADREAD nodal status")]
ENCS = ["uni_v1", "uni_v2", "virchow", "virchow2", "gigapath", "hoptimus0", "midnight12k",
        "phikon", "phikon_v2", "dinov3", "lunit-vits8", "resnet50",
        "kaiko-vit_small_patch8_224", "kaiko-vit_small_patch16_224",
        "kaiko-vit_base_patch8_224", "kaiko-vit_base_patch16_224",
        "conch_v1", "conch_v15", "plip", "biomedclip", "clip_vit_b32"]

rows, summ = [], {}
for sfx, name in SETTINGS:
    eff, above, base = [], 0, []
    for e in ENCS:
        p = f"{O}/{e}{sfx}_common_pol8{TAG}_leace.json"
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        band = max(abs(v) for v in d["random_control"]["d_auc"]) * 100
        base.append(d["baseline_auc"])
        for f in d["factors"]:
            v = -d["per_factor"][f]["by_alpha"]["1.0"]["d_auc"] * 100
            eff.append(v)
            if v > band:
                above += 1
            rows.append({"setting": name, "encoder": e, "factor": f,
                         "d_auc_pp": float(v), "random_band_pp": float(band),
                         "above_random": bool(v > band), "baseline_auc": d["baseline_auc"]})
    eff = np.array(eff)
    q1, med, q3 = np.percentile(eff, [25, 50, 75])
    summ[name] = {"n_effects": int(len(eff)), "median_pp": float(med),
                  "iqr": [float(q1), float(q3)], "gt1pp": int((eff > 1).sum()),
                  "lt_minus1pp": int((eff < -1).sum()), "above_random": int(above),
                  "positive": int((eff > 0).sum()), "max_pp": float(eff.max()),
                  "min_pp": float(eff.min()),
                  "mean_baseline_auc": float(np.mean(base))}
    print(f"{name:26s} n={len(eff):4d}  median {med:+.2f}  IQR [{q1:+.2f},{q3:+.2f}]  "
          f">1pp {int((eff>1).sum()):3d}  <-1pp {int((eff<-1).sum()):3d}  "
          f"above random {above:3d}  max {eff.max():+.2f}")

# model-version families on VisioMel relapse
FAM = [("uni_v1", "uni_v2", "UNI -> UNI2"), ("virchow", "virchow2", "Virchow -> Virchow2"),
       ("phikon", "phikon_v2", "Phikon -> Phikon-v2")]
fam = {}
print("\nmodel families, VisioMel relapse (dAUC pp per factor):")
for a_, b_, nm in FAM:
    da = json.load(open(f"{O}/{a_}_common_pol8{TAG}_leace.json"))
    db = json.load(open(f"{O}/{b_}_common_pol8{TAG}_leace.json"))
    facs = da["factors"]
    va = {f: -da["per_factor"][f]["by_alpha"]["1.0"]["d_auc"] * 100 for f in facs}
    vb = {f: -db["per_factor"][f]["by_alpha"]["1.0"]["d_auc"] * 100 for f in facs}
    fam[nm] = {"older": a_, "newer": b_, "baseline_older": da["baseline_auc"],
               "baseline_newer": db["baseline_auc"], "factors": facs,
               "older_pp": [va[f] for f in facs], "newer_pp": [vb[f] for f in facs],
               "delta_pp": [vb[f] - va[f] for f in facs]}
    print(f"  {nm}  baseline {da['baseline_auc']:.3f} -> {db['baseline_auc']:.3f}")
    for f in facs:
        print(f"     {f:28s} {va[f]:+6.2f} -> {vb[f]:+6.2f}   ({vb[f]-va[f]:+.2f})")

json.dump({"per_setting": summ, "families": fam, "rows": rows},
          open(f"{OUT}/erasure_stats.json", "w"), indent=1)
print(f"\n-> {OUT}/erasure_stats.json")
