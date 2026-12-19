"""Metrics, paired uncertainty, controls, stability and the TIL readout.

    python analyze.py --dataset tiger --encoder midnight12k

Reads the per-task files from cross_validate.py; never refits anything. A condition with fewer than
25 task files is listed as INCOMPLETE and is left out of every table rather than evaluated
on a partial set of folds. Writes <out>/results/<encoder>/results.json and RESULTS.md, and
oof/<condition>.npz (5 repeats x n slides).
"""
import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from common import DATASETS, N_DRAWS, dump_json, save_npz

spec = importlib.util.spec_from_file_location("cv", Path(__file__).with_name("cross_validate.py"))
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)


def rho(p, y):
    return float(spearmanr(p, y).correlation)


def mae(p, y):
    return float(np.abs(p - y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tiger")
    ap.add_argument("--encoder", default="midnight12k")
    a = ap.parse_args()
    D = DATASETS[a.dataset]
    d = cv.Data(a.dataset, a.encoder)
    y, grp, n = d.y, d.group, len(d.y)
    tdir = D["out"] / "cv" / a.encoder / "tasks"
    rdir = D["out"] / "results" / a.encoder

    # ---- collect OOF predictions
    oof, incomplete, extra = {}, {}, defaultdict(list)
    for cdir in sorted(p for p in tdir.iterdir() if p.is_dir() and not p.name.startswith("_")):
        files = sorted(cdir.glob("r*f*.npz"))
        if len(files) != cv.REPEATS * cv.FOLDS:
            incomplete[cdir.name] = len(files)
            continue
        P = np.full((cv.REPEATS, n), np.nan)
        for fp in files:
            z = np.load(fp)
            r = int(fp.stem[1])
            P[r, z["test_idx"]] = z["pred"]
            if "coef_std" in z:
                extra[cdir.name].append(z["coef_std"])
        assert np.isfinite(P).all(), cdir.name
        oof[cdir.name] = P
        save_npz(D["out"] / "oof" / a.encoder / f"{cdir.name.replace('|', '__')}.npz",
                 ids=np.array(d.ids), y=y, group=grp, pred=P)
    avg = {c: P.mean(0) for c, P in oof.items()}

    # ---- per-condition metrics
    table = {}
    for c, p in avg.items():
        per_rep = [(rho(P, y), mae(P, y)) for P in oof[c]]
        table[c] = {"spearman": rho(p, y), "mae": mae(p, y),
                    "spearman_repeat_sd": float(np.std([x[0] for x in per_rep])),
                    "mae_repeat_sd": float(np.std([x[1] for x in per_rep])),
                    "by_group_spearman": {g: rho(p[grp == g], y[grp == g])
                                          for g in np.unique(grp)}}

    def paired(c1, c2):
        if c1 not in avg or c2 not in avg:
            return None
        p1, p2 = avg[c1], avg[c2]
        return {"a": c1, "b": c2, "d_spearman": rho(p1, y) - rho(p2, y),
                "d_mae": mae(p1, y) - mae(p2, y)}

    aggs = ["mean", "meantail", "att"]
    comps = {"Q1_concept_vs_null": [paired(f"A|concept|{g}", "null") for g in aggs],
             "Q2_aggregation": [paired(f"A|concept|{x}", f"A|concept|{z}")
                                for x, z in (("meantail", "mean"), ("att", "mean"),
                                             ("att", "meantail"))],
             "Q4_hybrid_vs_residual_only": [paired(f"C|concept|{g}", f"B|raw|{g}") for g in aggs],
             "Q5_hybrid_vs_concept_only": [paired(f"C|concept|{g}", f"A|concept|{g}") for g in aggs],
             "B_vs_null": [paired(f"B|raw|{g}", "null") for g in aggs]}

    # ---- Q3 controls: every draw, and the draw mean, per family and aggregation
    controls = {}
    for fam in ("A", "C"):
        for g in aggs:
            for kind in ("shuffled", "random"):
                draws = [f"{fam}|{kind}{k}|{g}" for k in range(1, N_DRAWS + 1)]
                have = [c for c in draws if c in avg]
                key = f"{fam}|{kind}|{g}"
                if len(have) < N_DRAWS or f"{fam}|concept|{g}" not in avg:
                    controls[key] = {"status": f"incomplete: {len(have)}/{N_DRAWS} draws"}
                    continue
                controls[key] = {
                    "draw_spearman": [table[c]["spearman"] for c in have],
                    "draw_mae": [table[c]["mae"] for c in have],
                    "draw_spearman_mean_sd": [float(np.mean([table[c]["spearman"] for c in have])),
                                              float(np.std([table[c]["spearman"] for c in have]))],
                    "draw_mae_mean_sd": [float(np.mean([table[c]["mae"] for c in have])),
                                         float(np.std([table[c]["mae"] for c in have]))],
                    "concept_minus_drawmean_spearman": table[f"{fam}|concept|{g}"]["spearman"]
                    - float(np.mean([table[c]["spearman"] for c in have])),
                    "concept_minus_drawmean_mae": table[f"{fam}|concept|{g}"]["mae"]
                    - float(np.mean([table[c]["mae"] for c in have])),
                    "per_draw": [paired(f"{fam}|concept|{g}", c) for c in have]}

    # ---- Q6 stability of A|concept|mean coefficients
    import h5py
    with h5py.File(d.sdir / f"{d.ids[0]}.h5", "r") as h:
        factors = [str(x) for x in h.attrs["factors"]]
    stab = None
    if extra.get("A|concept|mean"):
        Cf = np.stack(extra["A|concept|mean"])          # 25 x 23
        med = np.median(Cf, 0)
        stab = {f: {"median": float(med[j]),
                    "iqr": [float(np.percentile(Cf[:, j], 25)), float(np.percentile(Cf[:, j], 75))],
                    "sign_agreement": float(np.mean(np.sign(Cf[:, j]) == np.sign(med[j])))}
                for j, f in enumerate(factors)}
    Sm = d.low["concept"]["mean"]
    corr = spearmanr(Sm).correlation

    # semantic readout: frozen TIL probe, no TIGER training
    ti = factors.index("tumour_infiltrating_lymphocytes")
    ii = factors.index("inflammatory_infiltrate")
    tail = d.low["concept"]["meantail"][:, 23:]
    readout = {}
    for name, j in (("tumour_infiltrating_lymphocytes", ti), ("inflammatory_infiltrate", ii)):
        for agg, M in (("mean", Sm), ("top10", tail)):
            s = M[:, j]
            readout[f"{name}|{agg}"] = {
                "spearman": rho(s, y),
                "by_group": {g: rho(s[grp == g], y[grp == g]) for g in np.unique(grp)}}
    uni = sorted(((f, rho(Sm[:, j], y)) for j, f in enumerate(factors)),
                 key=lambda x: -abs(x[1]))

    res = {"dataset": a.dataset, "encoder": a.encoder, "n_slides": n,
           "groups": {g: int((grp == g).sum()) for g in np.unique(grp)},
           "complete_conditions": sorted(oof), "incomplete_conditions": incomplete,
           "table": table, "comparisons": comps, "controls": controls,
           "coef_stability_A_concept_mean": stab,
           "factor_spearman_corr_slide_means": {"factors": factors, "matrix": corr},
           "til_readout_no_training": readout, "univariate_spearman_mean_scores": uni}
    dump_json(res, rdir / "results.json")
    write_md(res, rdir / "RESULTS.md")
    print(f"complete {len(oof)} conditions; incomplete {incomplete}")


def write_md(r, path):
    T = r["table"]
    f = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
    L = [f"# TIGER CBM pilot results — {r['encoder']} (generated by analyze.py)", "",
         f"n = {r['n_slides']} slides {r['groups']}. OOF predictions averaged over 5 repeats. "
         "Point estimates only. Group labels: 'TCGA' = RUMC, B/S = JB biopsy/resection "
         ".", ""]
    if r["incomplete_conditions"]:
        L += [f"**Incomplete conditions (excluded):** {r['incomplete_conditions']}", ""]
    L += ["## Conditions", "", "| condition | Spearman | MAE | repeat SD (ρ / MAE) | ρ TCGA / B / S |",
          "|---|---|---|---|---|"]
    order = sorted(T, key=lambda c: (c != "null", c.split("|")[0], "concept" not in c, c))
    for c in order:
        t = T[c]
        bg = t["by_group_spearman"]
        L.append(f"| {c} | {f(t['spearman'])} | {t['mae']:.2f} | "
                 f"{t['spearman_repeat_sd']:.3f} / {t['mae_repeat_sd']:.2f} | "
                 f"{f(bg.get('TCGA'))} / {f(bg.get('B'))} / {f(bg.get('S'))} |")
    L += ["", "## Paired comparisons (a − b)", "",
          "| question | a | b | Δρ | Δ MAE |", "|---|---|---|---|---|"]
    for q, rows in r["comparisons"].items():
        for x in rows:
            if x:
                L.append(f"| {q} | {x['a']} | {x['b']} | {x['d_spearman']:+.3f} | "
                         f"{x['d_mae']:+.2f} |")
    L += ["", "## Controls: concept minus the mean of 5 draws", "",
          "| family / control / aggregation | draws ρ (mean ± SD) | concept − draws Δρ | Δ MAE |",
          "|---|---|---|---|"]
    for k, v in r["controls"].items():
        if "status" in v:
            L.append(f"| {k} | {v['status']} | | |")
            continue
        L.append(f"| {k} | {v['draw_spearman_mean_sd'][0]:.3f} ± {v['draw_spearman_mean_sd'][1]:.3f} | "
                 f"{v['concept_minus_drawmean_spearman']:+.3f} | "
                 f"{v['concept_minus_drawmean_mae']:+.2f} |")
    L += ["", "## Frozen TIL readout (no TIGER training)", "", "| score | ρ | TCGA / B / S |",
          "|---|---|---|"]
    for k, v in r["til_readout_no_training"].items():
        bg = v["by_group"]
        L.append(f"| {k} | {v['spearman']:.3f} | "
                 f"{f(bg.get('TCGA'))} / {f(bg.get('B'))} / {f(bg.get('S'))} |")
    L += ["", "Univariate ρ of each factor's slide-mean score (all 23, by |ρ|): " +
          ", ".join(f"{a} {b:+.2f}" for a, b in r["univariate_spearman_mean_scores"]), ""]
    if r["coef_stability_A_concept_mean"]:
        L += ["## Coefficient stability, A|concept|mean (25 outer fits, standardised)", "",
              "Factors are correlated (matrix in results.json); individual coefficients are not "
              "unique attributions.", "", "| factor | median | IQR | sign agreement |", "|---|---|---|---|"]
        for k, v in sorted(r["coef_stability_A_concept_mean"].items(), key=lambda x: -abs(x[1]["median"])):
            L.append(f"| {k} | {v['median']:+.2f} | [{v['iqr'][0]:+.2f}, {v['iqr'][1]:+.2f}] | "
                     f"{v['sign_agreement']:.2f} |")
    Path(path).write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
