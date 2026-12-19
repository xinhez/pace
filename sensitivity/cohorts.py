"""One cohort interface for every  tool.

train_target.py, patch_artifacts.py and leace_intervene.py each hard-wire VisioMel: they
import /VisioMel, read its clinical CSV for labels, and call train_target.common_fold_map().
This module is the single place that knowledge lives, so the three tools can serve COAD,
READ and the COAD->READ transfer without each growing its own copy.

A cohort answers four questions:
    slides()        ordered ids (VisioMel slide stems; TCGA patient barcodes)
    labels(task)    id -> 0/1, or absent where the task is not recorded
    fold_map()      id -> fold 1..5, ONE partition shared by every task of that cohort
    feat_dir(enc)   where that encoder's per-slide features live

VisioMel DELEGATES to train_target so its behaviour cannot drift from the published
 results -- verified by test_cohorts.py, which requires an exact match on both
the fold map and every task's labels.

SEED is 15213 everywhere, single partition, no repeats (user instruction 2026-11-12).
"""
import os
from pathlib import Path


def _dir(var):
    v = os.environ.get(var)
    if v is None:
        raise SystemExit(f"set ${var}")
    return Path(v)
from paths import PACE_CODE
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

R = _dir("PACE_WORK")
A = _dir("PACE_WORK")
EMB = _dir("PACE_EMBEDDINGS")  # VisioMel/, COAD/, READ/ (the package layout)
SEED = 15213
FOLDS = 5


class Cohort:
    name: str
    tasks: list

    def slides(self): raise NotImplementedError
    def labels(self, task): raise NotImplementedError
    def fold_map(self): raise NotImplementedError
    def feat_dir(self, encoder): raise NotImplementedError

    def feat_path(self, slide, encoder):
        """Feature file for one slide. Cohorts whose slides come from a single directory
        inherit this; a pooled cohort overrides it because its slides live under the
        project they came from."""
        return self.feat_dir(encoder) / f"{slide}.h5"

    def labelled(self, task):
        """Ids with a recorded label for this task, in slides() order."""
        lab = self.labels(task)
        return [s for s in self.slides() if s in lab and lab[s] is not None]


class VisioMel(Cohort):
    """Delegates to train_target so 's published behaviour is reproduced exactly."""
    name = "visiomel"
    tasks = ["relapse", "ulceration", "breslow2"]

    def __init__(self):
        sys.path.insert(0, str((PACE_CODE / "probes/sensitivity/abmil_training")))
        import train_target as tt
        self._tt = tt

    def slides(self):
        return sorted(self.fold_map())

    def labels(self, task):
        return {k: v for k, v in self._tt.labels_for(task).items() if v is not None}

    def fold_map(self):
        return self._tt.common_fold_map()

    def feat_dir(self, encoder):
        return EMB / f"VisioMel/{encoder}"


class TCGA(Cohort):
    """COAD or READ.

    THE CASE IS A SLIDE (user decision 2026-11-12). TCGA labels are recorded per PATIENT
    and features per SLIDE, and 6 of 431 COAD patients have more than one slide. Each
    slide is therefore its own training case, carrying its patient's label.

    Folds are assigned per PATIENT and then expanded to that patient's slides, so a
    patient never straddles a fold boundary -- slide-level cases must not leak a patient
    between train and test.

    Only slides with features for EVERY encoder are included, matching the study
    manifest's feature_coverage filter, so the cohort does not change with the encoder.
    """
    tasks = ["li", "n"]
    KEY = {"li": "lymphatic_invasion", "n": "nodal_positive"}

    def __init__(self, which, require_coverage=True):
        assert which in ("coad", "read")
        self.name = which
        self._man = json.load(open(A / f"work/cbm/COAD_READ/manifest/{which}_manifest.json"))
        self._cov = require_coverage

    def _ok_patient(self, v):
        if not v.get("slides_with_coords"):
            return False
        if self._cov and "feature_coverage" in v:
            if not all(v["feature_coverage"].values()):
                return False
        return True

    def _slide_to_patient(self):
        out = {}
        for p, v in self._man.items():
            if not self._ok_patient(v):
                continue
            for sl in v["slides_with_coords"]:
                out[sl] = p
        return out

    def slides(self):
        return sorted(self._slide_to_patient())

    def labels(self, task):
        k = self.KEY[task]
        s2p = self._slide_to_patient()
        out = {}
        for sl, p in s2p.items():
            v = self._man[p].get(k)
            if v is None or str(v) in ("", "nan"):
                continue
            out[sl] = int(v)
        return out

    def fold_map(self):
        """Stratify PATIENTS on the joint (li, nodal) cell, then expand to their slides."""
        s2p = self._slide_to_patient()
        li, n = self.KEY["li"], self.KEY["n"]
        pats, strat = [], []
        for p in sorted({v for v in s2p.values()}):
            a_, b_ = self._man[p].get(li), self._man[p].get(n)
            if a_ is None or b_ is None:
                continue
            pats.append(p); strat.append(int(a_) * 2 + int(b_))
        skf = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
        pf = {}
        for f, (_, te) in enumerate(skf.split(np.zeros(len(pats)), strat), start=1):
            for i in te:
                pf[pats[i]] = f
        return {sl: pf[p] for sl, p in s2p.items() if p in pf}

    def feat_dir(self, encoder):
        return EMB / f"{self.name.upper()}/{encoder}"


class COADREAD(TCGA):
    """COAD and READ pooled into one colorectal cohort.

    TCGA ships colon and rectal adenocarcinoma as two projects, but they are one disease
    for these endpoints and the marker study found them largely indistinguishable, so the
    split costs statistical power without buying a distinction: READ alone has 152 slides.
    Pooling gives 557.

    Everything else follows TCGA unchanged -- the case is a slide, folds are assigned per
    patient and expanded to slides, and only slides with features for every encoder are
    included. The fold map is refitted over the union, so a COAD patient and a READ patient
    can share a fold; it is NOT the two per-cohort maps concatenated, which would stratify
    each cohort separately and leave the pooled folds unbalanced.

    Patient barcodes are unique across the two projects, so the union needs no renaming;
    this is asserted at construction.
    """
    name = "coadread"

    def __init__(self, require_coverage=True):
        self._cov = require_coverage
        a = json.load(open(_dir("PACE_COHORTS") / "coad_manifest.json"))
        b = json.load(open(_dir("PACE_COHORTS") / "read_manifest.json"))
        assert not (set(a) & set(b)), "a patient barcode appears in both projects"
        self._man = {**a, **b}
        self._src = {p: "coad" for p in a}
        self._src.update({p: "read" for p in b})

    def feat_dir(self, encoder):
        raise NotImplementedError(
            "features live under the source project; use feat_dir_for(slide, encoder)")

    def feat_path(self, slide, encoder):
        s2p = self._slide_to_patient()
        proj = self._src[s2p[slide]].upper()
        return EMB / f"{proj}/{encoder}/{slide}.h5"


class Transfer(Cohort):
    """Train on one TCGA project, evaluate on the other: COAD -> READ.

    slides()/labels()/fold_map() describe the EVALUATION cohort, so every tool that reads
    a cohort sees READ. The training side is exposed separately through train_cohort(), and
    fold_map() puts every evaluation slide in fold 1 because there is nothing to hold out:
    the model never saw READ at all. Anything fitted on training data -- the LEACE eraser,
    a concept standardiser -- is fitted on COAD and applied unchanged to READ.
    """
    tasks = ["li", "n"]
    KEY = TCGA.KEY
    name = "coad2read"

    def __init__(self, require_coverage=True):
        self._tr = TCGA("coad", require_coverage)
        self._te = TCGA("read", require_coverage)

    def train_cohort(self):
        return self._tr

    def slides(self):
        return self._te.slides()

    def labels(self, task):
        return self._te.labels(task)

    def fold_map(self):
        return {s: 1 for s in self._te.slides()}

    def feat_dir(self, encoder):
        return self._te.feat_dir(encoder)


def get(name):
    if name == "visiomel": return VisioMel()
    if name in ("coad", "read"): return TCGA(name)
    if name == "coadread": return COADREAD()
    if name == "coad2read": return Transfer()
    raise ValueError(f"unknown cohort {name!r}")
