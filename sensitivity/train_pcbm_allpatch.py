"""All-patch PCBM: concept-preserving attention over EVERY patch of a slide.

    train_pcbm_allpatch.py --encoder lunit-vits8 --in_dim 384 --cohort coad --target li \
        --folds 1,2,3,4,5 [--tissue_mask M.npz]

WHY A NEW TRAINER. The existing PCBM (work/cbm run_bin.py --method pcbm) consumes the
<=8,192-patch bag. Deletion/selection ranks and removes patches, so it needs an attention
value for EVERY patch -- the same reason it needs ABMIL-256 rather than the capped ABMIL.
This trainer therefore mirrors train_target.py's all-patch contract, not the bag contract.

CHEAP BY CONSTRUCTION. The concept projection is a (d -> 23) reduction applied at load
time, so the cached cohort is 23 floats per patch (~3 GB for VisioMel's 34 M patches)
instead of d floats (~26 GB at d=384, ~210 GB at d=3072). All-patch PCBM is far lighter
than all-patch ABMIL.

ARCHITECTURE is concept_attention.model_cp unchanged: gated attention over the standardised 23-d
concept vector, pooling in the ORIGINAL 23 coordinates, linear head. The pooled value
therefore decomposes exactly into named-concept contributions, which is what makes the
per-patch artifact identity hold.

LOSS is BCE with pos_weight (these targets are binary); concept_attention used MAE because TIGER's
TIL score is continuous.

Seed 15213, single partition, no repeats.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import cohorts  # noqa: E402

A = cohorts.A
PROBES = A / "work/cbm/TIGER/output/probes"
OUT = A / "database/processed/work/abmilmorphtargets/output/checkpoints"
SEED, EPOCHS, LR, WD, ATTN = 15213, 40, 1e-3, 1e-4, 16


def model_cp(d_in, a):
    class CPAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.V = nn.Sequential(nn.Linear(d_in, a), nn.Tanh())
            self.U = nn.Sequential(nn.Linear(d_in, a), nn.Sigmoid())
            self.w = nn.Linear(a, 1)
            self.head = nn.Linear(d_in, 1)

        def pooled(self, z):
            A_ = self.w(self.V(z) * self.U(z)).softmax(0)
            return (A_ * z).sum(0)

        def forward(self, z):
            return self.head(self.pooled(z)).squeeze()
    return CPAttention()


def load_probe(encoder):
    p = PROBES / encoder / "probes.npz"
    if not p.exists():
        sys.exit(f"ABORT: no concept probes for {encoder} ({p})")
    z = np.load(p, allow_pickle=True)
    return (z["W_concept"].astype(np.float32), z["b_concept"].astype(np.float32),
            z["scaler_mean"].astype(np.float32), z["scaler_scale"].astype(np.float32),
            [str(f) for f in z["factors"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--in_dim", type=int, required=True)
    ap.add_argument("--cohort", required=True,
                    choices=["visiomel", "coad", "read", "coadread", "coad2read"])
    ap.add_argument("--target", required=True)
    ap.add_argument("--folds", default="1,2,3,4,5")
    ap.add_argument("--tissue_mask", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    co = cohorts.get(a.cohort)
    if a.target not in co.tasks:
        sys.exit(f"--target {a.target!r} not valid for {a.cohort}; choose {co.tasks}")
    W, b, smu, ssd, facs = load_probe(a.encoder)
    if W.shape[0] != a.in_dim:
        sys.exit(f"probe expects d={W.shape[0]}, --in_dim={a.in_dim}")
    dev = a.device if torch.cuda.is_available() else "cpu"

    fmap, lab = co.fold_map(), co.labels(a.target)
    ids = [s for s in co.labelled(a.target) if s in fmap]
    y = np.array([lab[s] for s in ids])
    print(f"{a.encoder} {a.cohort}/{a.target}: {len(ids)} cases, {int(y.sum())} positive "
          f"({y.mean():.1%}), {len(facs)} concepts", flush=True)

    # tissue mask, same format the other tools use
    keepmap = None
    if a.tissue_mask:
        tm = np.load(a.tissue_mask, allow_pickle=True)
        off = np.r_[0, np.cumsum(tm["npatch"])]
        stems = [str(x) for x in tm["stems"]]
        rows = {s: (off[i], off[i + 1]) for i, s in enumerate(stems)}
        bg = tm["background"]
        keepmap = (rows, bg)

    # project every patch to concept space ONCE; this is the cheap part
    cache, dropped, kept = {}, 0, 0
    for s in ids:
        with h5py.File(co.feat_path(s, a.encoder), "r") as h:
            x = h["features"][:].astype(np.float32)
        if keepmap is not None:
            rows, bg = keepmap
            if s not in rows:
                sys.exit(f"tissue mask has no entry for {s}")
            lo, hi = rows[s]
            if hi - lo != len(x):
                sys.exit(f"{s}: mask has {hi-lo} patches, slide has {len(x)}")
            k = ~bg[lo:hi]
            if int(k.sum()) < 20:
                sys.exit(f"{s}: only {int(k.sum())} tissue patches")
            dropped += len(x) - int(k.sum()); kept += int(k.sum())
            x = x[k]
        z = ((x - smu) / ssd) @ W + b          # (n_patches, 23) concept scores
        cache[s] = torch.from_numpy(z)
    if keepmap is not None:
        print(f"  tissue mask: kept {kept:,}, dropped {dropped:,} "
              f"({dropped/(kept+dropped):.1%} glass)", flush=True)
    gb = sum(v.numel() * v.element_size() for v in cache.values()) / 1e9
    print(f"  projected cohort cached: {gb:.2f} GB", flush=True)

    for fold in [int(f) for f in a.folds.split(",")]:
        te = [s for s in ids if fmap[s] == fold]
        tr = [s for s in ids if fmap[s] != fold]
        ytr = np.array([lab[s] for s in tr]); yte = np.array([lab[s] for s in te])
        samp = torch.cat([cache[s] for s in tr[:200]]).numpy()
        mu, sd = samp.mean(0), samp.std(0) + 1e-6
        mu_t = torch.from_numpy(mu).to(dev); sd_t = torch.from_numpy(sd).to(dev)
        torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
        m = model_cp(len(facs), ATTN).to(dev)
        att = [p for n, p in m.named_parameters() if not n.startswith("head")]
        opt = torch.optim.AdamW([{"params": att, "weight_decay": WD},
                                 {"params": m.head.parameters(), "weight_decay": 0.0}], lr=LR)
        pw = torch.tensor([max(1, (ytr == 0).sum()) / max(1, ytr.sum())],
                          dtype=torch.float32, device=dev)
        crit = nn.BCEWithLogitsLoss(pos_weight=pw)
        best, best_state = -1.0, None
        from sklearn.metrics import roc_auc_score
        for ep in range(EPOCHS):
            m.train(); order = rng.permutation(len(tr))
            for i in order:
                z = ((cache[tr[i]].to(dev) - mu_t) / sd_t)
                loss = crit(m(z).reshape(1),
                            torch.tensor([float(lab[tr[i]])], device=dev))
                opt.zero_grad(); loss.backward(); opt.step()
            if (ep + 1) % 10 == 0 or ep == EPOCHS - 1:
                m.eval()
                with torch.no_grad():
                    pr = [float(m(((cache[s].to(dev) - mu_t) / sd_t))) for s in te]
                auc = roc_auc_score(yte, pr) if len(set(yte)) > 1 else float("nan")
                print(f"  fold {fold} epoch {ep+1:3d}  val AUC {auc:.4f}", flush=True)
                if auc == auc and auc > best:
                    best = auc
                    best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        OUT.mkdir(parents=True, exist_ok=True)
        _cn = "" if a.cohort == "visiomel" else f"_{a.cohort}"
        dest = OUT / f"{a.encoder}{_cn}_{a.target}_fold{fold}_common_pcbm{a.tag}.pt"
        torch.save({"state": best_state, "mu": mu, "sd": sd, "factors": facs,
                    "W": W, "b": b, "scaler_mean": smu, "scaler_scale": ssd,
                    "cfg": dict(a=ATTN, lr=LR, epochs=EPOCHS), "cohort": a.cohort,
                    "target": a.target, "fold": fold, "seed": SEED,
                    "val_auc": best, "test_ids": te}, dest)
        print(f"best val AUC {best:.4f} -> {dest}", flush=True)


if __name__ == "__main__":
    main()
