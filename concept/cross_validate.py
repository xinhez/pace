"""Nested cross-validation for every condition in the protocol.

    python cross_validate.py --family ridge                                  # A/B/C ridge + null, all reps
    python cross_validate.py --family att23  --worker 0 --nworkers 4         # A attention, 23-d inputs
    python cross_validate.py --family attraw --worker 0 --nworkers 6         # B and C attention, raw inputs

Each (condition, repeat, fold) is one task, written atomically to
<out>/cv/<encoder>/tasks/<condition>/r<r>f<f>.npz; an existing task file is skipped, so
any worker can be killed and restarted. Workers split tasks round-robin.

Conditions are named family|representation|aggregation:
  A|<rep>|{mean,meantail,att}   rep in concept, shuffled1-5, random1-5 (23-d only)
  B|raw|{mean,meantail,att}     raw embeddings, same heads
  C|<rep>|{mean,meantail,att}   A frozen, plus a B-architecture residual on raw embeddings
  null                          training-fold mean
"""
import argparse
import os
import sys
import time

import h5py
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from common import DATASETS, N_DRAWS, TAIL_Q, save_npz

REPEATS, FOLDS = 5, 5
ALPHA_LOW = [0.1, 1, 10, 100, 1000]           # 23 / 46-d summaries
ALPHA_RAW = [1e1, 1e2, 1e3, 1e4, 1e5]         # 3072 / 6144-d summaries and residuals
REPS = ["concept"] + [f"shuffled{k}" for k in range(1, N_DRAWS + 1)] + \
       [f"random{k}" for k in range(1, N_DRAWS + 1)]
AGGS = ["mean", "meantail"]
ATT = {"low": dict(h=32, a=16, lr=1e-3, epochs=40),
       "raw": dict(h=128, a=64, lr=2e-4, epochs=30)}
MAXP, WD, DROP = 4096, 1e-4, 0.25


def clip(p):
    return np.clip(p, 0, 100)


# ------------------------------------------------------------------ data
class Data:
    def __init__(self, dataset, encoder, need_patches=(), need_raw_patches=False, raw_only=False):
        D = DATASETS[dataset]
        rows = D["rows"]()
        self.ids = [r[0] for r in rows]
        self.y = np.array([r[1] for r in rows])
        self.group = np.array([r[2] for r in rows])
        sdir = D["out"] / "scores" / encoder
        self.sdir, self.fdir = sdir, D["features"](encoder)
        if raw_only:            # ABMIL needs only raw patches: no probe scores required
            self.rawp = []
            for sid in self.ids:
                with h5py.File(self.fdir / f"{sid}.h5", "r") as h:
                    self.rawp.append(h["features"][:])
            return
        rs = np.load(sdir / "raw_summaries.npz")
        assert list(rs["ids"]) == self.ids
        self.raw = {"mean": rs["mean"], "meantail": np.hstack([rs["mean"], rs["tail"]])}
        self.low, self.patches = {}, {}
        for sid_i, sid in enumerate(self.ids):
            with h5py.File(sdir / f"{sid}.h5", "r") as h:
                arrs = {"concept": h["concept"][:]}
                sh, ra = h["shuffled"][:], h["random"][:]
                for k in range(N_DRAWS):
                    arrs[f"shuffled{k+1}"] = sh[k]
                    arrs[f"random{k+1}"] = ra[k]
            for rep, x in arrs.items():
                k = max(1, int(np.ceil((1 - TAIL_Q) * len(x))))
                self.low.setdefault(rep, {"mean": [], "tail": []})
                self.low[rep]["mean"].append(x.mean(0))
                self.low[rep]["tail"].append(np.sort(x, 0)[-k:].mean(0))
                if rep in need_patches:
                    self.patches.setdefault(rep, []).append(x)
        for rep in self.low:
            m, t = np.stack(self.low[rep]["mean"]), np.stack(self.low[rep]["tail"])
            self.low[rep] = {"mean": m, "meantail": np.hstack([m, t])}
        self.rawp = None
        if need_raw_patches:
            self.rawp = []
            for sid in self.ids:
                with h5py.File(self.fdir / f"{sid}.h5", "r") as h:
                    self.rawp.append(h["features"][:])          # fp16 in RAM

    def folds(self):
        ter = np.digitize(rankdata(self.y) / len(self.y), [1 / 3, 2 / 3])
        strata = np.array([f"{g}{t}" for g, t in zip(self.group, ter)])
        out = []
        for r in range(REPEATS):
            skf = StratifiedKFold(FOLDS, shuffle=True, random_state=r)
            for f, (tr, te) in enumerate(skf.split(np.zeros(len(self.y)), strata)):
                out.append((r, f, tr, te))
        return out


# ------------------------------------------------------------------ ridge
def fit_ridge(X, y, alpha):
    sc = StandardScaler().fit(X)
    return sc, Ridge(alpha=alpha).fit(sc.transform(X), y)


def pred_ridge(m, X):
    return m[1].predict(m[0].transform(X))


def select_alpha(X, y, grid, r, base=None, ytrue=None):
    """Inner 5-fold CV on training MAE. With `base`, fits X->y as an additive residual on
    top of the frozen base prediction and scores clip(base + residual) against ytrue."""
    kf = KFold(5, shuffle=True, random_state=r)
    best = None
    for a in grid:
        err = []
        for itr, iva in kf.split(X):
            m = fit_ridge(X[itr], y[itr], a)
            p = pred_ridge(m, X[iva])
            err.append(np.abs(clip(p if base is None else base[iva] + p)
                              - (y[iva] if ytrue is None else ytrue[iva])).mean())
        if best is None or np.mean(err) < best[1]:
            best = (a, np.mean(err))
    return best[0]


def ridge_tasks(d, r, f, tr, te):
    res = {"null": {"pred": np.full(len(te), d.y[tr].mean())}}
    for agg in AGGS:
        Xr = d.raw[agg]
        a = select_alpha(Xr[tr], d.y[tr], ALPHA_RAW, r)
        res[f"B|raw|{agg}"] = {"pred": clip(pred_ridge(fit_ridge(Xr[tr], d.y[tr], a), Xr[te])),
                               "alpha": a}
        for rep in REPS:
            Xc = d.low[rep][agg]
            ac = select_alpha(Xc[tr], d.y[tr], ALPHA_LOW, r)
            mc = fit_ridge(Xc[tr], d.y[tr], ac)
            pc_tr, pc_te = pred_ridge(mc, Xc[tr]), pred_ridge(mc, Xc[te])
            out = {"pred": clip(pc_te), "alpha": ac}
            if agg == "mean":
                out["coef_std"] = mc[1].coef_          # coefficients on standardised factors
            res[f"A|{rep}|{agg}"] = out
            e = d.y[tr] - pc_tr                         # A frozen; residual on raw features
            ar = select_alpha(Xr[tr], e, ALPHA_RAW, r, base=pc_tr, ytrue=d.y[tr])
            pr = pred_ridge(fit_ridge(Xr[tr], e, ar), Xr[te])
            res[f"C|{rep}|{agg}"] = {"pred": clip(pc_te + pr), "alpha_concept": ac,
                                     "alpha_residual": ar}
    return res


# ------------------------------------------------------------------ attention
def att_model(d_in, h, a):
    import torch.nn as nn

    class GatedAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Dropout(DROP))
            self.V = nn.Sequential(nn.Linear(h, a), nn.Tanh())
            self.U = nn.Sequential(nn.Linear(h, a), nn.Sigmoid())
            self.w = nn.Linear(a, 1)
            self.head = nn.Linear(h, 1)

        def forward(self, x):
            H = self.fc(x)
            A = self.w(self.V(H) * self.U(H)).softmax(0)
            return self.head((A * H).sum(0)).squeeze()
    return GatedAttention()


DEVICE = "cpu"


def train_att(bags, target, tr, cfg, seed, stats_sub=None):
    """Train on slides `tr` (indices into bags) toward `target` (raw units). Returns a
    predict(i) closure. Patch and target standardisation use training slides only."""
    import torch
    dev = torch.device(DEVICE)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sample = []
    for i in tr:
        x = bags[i]
        k = len(x) if stats_sub is None else min(len(x), stats_sub)
        sample.append(np.asarray(x[rng.choice(len(x), k, replace=False)], np.float32))
    sample = np.concatenate(sample)
    mu, sd = sample.mean(0), sample.std(0) + 1e-6
    tm, ts = target[tr].mean(), target[tr].std() + 1e-6
    model = att_model(sample.shape[1], cfg["h"], cfg["a"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=WD)
    mu_t, sd_t = torch.from_numpy(mu).to(dev), torch.from_numpy(sd).to(dev)
    for ep in range(cfg["epochs"]):
        model.train()
        for i in rng.permutation(tr):
            x = bags[i]
            if len(x) > MAXP:
                x = x[np.sort(rng.choice(len(x), MAXP, replace=False))]
            xt = (torch.from_numpy(np.asarray(x, np.float32)).to(dev) - mu_t) / sd_t
            loss = (model(xt) - float((target[i] - tm) / ts)) ** 2
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()

    def predict(i):
        with torch.no_grad():
            xt = (torch.from_numpy(np.asarray(bags[i], np.float32)).to(dev) - mu_t) / sd_t
            return float(model(xt)) * ts + tm
    predict.ckpt = {"state": {k: v.cpu() for k, v in model.state_dict().items()},
                    "mu": mu, "sd": sd, "tm": float(tm), "ts": float(ts), "cfg": dict(cfg)}
    return predict


def att23_task(d, rep, r, f, tr, te):
    p = train_att(d.patches[rep], d.y, tr, ATT["low"], 1000 + r)
    return {"pred": clip(np.array([p(i) for i in te]))}


def attraw_task(d, cond, r, f, tr, te):
    fam, rep, _ = cond.split("|")
    if fam == "B":
        p = train_att(d.rawp, d.y, tr, ATT["raw"], 1000 + r, stats_sub=2000)
        return {"pred": clip(np.array([p(i) for i in te]))}
    pa = train_att(d.patches[rep], d.y, tr, ATT["low"], 1000 + r)    # same seed as A|rep|att
    base_tr = np.zeros(len(d.y))
    base_tr[tr] = [pa(i) for i in tr]
    e = d.y - base_tr                                                  # only tr entries used
    pr = train_att(d.rawp, e, tr, ATT["raw"], 1000 + r, stats_sub=2000)
    base_te = np.array([pa(i) for i in te])
    return {"pred": clip(base_te + np.array([pr(i) for i in te])), "pred_concept_part": base_te}


# ------------------------------------------------------------------ driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tiger")
    ap.add_argument("--encoder", default="midnight12k")
    ap.add_argument("--family", choices=["ridge", "att23", "attraw", "abmil"], required=True,
                    help="abmil = B|raw|att only (attraw without the C hybrids)")
    ap.add_argument("--device", default="cpu", help="torch device for attention training")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--reverse", action="store_true",
                    help="take this worker's share from the END of the queue; a helper "
                         "started late meets the forward workers in the middle, and the "
                         "per-task skip means at most a task or two is computed twice")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    global DEVICE
    DEVICE = a.device
    tdir = DATASETS[a.dataset]["out"] / "cv" / a.encoder / "tasks"

    if a.family == "ridge":
        d = Data(a.dataset, a.encoder)
        jobs = [(None, *x) for x in d.folds()]
    elif a.family == "att23":
        d = Data(a.dataset, a.encoder, need_patches=REPS)
        jobs = [(f"A|{rep}|att", *x) for rep in REPS for x in d.folds()]
    elif a.family == "abmil":
        d = Data(a.dataset, a.encoder, raw_only=True)
        jobs = [("B|raw|att", *x) for x in d.folds()]
    else:
        d = Data(a.dataset, a.encoder, need_patches=REPS, need_raw_patches=True)
        conds = ["B|raw|att"] + [f"C|{rep}|att" for rep in REPS]
        jobs = [(c, *x) for c in conds for x in d.folds()]
    if a.reverse:
        jobs = jobs[::-1]
    jobs = jobs[a.worker::a.nworkers]
    t0 = time.time()
    for k, (cond, r, f, tr, te) in enumerate(jobs, 1):
        marker = tdir / ("_ridge" if cond is None else cond) / f"r{r}f{f}.npz"
        if marker.exists():
            continue
        if a.reverse:                       # claim, so two helpers never share a task
            claim = marker.with_suffix(".claim")
            claim.parent.mkdir(parents=True, exist_ok=True)
            try:
                fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
            except FileExistsError:
                continue
        if a.family == "ridge":
            for c, v in ridge_tasks(d, r, f, tr, te).items():
                save_npz(tdir / c / f"r{r}f{f}.npz", test_idx=te, **v)
            save_npz(marker, done=np.array(1))
        elif a.family == "att23":
            save_npz(marker, test_idx=te, **att23_task(d, cond.split("|")[1], r, f, tr, te))
        else:
            save_npz(marker, test_idx=te, **attraw_task(d, cond, r, f, tr, te))
        print(f"[{a.family} w{a.worker}] {k}/{len(jobs)} {cond or 'ridge'} r{r}f{f} "
              f"{time.time()-t0:.0f}s", flush=True)
    print(f"[{a.family} w{a.worker}] complete", flush=True)


if __name__ == "__main__":
    sys.exit(main())
