"""Amendment 01 §P: concept-preserving attention, on the pilot's outer folds.

    python concept_attention.py --worker 0 --nworkers 12 [--threads 4]

Attention may depend nonlinearly on the 23-d standardised concept vector, but the pooled
values are the original 23 coordinates and the head is linear, so the unclipped prediction
decomposes exactly into named-score contributions. lambda * ||beta||^2 is chosen from
{0, 0.01, 0.1} by inner 3-fold CV on training MAE. Tasks are written to
<out>/cv/<encoder>/tasks/P|<rep>/r<r>f<f>.npz, resumable like cross_validate.py.
"""
import argparse
import importlib
import time

import numpy as np
from sklearn.model_selection import KFold

from common import DATASETS, save_npz

cv = importlib.import_module("cross_validate")
LAMBDAS = [0.0, 0.01, 0.1]
CFG = dict(a=16, lr=1e-3, epochs=40)


def model_cp(d_in, a):
    import torch.nn as nn

    class CPAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.V = nn.Sequential(nn.Linear(d_in, a), nn.Tanh())
            self.U = nn.Sequential(nn.Linear(d_in, a), nn.Sigmoid())
            self.w = nn.Linear(a, 1)
            self.head = nn.Linear(d_in, 1)          # beta, b

        def pooled(self, z):
            A = self.w(self.V(z) * self.U(z)).softmax(0)
            return (A * z).sum(0)                   # c-bar, in the 23 original coordinates

        def forward(self, z):
            return self.head(self.pooled(z)).squeeze()
    return CPAttention()


def train_cp(bags, y, tr, lam, seed):
    """Returns (predict(i) -> (yhat_unclipped, contributions(23), intercept), beta)."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sample = np.concatenate([np.asarray(bags[i], np.float32) for i in tr])
    mu, sd = sample.mean(0), sample.std(0) + 1e-6
    tm, ts = y[tr].mean(), y[tr].std() + 1e-6
    m = model_cp(sample.shape[1], CFG["a"])
    att_params = [p for n, p in m.named_parameters() if not n.startswith("head")]
    opt = torch.optim.AdamW([{"params": att_params, "weight_decay": cv.WD},
                             {"params": m.head.parameters(), "weight_decay": 0.0}],
                            lr=CFG["lr"])
    mu_t, sd_t = torch.from_numpy(mu), torch.from_numpy(sd)
    for ep in range(CFG["epochs"]):
        m.train()
        for i in rng.permutation(tr):
            x = bags[i]
            if len(x) > cv.MAXP:
                x = x[np.sort(rng.choice(len(x), cv.MAXP, replace=False))]
            z = (torch.from_numpy(np.asarray(x, np.float32)) - mu_t) / sd_t
            loss = (m(z) - float((y[i] - tm) / ts)) ** 2 + lam * (m.head.weight ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    beta = m.head.weight.detach().numpy()[0].astype(np.float64)
    b = float(m.head.bias.detach())

    def predict(i):
        with torch.no_grad():
            z = (torch.from_numpy(np.asarray(bags[i], np.float32)) - mu_t) / sd_t
            cbar = m.pooled(z).numpy().astype(np.float64)
        contrib = ts * beta * cbar
        intercept = tm + ts * b
        return intercept + contrib.sum(), contrib, intercept
    return predict, beta


def select_lambda(bags, y, tr, r):
    kf = KFold(3, shuffle=True, random_state=r)
    errs = []
    for lam in LAMBDAS:
        e = []
        for itr, iva in kf.split(tr):
            p, _ = train_cp(bags, y, tr[itr], lam, 1000 + r)
            e.append(np.mean([abs(cv.clip(p(i)[0]) - y[i]) for i in tr[iva]]))
        errs.append(np.mean(e))
    return LAMBDAS[int(np.argmin(errs))], np.array(errs)


def task(d, rep, r, f, tr, te):
    bags = d.patches[rep]
    lam, errs = select_lambda(bags, d.y, tr, r)
    p, beta = train_cp(bags, d.y, tr, lam, 1000 + r)
    out = [p(i) for i in te]
    yhat = np.array([o[0] for o in out])
    contrib = np.stack([o[1] for o in out])
    assert np.allclose(yhat, np.array([o[2] for o in out]) + contrib.sum(1))
    return {"pred": cv.clip(yhat), "pred_unclipped": yhat, "contrib": contrib,
            "intercept": np.array([o[2] for o in out]), "beta_std": beta,
            "lambda": lam, "inner_mae": errs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tiger")
    ap.add_argument("--encoder", default="midnight12k")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: stop after n tasks")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    tdir = DATASETS[a.dataset]["out"] / "cv" / a.encoder / "tasks"
    d = cv.Data(a.dataset, a.encoder, need_patches=cv.REPS)
    jobs = [(rep, *x) for rep in cv.REPS for x in d.folds()][a.worker::a.nworkers]
    t0, n = time.time(), 0
    for k, (rep, r, f, tr, te) in enumerate(jobs, 1):
        path = tdir / f"P|{rep}" / f"r{r}f{f}.npz"
        if path.exists():
            continue
        save_npz(path, test_idx=te, **task(d, rep, r, f, tr, te))
        n += 1
        print(f"[P w{a.worker}] {k}/{len(jobs)} P|{rep} r{r}f{f} {time.time()-t0:.0f}s",
              flush=True)
        if a.limit and n >= a.limit:
            break
    print(f"[P w{a.worker}] complete", flush=True)


if __name__ == "__main__":
    main()
