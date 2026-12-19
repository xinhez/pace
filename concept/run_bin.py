from pathlib import Path
"""ABMIL and PCBM for binary COAD endpoints, one (endpoint, encoder, repeat) unit.

    python run_bin.py --method abmil --endpoint li --encoder uni_v2 --repeat 0 --device cuda
    python run_bin.py --method pcbm  --endpoint li --encoder uni_v2 --repeat 0 --threads 1

Architectures are TIGER's (cross_validate.att_model; concept_attention.model_cp); only the head/loss changes:
one logit, BCEWithLogitsLoss. PCBM runs P|concept, P|shuffled1-5, P|random1-5 with lambda by
inner 3-fold log-loss. Per (cond, r, f) writes output/<ep>/cv/<enc>/<cond>/r<r>f<f>.npz
(test_idx, patient ids, logit, prob; PCBM also contributions) and .pt (state, preprocessing,
config). Resumable: existing task files are skipped.
"""
import argparse
import importlib
import sys
import time

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crc_data as C  # noqa: E402

cv = importlib.import_module("cross_validate")
cp = importlib.import_module("concept_attention")
PROBES = C.A / "work/cbm/TIGER/output/probes"
ABMIL = dict(h=128, a=64, lr=2e-4, epochs=30)
PCBM = dict(a=16, lr=1e-3, epochs=40)
LAMBDAS = [0.0, 0.01, 0.1]
MAXP, WD = 4096, 1e-4
BCE = torch.nn.BCEWithLogitsLoss()


def stats(bags, tr, rng, sub):
    """Patch mean/sd over a sample of <=sub patches from each training bag.

    Streamed, not concatenated. The previous version built one float32 array of
    (n_train x sub x dim) only to take mean/std of it -- 4 GB on COAD (345 training
    patients) but 34 GB on VisioMel (1,392 training slides at 3,072-d), which is what
    forced the worker pool down and nearly OOM-killed another user's job.

    The RNG is drawn in exactly the same order over exactly the same bags, so the SAMPLE
    is identical; only the reduction changes. Accumulation is in float64, so the result is
    if anything more accurate than the float32 concatenated reduction it replaces.
    """
    n = 0
    tot = sq = None
    for i in tr:
        idx = rng.choice(len(bags[i]), min(len(bags[i]), sub), replace=False)
        x = np.asarray(bags[i][idx], np.float64)
        if tot is None:
            tot = x.sum(0); sq = np.einsum("ij,ij->j", x, x)
        else:
            tot += x.sum(0); sq += np.einsum("ij,ij->j", x, x)
        n += len(x)
    mu = tot / n
    var = np.maximum(sq / n - mu * mu, 0.0)          # clamp fp noise at zero variance
    return mu.astype(np.float32), (np.sqrt(var).astype(np.float32) + 1e-6)


def train(make_model, bags, y, tr, mu, sd, lr, epochs, seed, dev, lam=0.0, att_only_wd=False):
    """Seeds torch and numpy, THEN builds the model, so initialisation is reproducible and
    identical across regularisation settings, inner folds and controls of the same (r, f)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model().to(dev)
    if att_only_wd:
        att = [p for n, p in model.named_parameters() if not n.startswith("head")]
        opt = torch.optim.AdamW([{"params": att, "weight_decay": WD},
                                 {"params": model.head.parameters(), "weight_decay": 0.0}], lr=lr)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
    mu_t, sd_t = torch.from_numpy(mu).to(dev), torch.from_numpy(sd).to(dev)
    for _ in range(epochs):
        model.train()
        for i in rng.permutation(tr):
            x = bags[i]
            if len(x) > MAXP:
                x = x[np.sort(rng.choice(len(x), MAXP, replace=False))]
            z = (torch.from_numpy(np.asarray(x, np.float32)).to(dev) - mu_t) / sd_t
            loss = BCE(model(z).reshape(1), torch.tensor([float(y[i])], device=dev))
            if lam:
                loss = loss + lam * (model.head.weight ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model, mu_t, sd_t


def logits(model, bags, idx, mu_t, sd_t, dev):
    with torch.no_grad():
        return np.array([float(model((torch.from_numpy(np.asarray(bags[i], np.float32)).to(dev) - mu_t) / sd_t))
                         for i in idx])


def done(path):
    """A task counts as complete only when its .npz, .pt and .done marker all exist."""
    return path.exists() and path.with_suffix(".pt").exists() and path.with_suffix(".done").exists()


def save(path, ck, **arrays):
    """Write predictions and checkpoint through temporary files, rename both, then mark done."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tnpz = path.with_name(f"_tmp_{path.stem}.npz")      # leading _ keeps temps out of r*f* globs
    tpt = path.with_name(f"_tmp_{path.stem}.pt")
    np.savez(tnpz, **arrays)
    torch.save(ck, str(tpt))
    np.load(tnpz)                               # both readable before publishing
    torch.load(str(tpt), weights_only=False)
    tnpz.rename(path)
    tpt.rename(path.with_suffix(".pt"))
    path.with_suffix(".done").write_text("ok\n")


def run_abmil(bags, y, pats, r, f, tr, te, odir, dev):
    path = odir / "B|raw|att" / f"r{r}f{f}.npz"
    if done(path):
        return
    mu, sd = stats(bags, tr, np.random.default_rng(1000 + r), 2000)
    m, mu_t, sd_t = train(lambda: cv.att_model(bags[0].shape[1], ABMIL["h"], ABMIL["a"]), bags, y, tr, mu, sd,
                          ABMIL["lr"], ABMIL["epochs"], 1000 + r, dev)
    lg = logits(m, bags, te, mu_t, sd_t, dev)
    save(path, {"state": {k: v.cpu() for k, v in m.state_dict().items()}, "mu": mu, "sd": sd,
                "cfg": ABMIL, "train_idx": tr, "test_idx": te},
         test_idx=te, patients=np.array(pats)[te], logit=lg, prob=1 / (1 + np.exp(-lg)))


def pcbm_fit(Z, y, tr, lam, seed):
    mu = np.concatenate([Z[i] for i in tr]).mean(0)
    sd = np.concatenate([Z[i] for i in tr]).std(0) + 1e-6
    return train(lambda: cp.model_cp(Z[0].shape[1], PCBM["a"]), Z, y, tr, mu.astype(np.float32),
                 sd.astype(np.float32), PCBM["lr"], PCBM["epochs"], seed, "cpu", lam=lam,
                 att_only_wd=True) + (mu, sd)


def pcbm_scores(bags, P, reps):
    """23-d patch scores per probe set, computed once so the raw bags can be freed."""
    allp = {"concept": (P["W_concept"], P["b_concept"])}
    for k in range(5):
        allp[f"shuffled{k+1}"] = (P["W_shuffled"][k], P["b_shuffled"][k])
        allp[f"random{k+1}"] = (P["W_random"][k], P["b_random"][k])
    return {rep: [(np.asarray(x, np.float32) @ allp[rep][0] + allp[rep][1]).astype(np.float32) for x in bags]
            for rep in reps}


def run_pcbm(Zs, y, pats, r, f, tr, te, odir):
    for rep, Z in Zs.items():
        path = odir / f"P|{rep}" / f"r{r}f{f}.npz"
        if done(path):
            continue
        inner = StratifiedKFold(3, shuffle=True, random_state=r)
        errs = []
        for lam in LAMBDAS:
            e = []
            for itr, iva in inner.split(tr, y[tr]):
                m, mu_t, sd_t, _, _ = pcbm_fit(Z, y, tr[itr], lam, 1000 + r)
                p = 1 / (1 + np.exp(-logits(m, Z, tr[iva], mu_t, sd_t, "cpu")))
                p = np.clip(p, 1e-6, 1 - 1e-6)
                e.append(-np.mean(y[tr[iva]] * np.log(p) + (1 - y[tr[iva]]) * np.log(1 - p)))
            errs.append(np.mean(e))
        lam = LAMBDAS[int(np.argmin(errs))]
        m, mu_t, sd_t, mu, sd = pcbm_fit(Z, y, tr, lam, 1000 + r)
        beta = m.head.weight.detach().numpy()[0]
        b0 = float(m.head.bias.detach())
        lg, contrib = [], []
        with torch.no_grad():
            for i in te:
                cbar = m.pooled((torch.from_numpy(Z[i]) - mu_t) / sd_t).numpy()
                contrib.append(beta * cbar)
                lg.append(b0 + float((beta * cbar).sum()))
        lg = np.array(lg)
        assert np.allclose(lg, logits(m, Z, te, mu_t, sd_t, "cpu"), atol=1e-4)
        save(path, {"state": {k: v for k, v in m.state_dict().items()}, "mu": mu, "sd": sd,
                    "cfg": PCBM, "lambda": lam, "probe": rep, "train_idx": tr, "test_idx": te},
             test_idx=te, patients=np.array(pats)[te], logit=lg, prob=1 / (1 + np.exp(-lg)),
             contrib=np.stack(contrib), intercept=np.full(len(te), b0), beta=beta, lam=lam,
             inner_logloss=np.array(errs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["abmil", "pcbm"], required=True)
    ap.add_argument("--endpoint", choices=["li", "n"], required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--probes", default="probes", choices=["probes", "probes8"],
                    help="probes = the 23 one-vs-rest axes (silence negatives); probes8 = "
                         "the 8 polarity axes (explicit-absent negatives), matching the "
                         "factor set the LEACE arm erases")
    ap.add_argument("--cohort", default="coad", choices=["coad", "read", "joint"],
                    help="coad/read = that cohort's own cross-validation; "
                         "joint = pooled COAD+READ")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--glass", default="out", choices=["out", "in"],
                    help="out = the glass-removed rerun (tissue mask of 2026-11-11); "
                         "in = the frozen glass-in bags and the frozen output paths")
    ap.add_argument("--reps", default="concept," + ",".join([f"shuffled{k}" for k in range(1, 6)] + [f"random{k}" for k in range(1, 6)]))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    pats, y = C.matched(a.cohort, a.endpoint)
    tissue = a.glass == "out"
    bags, _, _ = C.load_bags(a.cohort, a.encoder, pats, tissue=tissue)
    if a.method == "pcbm":
        Zs = pcbm_scores(bags, np.load(C.A / f"work/cbm/TIGER/output/{a.probes}" /
                               a.encoder / "probes.npz"), a.reps.split(","))
        bags = None
    # glass-removed results get their own tagged tree; the frozen results are never touched
    ep_dir = f"{a.endpoint}_{C.RUN}" if tissue else a.endpoint
    # READ-trained CV must NOT land in output/<ep>/read/, which holds the COAD-trained
    # transfer checkpoints (r0fread.pt). crc_leace globs r0f*.pt and would pick up both.
    sub = {"coad": "cv", "read": "readcv"}.get(a.cohort, a.cohort)
    odir = C.OUT / ep_dir / sub / a.encoder
    if a.probes == "probes8":
        odir = odir.with_name(a.encoder + "__p8")   # never overwrite the 23-axis fits
    t0 = time.time()
    wanted = {int(x) for x in a.folds.split(",")}
    for r, f, tr, te in C.folds(y):
        if r != a.repeat or f not in wanted:
            continue
        if a.method == "abmil":
            run_abmil(bags, y, pats, r, f, tr, te, odir, a.device)
        else:
            run_pcbm(Zs, y, pats, r, f, tr, te, odir)
        print(f"[{a.method} {a.endpoint} {a.encoder}] r{r}f{f} {time.time()-t0:.0f}s", flush=True)
    print("complete", flush=True)


if __name__ == "__main__":
    main()
