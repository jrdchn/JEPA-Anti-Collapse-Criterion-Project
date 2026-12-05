"""Converged reference for the team's linear probe (evaluate.py), plus a k sweep for kNN.

Same preprocessing as evaluate.py: features standardised with train mean/std (std floor 1e-8),
alpha/zeta z-scored with train mean/std. Then:
  - OLS:   exact least-squares solution of the same single linear layer + MSE objective that
           evaluate.py optimises with 1000 SGD steps (i.e. what SGD converges to).
  - Ridge: same, with an L2 penalty chosen on validation (validation is for tuning per the brief).
  - kNN:   validation MSE for several k (evaluate.py uses k=5).
Usage: python closed_form_probe.py NAME TRAIN.npz VAL.npz [NAME TRAIN.npz VAL.npz ...] --out results.json
"""
import argparse
import json

import numpy as np
from sklearn.neighbors import KNeighborsRegressor


def load(path):
    with np.load(path, allow_pickle=False) as d:
        x, y = d["embeddings"].astype(np.float64), d["labels"].astype(np.float64)
    if x.ndim > 2:
        x = x.mean(axis=tuple(range(2, x.ndim)))  # pooled readout, as evaluate.py --features pooled
    return x, y


def prep(xtr, ytr, xva, yva):
    ym, ys = ytr.mean(0), ytr.std(0)
    xm, xs = xtr.mean(0), xtr.std(0)
    xs = np.where(xs > 1e-8, xs, 1.0)
    return (xtr - xm) / xs, (ytr - ym) / ys, (xva - xm) / xs, (yva - ym) / ys


def mse(pred, y):
    e = ((pred - y) ** 2).mean(0)
    return {"val_mse": float(e.mean()), "val_alpha_mse": float(e[0]), "val_zeta_mse": float(e[1])}


def ridge(xtr, ytr, lam):
    # bias unpenalised: features and targets are already centred on train, so bias = 0
    d = xtr.shape[1]
    w = np.linalg.solve(xtr.T @ xtr + lam * len(xtr) * np.eye(d), xtr.T @ ytr)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("triples", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    assert len(a.triples) % 3 == 0
    res = {}
    for name, tr, va in zip(*[iter(a.triples)] * 3):
        xtr, ytr, xva, yva = prep(*load(tr), *load(va))
        r = {}
        w, *_ = np.linalg.lstsq(xtr, ytr, rcond=None)
        r["ols"] = mse(xva @ w, yva) | {"train_mse": float(((xtr @ w - ytr) ** 2).mean())}
        sweep = {}
        for lam in [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
            sweep[lam] = mse(xva @ ridge(xtr, ytr, lam), yva)
        best = min(sweep, key=lambda k: sweep[k]["val_mse"])
        r["ridge_best"] = sweep[best] | {"lambda": best}
        r["ridge_sweep"] = {str(k): v["val_mse"] for k, v in sweep.items()}
        r["knn_sweep"] = {}
        for k in [1, 5, 10, 20, 50, 100]:
            p = KNeighborsRegressor(n_neighbors=k).fit(xtr, ytr).predict(xva)
            r["knn_sweep"][k] = mse(p, yva)
        res[name] = r
        ks = {k: round(v["val_mse"], 4) for k, v in r["knn_sweep"].items()}
        print(f"{name:16s} OLS {r['ols']['val_mse']:.4f} (a {r['ols']['val_alpha_mse']:.4f} z {r['ols']['val_zeta_mse']:.4f}, "
              f"train {r['ols']['train_mse']:.4f}) | ridge {r['ridge_best']['val_mse']:.4f} @ {best:g} | kNN by k {ks}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
