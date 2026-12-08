"""If clip features were balanced over only their top-k directions, how would both probes score?

Post-hoc diagnostic on saved embeddings (train statistics only), not the official evaluation:
keep the top-k principal components of the z-scored features and rescale them to equal variance.
Then the 1000-step probe equals least squares on those k directions, and kNN uses them equally.
"""
import os
from pathlib import Path

import numpy as np
from sklearn.neighbors import KNeighborsRegressor

RES = Path(os.environ.get("JEPA_WORK_DIR", "D:/jepa_local")) / "results"
RUNS = ["team-vicreg-corr_ep6", "vicreg-corr_raw-n1.0_seed43", "team-vicreg_ep6", "team-sigreg_ep6",
        "ema_raw-n1.0_seed42", "ema_raw-n1.0_seed43", "untrained_raw_seed42", "token-clip_raw-n1.0_seed42",
        "coding-rate_raw-n1.0_seed42", "sigreg-fixed-bcs10_raw-n1.0_seed42", "cross-corr_raw-n1.0_seed42"]
KS = (4, 8, 12, 16, 24, 32, 64)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return f["embeddings"].astype(np.float64), f["labels"].astype(np.float64)


print(f"{'run':34s} " + " ".join(f"{'k=' + str(k):>17s}" for k in KS) + "   (linear / kNN / mean)")
for name in RUNS:
    d = RES / name
    if not (d / "emb_train.npz").exists():
        continue
    xt, yt = load(d / "emb_train.npz")
    xv, yv = load(d / "emb_val.npz")
    ym, ys = yt.mean(0), yt.std(0)
    yt, yv = (yt - ym) / ys, (yv - ym) / ys
    xm, xs = xt.mean(0), xt.std(0)
    xs = np.where(xs > 1e-8, xs, 1.0)
    zt, zv = (xt - xm) / xs, (xv - xm) / xs
    lam, vec = np.linalg.eigh(zt.T @ zt / len(zt))
    lam, vec = np.clip(lam[::-1], 1e-12, None), vec[:, ::-1]
    wt, wv = zt @ vec / np.sqrt(lam), zv @ vec / np.sqrt(lam)
    cells = []
    for k in KS:
        coef = wt[:, :k].T @ yt / len(wt)                # least squares on whitened directions
        linear = ((wv[:, :k] @ coef - yv) ** 2).mean()
        model = KNeighborsRegressor(n_neighbors=5, metric="euclidean", weights="uniform").fit(wt[:, :k], yt)
        knn = ((model.predict(wv[:, :k]) - yv) ** 2).mean()
        cells.append(f"{linear:.3f}/{knn:.3f}/{(linear + knn) / 2:.3f}")
    print(f"{name[:34]:34s} " + " ".join(f"{c:>17s}" for c in cells))
