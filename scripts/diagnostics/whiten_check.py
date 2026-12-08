"""What would perfectly conditioned (whitened) clip features do to each probe? Diagnostic only.

Whitening is applied after the fact to the saved pooled embeddings (train statistics only). It is NOT
the official evaluation; it only predicts how a criterion that whitens clip features would be scored.
"""
import os
import json
from pathlib import Path

import numpy as np
from sklearn.neighbors import KNeighborsRegressor

RES = Path(os.environ.get("JEPA_WORK_DIR", "D:/jepa_local")) / "results"
RUNS = ["team-vicreg-corr_ep6", "vicreg-corr_raw-n1.0_seed43", "team-vicreg_ep6", "team-sigreg_ep6",
        "ema_raw-n1.0_seed42", "ema_raw-n1.0_seed43", "untrained_raw_seed42", "token-clip_raw-n1.0_seed42",
        "team-no-anticollapse_ep6", "coding-rate_raw-n1.0_seed42", "sigreg-fixed-bcs10_raw-n1.0_seed42",
        "cross-corr_raw-n1.0_seed42", "sigreg-tokens_raw-n1.0_seed42"]


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return f["embeddings"].astype(np.float64), f["labels"].astype(np.float64)


def knn(a, ya, b, yb):
    model = KNeighborsRegressor(n_neighbors=5, metric="euclidean", weights="uniform").fit(a, ya)
    return ((model.predict(b) - yb) ** 2).mean(0)


print(f"{'run':36s} {'official kNN a/z':>17s} {'mean':>6s} | {'whitened-all a/z':>17s} {'mean':>6s} | "
      f"{'whitened top-16':>17s} {'mean':>6s} | {'top-16 unwhitened':>17s} {'mean':>6s}")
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
    pt, pv = zt @ vec, zv @ vec
    live = lam > 1e-6
    wt, wv = pt[:, live] / np.sqrt(lam[live]), pv[:, live] / np.sqrt(lam[live])
    official = knn(zt, yt, zv, yv)
    white_all = knn(wt, yt, wv, yv)
    white_16 = knn(wt[:, :16], yt, wv[:, :16], yv)
    top_16 = knn(pt[:, :16], yt, pv[:, :16], yv)
    stored = json.loads((d / "metrics.json").read_text())["knn"]
    assert abs(stored["val_mse"] - official.mean()) < 2e-3, (stored["val_mse"], official.mean())
    print(f"{name[:36]:36s} {official[0]:8.3f}/{official[1]:<8.3f} {official.mean():6.3f} | "
          f"{white_all[0]:8.3f}/{white_all[1]:<8.3f} {white_all.mean():6.3f} | "
          f"{white_16[0]:8.3f}/{white_16[1]:<8.3f} {white_16.mean():6.3f} | "
          f"{top_16[0]:8.3f}/{top_16[1]:<8.3f} {top_16.mean():6.3f}")
