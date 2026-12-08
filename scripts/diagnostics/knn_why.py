"""Why does kNN work on scale-collapsed embeddings? Usage: python knn_why.py <embeddings_root>"""
import sys
from pathlib import Path
import numpy as np
from sklearn.neighbors import KNeighborsRegressor

root = Path(sys.argv[1])
runs = {"vicreg": "Baselines/vicreg_baseline/vicreg", "sigreg": "Baselines/sigreg_baseline/sigreg",
        "no-anticollapse": "Baselines/NAC_baseline/no-anticollapse",
        "vicreg-corr": "Trial 2 - VICReg correlation/vicreg-corr"}

def knn(xtr, ytr, xva, yva):
    pred = KNeighborsRegressor(n_neighbors=5).fit(xtr, ytr).predict(xva)
    return ((pred - yva) ** 2).mean()

for name, stem in runs.items():
    tr, va = (np.load(root / f"{stem}_{s}.npz", allow_pickle=False) for s in ("train", "val"))
    xtr, ytr, xva, yva = (a.astype(np.float64) for a in (tr["embeddings"], tr["labels"], va["embeddings"], va["labels"]))
    ym, ys = ytr.mean(0), ytr.std(0)
    ytr, yva = (ytr - ym) / ys, (yva - ym) / ys
    mean, std = xtr.mean(0), xtr.std(0)
    z_tr, z_va = (xtr - mean) / std, (xva - mean) / std
    # share of each feature's variance explained by which (alpha, zeta) simulation setting a clip came from
    _, group = np.unique(tr["labels"], axis=0, return_inverse=True)
    group = group.ravel()
    between = np.zeros(z_tr.shape[1])
    for g in np.unique(group):
        rows = z_tr[group == g]
        between += len(rows) * rows.mean(0) ** 2
    share = between / len(z_tr)
    print(f"{name:<16} |mean|/std median {np.median(np.abs(mean) / std):8.1f}  std min/median/max {std.min():.2e}/{np.median(std):.2e}/{std.max():.2e}  "
          f"float32 steps per std {np.median(std / (np.abs(mean) * 2**-24)):8.0f}  "
          f"kNN z-scored {knn(z_tr, ytr, z_va, yva):.3f}  kNN raw {knn(xtr, ytr, xva, yva):.3f}  "
          f"kNN raw x1e4 {knn(xtr * 1e4, ytr, xva * 1e4, yva):.3f}  "
          f"variance explained by parameter setting: median {np.median(share):.2f}, max {share.max():.2f}, features >0.5: {(share > 0.5).sum()}/{len(share)}")
