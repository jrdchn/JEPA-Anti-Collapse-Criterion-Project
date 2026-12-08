"""Diagnostics on the saved pooled embeddings (read-only; CPU only).

For each run:
  official  : linear-probe (1000 GD steps) and kNN validation MSE from metrics.json
  ols       : closed-form least-squares probe on the same z-scored features (a converged linear probe)
  spectrum  : eigenvalues of the feature correlation matrix (what the GD probe can reach in 1000 steps)
  eta2      : share of feature variance explained by the (alpha, zeta) class of a clip
These are analysis tools only; reported results stay the official probe and kNN numbers.
"""
import os
import json
import sys
from pathlib import Path

import numpy as np

RES = Path(os.environ.get("JEPA_WORK_DIR", "D:/jepa_local")) / "results"
ORDER = [
    "team-vicreg-corr_ep6", "vicreg-corr_raw-n1.0_seed43", "team-vicreg_ep6", "team-sigreg_ep6",
    "sigreg-fixed-bcs1_raw-n1.0_seed42", "ema_raw-n1.0_seed42", "ema_raw-n1.0_seed42_convencoderema",
    "untrained_raw_seed42", "token-clip_raw-n1.0_seed42", "team-no-anticollapse_ep6",
    "vicreg-corr_std-n1.0_seed42", "vicreg-corr_std-n0.3_seed42", "coding-rate_raw-n1.0_seed42",
    "sigreg-fixed-bcs10_raw-n1.0_seed42", "cross-corr_raw-n1.0_seed42", "sigreg-tokens_raw-n1.0_seed42",
    "clip-only_raw-n1.0_seed42", "sigreg-fixed-bcs100_raw-n1.0_seed42",
]
ETA, STEPS = 0.01, 1000


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return f["embeddings"].astype(np.float64), f["labels"].astype(np.float64)


rows = []
for name in ORDER:
    d = RES / name
    if not (d / "emb_train.npz").exists():
        continue
    xt, yt = load(d / "emb_train.npz")
    xv, yv = load(d / "emb_val.npz")
    m = json.loads((d / "metrics.json").read_text())
    raw_labels = yt.copy()
    ym, ys = yt.mean(0), yt.std(0)
    yt, yv = (yt - ym) / ys, (yv - ym) / ys
    xm, xs = xt.mean(0), xt.std(0)
    xs = np.where(xs > 1e-8, xs, 1.0)
    zt, zv = (xt - xm) / xs, (xv - xm) / xs
    n, c = zt.shape

    # Correlation spectrum. The probe's loss Hessian is exactly this matrix, so after STEPS
    # gradient steps the share of the least-squares solution reached along eigen-direction i is
    # 1 - (1 - ETA * lam_i) ** STEPS.
    corr = zt.T @ zt / n
    lam, vec = np.linalg.eigh(corr)
    lam, vec = np.clip(lam[::-1], 0, None), vec[:, ::-1]
    p = lam / lam.sum()
    erank = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
    reached = 1 - (1 - ETA * lam) ** STEPS

    # Closed-form least squares (features are centred, labels are centred -> no bias needed).
    proj_t = zt @ vec                      # principal components, train
    proj_v = zv @ vec
    keep = lam > 1e-10
    coef = (proj_t[:, keep].T @ yt) / (n * lam[keep, None])   # LS weights in the eigenbasis
    ols_train = ((proj_t[:, keep] @ coef - yt) ** 2).mean(0)
    ols_val = ((proj_v[:, keep] @ coef - yv) ** 2).mean(0)
    # The same least-squares weights, but shrunk by how far GD gets in 1000 steps from zero.
    gd_val = ((proj_v[:, keep] @ (coef * reached[keep, None]) - yv) ** 2).mean(0)

    # Explained train variance per eigen-direction, and how much sits in slow directions.
    explained = (coef ** 2) * lam[keep, None]          # per direction, per target (sums to R^2)
    slow = lam[keep] < 0.1
    slow_share = explained[slow].sum(0) / explained.sum(0)

    # Best validation MSE over "keep only the top-k principal components" (k chosen per target).
    best_k = {}
    for j, target in enumerate(("alpha", "zeta")):
        best = (9.0, 0)
        for k in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128):
            kk = min(k, int(keep.sum()))
            err = ((proj_v[:, :kk] @ coef[:kk, j] - yv[:, j]) ** 2).mean()
            best = min(best, (float(err), kk))
        best_k[target] = best

    # Share of feature variance explained by the clip's (alpha, zeta) class.
    _, group = np.unique(raw_labels, axis=0, return_inverse=True)
    group = group.ravel()
    between = np.zeros(c)
    for g in np.unique(group):
        rows_g = zt[group == g]
        between += len(rows_g) * rows_g.mean(0) ** 2
    eta2 = between / n                     # per feature (total variance is 1 after z-scoring)
    # The same for the top principal components (variance-weighted share over all PCs).
    pc_between = np.zeros(c)
    for g in np.unique(group):
        rows_g = proj_t[group == g]
        pc_between += len(rows_g) * rows_g.mean(0) ** 2
    pc_eta2 = pc_between / n / np.maximum(lam, 1e-12)   # per PC
    var_weighted_eta2 = float((pc_between / n).sum() / lam.sum())

    lin, knn = m["linear_probe"][-1], m["knn"]
    rows.append({
        "name": name, "n_train": n, "n_val": len(zv), "classes": int(len(np.unique(group))),
        "lin": (lin["val_alpha_mse"], lin["val_zeta_mse"]), "lin_train": lin["train_mse"],
        "knn": (knn["val_alpha_mse"], knn["val_zeta_mse"]),
        "ols_val": tuple(ols_val), "ols_train": tuple(ols_train), "gd_val": tuple(gd_val),
        "lam_max": float(lam[0]), "n_fast": int((lam > 0.1).sum()), "n_live": int((lam > 0.01).sum()),
        "erank_corr": erank, "slow_share": tuple(slow_share), "best_k": best_k,
        "eta2_med": float(np.median(eta2)), "eta2_var": var_weighted_eta2,
        "pc_eta2_top": [float(v) for v in pc_eta2[:6]], "lam_top": [float(v) for v in lam[:6]],
        "std": m["diagnostics"]["median_feature_std"], "erank": m["diagnostics"]["centered_effective_rank"],
    })

r0 = rows[0]
print(f"train clips {r0['n_train']}, val clips {r0['n_val']}, (alpha, zeta) classes {r0['classes']}\n")

print("TABLE 1  validation MSE (alpha/zeta): official probe vs closed-form least squares on the same features")
print(f"{'run':38s} {'probe a/z':>13s} {'probe':>6s} {'OLS a/z':>13s} {'OLS':>6s} {'gap':>6s} {'kNN a/z':>13s} {'kNN':>6s} {'GDsim':>6s}")
for r in rows:
    probe, ols, knn, gd = np.mean(r["lin"]), np.mean(r["ols_val"]), np.mean(r["knn"]), np.mean(r["gd_val"])
    print(f"{r['name'][:38]:38s} {r['lin'][0]:6.3f}/{r['lin'][1]:<6.3f} {probe:6.3f} "
          f"{r['ols_val'][0]:6.3f}/{r['ols_val'][1]:<6.3f} {ols:6.3f} {probe - ols:6.3f} "
          f"{r['knn'][0]:6.3f}/{r['knn'][1]:<6.3f} {knn:6.3f} {gd:6.3f}")

print("\nTABLE 2  correlation spectrum of the z-scored features (what 1000 GD steps can reach)")
print(f"{'run':38s} {'raw std':>9s} {'erank':>6s} {'lam_max':>8s} {'#lam>0.1':>9s} {'#lam>0.01':>10s} {'slow share a/z':>15s}")
for r in rows:
    print(f"{r['name'][:38]:38s} {r['std']:9.2g} {r['erank']:6.1f} {r['lam_max']:8.1f} {r['n_fast']:9d} {r['n_live']:10d} "
          f"{r['slow_share'][0]:7.2f}/{r['slow_share'][1]:<7.2f}")

print("\nTABLE 3  how much feature variance is about the physical parameters (eta^2 = between-class share)")
print(f"{'run':38s} {'median feat':>11s} {'var-weighted':>12s}  top-6 PCs: lambda (eta^2)")
for r in rows:
    tops = "  ".join(f"{l:5.1f}({e:.2f})" for l, e in zip(r["lam_top"], r["pc_eta2_top"]))
    print(f"{r['name'][:38]:38s} {r['eta2_med']:11.3f} {r['eta2_var']:12.3f}  {tops}")

print("\nTABLE 4  best validation MSE using only the top-k principal components (k in brackets)")
for r in rows:
    a, z = r["best_k"]["alpha"], r["best_k"]["zeta"]
    print(f"{r['name'][:38]:38s} alpha {a[0]:.3f} (k={a[1]:3d})   zeta {z[0]:.3f} (k={z[1]:3d})")
