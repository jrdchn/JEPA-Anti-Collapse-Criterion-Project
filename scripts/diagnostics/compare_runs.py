"""Compare every valid run with the baselines (read-only; CPU only).

Recomputes the exact linear probe and kNN from the saved pooled embeddings so that the error of
every validation clip is known, then reports:

  1. per-run scores with a 95% interval from resampling the 24 validation simulations;
  2. per-criterion means and spreads over seeds;
  3. each criterion against each baseline: difference of seed means, a Welch interval over seeds,
     a paired interval over validation simulations, and the difference at each shared seed;
  4. collapse metrics of every run, and their rank correlation with the score;
  5. which validation simulations carry the error.

The probes follow evaluate.py exactly; the script asserts that it reproduces metrics.json.
Clips of one simulation overlap in time (stride 1), so the simulation, not the clip, is the
independent unit of the validation split.

Usage: python scripts/diagnostics/compare_runs.py [--json out.json] [--bootstrap 10000]
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.neighbors import KNeighborsRegressor

RES = Path(os.environ.get("JEPA_WORK_DIR", "D:/jepa_local")) / "results"

# Runs trained with a flawed implementation of the clip-level terms (experiment log, Finding 3).
FLAWED = {"clip-only", "token-clip", "coding-rate", "clip-only-fixed", "clip-pred", "ema-clip"}
BASELINES = ["vicreg", "sigreg", "none"]
# Teammates' cluster checkpoints (seed 42) and the baseline each one belongs to.
TEAM = {"team-vicreg_ep6": "vicreg", "team-sigreg_ep6": "sigreg",
        "team-no-anticollapse_ep6": "none", "team-vicreg-corr_ep6": "vicreg-corr"}


def parse(name):
    """Return (criterion, seed, source) for a final online-encoder checkpoint, else None."""
    if name in TEAM:
        return TEAM[name], 42, "cluster"
    if name == "untrained_raw_seed42":
        return "untrained", 42, "local"
    m = re.fullmatch(r"(.+)_raw-n1\.0_seed(\d+)", name)
    if m and m.group(1) not in FLAWED:
        return m.group(1), int(m.group(2)), "local"
    m = re.fullmatch(r"(.+)_(std-n[\d.]+)_seed(\d+)", name)
    if m:
        return f"{m.group(1)} ({m.group(2)})", int(m.group(3)), "local"
    return None        # EMA target copies, intermediate epochs, flawed runs


def load(path):
    with np.load(path, allow_pickle=False) as f:
        ids = f["clip_ids"]
        sim = np.char.add(np.char.add(ids[:, 0], "|"), ids[:, 1])
        return f["embeddings"].astype(np.float64), f["labels"].astype(np.float64), sim


def clip_errors(run):
    """Squared error of every validation clip, shape (clips, 2 probes, 2 targets)."""
    xt, yt, _ = load(RES / run / "emb_train.npz")
    xv, yv, sim = load(RES / run / "emb_val.npz")
    ym, ys = yt.mean(0), yt.std(0)
    yt, yv = (yt - ym) / ys, (yv - ym) / ys
    xm, xs = xt.mean(0), xt.std(0)
    xs = np.where(xs > 1e-8, xs, 1.0)
    zt, zv = (xt - xm) / xs, (xv - xm) / xs

    def bias(a):
        return np.concatenate([a, np.ones((len(a), 1))], axis=1)

    w = np.linalg.lstsq(bias(zt), yt, rcond=1e-6)[0]
    lin = (bias(zv) @ w - yv) ** 2
    # evaluate.py runs kNN on float32 features.
    knn = KNeighborsRegressor(n_neighbors=5, metric="euclidean", weights="uniform")
    knn.fit(zt.astype(np.float32), yt.astype(np.float32))
    kn = (knn.predict(zv.astype(np.float32)) - yv) ** 2

    # Collapse metrics on the z-scored training features (what both probes see).
    lam = np.clip(np.linalg.eigvalsh(zt.T @ zt / len(zt))[::-1], 0, None)
    p = lam / lam.sum()
    spec = {"top1_share": float(p[0]), "dirs_above_0.01": int((lam > 0.01).sum()),
            "corr_erank": float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))}
    return np.stack([lin, kn], axis=1), sim, yv, spec


def welch(a, b):
    """Difference of means a - b with a 95% Welch interval; None when a spread is unavailable."""
    a, b = np.asarray(a), np.asarray(b)
    diff = a.mean() - b.mean()
    if len(a) < 2 or len(b) < 2:
        return diff, None, None
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = stats.t.ppf(0.975, dof) * se
    return diff, diff - half, diff + half


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--bootstrap", type=int, default=10000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    runs = {}
    for d in sorted(RES.iterdir()):
        key = parse(d.name)
        if key is None or not (d / "emb_val.npz").exists():
            continue
        err, sim, yv, spec = clip_errors(d.name)
        m = json.loads((d / "metrics.json").read_text())
        # Same numbers as the official evaluation.
        assert abs(err[:, 0].mean() - m["linear_probe_exact"]["val_mse"]) < 1e-6, d.name
        assert abs(err[:, 1].mean() - m["knn"]["val_mse"]) < 2e-4, d.name
        sims = np.unique(sim)
        per_sim = np.stack([err[sim == s].mean(0) for s in sims])      # (24, probe, target)
        runs[d.name] = {
            "criterion": key[0], "seed": key[1], "source": key[2], "per_sim": per_sim,
            "sims": sims, "labels": np.stack([yv[sim == s][0] for s in sims]),
            "linear": float(err[:, 0].mean()), "knn": float(err[:, 1].mean()),
            "alpha": float(err[:, :, 0].mean()), "zeta": float(err[:, :, 1].mean()),
            "lin_az": err[:, 0].mean(0).tolist(), "knn_az": err[:, 1].mean(0).tolist(),
            "score": float(err.mean()), "linear_1000": m["linear_probe"][-1]["val_mse"],
            "score_1000": (m["linear_probe"][-1]["val_mse"] + float(err[:, 1].mean())) / 2,
            "std": m["diagnostics"]["median_feature_std"],
            "erank": m["diagnostics"]["centered_effective_rank"], **spec,
        }
    n_sim = len(next(iter(runs.values()))["sims"])
    draws = rng.integers(0, n_sim, size=(args.bootstrap, n_sim))

    def interval(per_sim_score):
        means = per_sim_score[draws].mean(1)
        return np.percentile(means, [2.5, 97.5])

    print(f"{len(runs)} valid final checkpoints, {n_sim} validation simulations, "
          f"{len(np.unique(next(iter(runs.values()))['labels'], axis=0))} parameter pairs\n")

    print("TABLE 1  every valid run; interval = 95% from resampling validation simulations")
    print(f"{'run':40s} {'score':>6s} {'95% interval':>15s} {'lin a/z':>12s} {'knn a/z':>12s} {'lin1000':>7s}")
    for name, r in sorted(runs.items(), key=lambda kv: kv[1]["score"]):
        lo, hi = interval(r["per_sim"].mean((1, 2)))
        r["ci"] = (float(lo), float(hi))
        print(f"{name:40s} {r['score']:6.4f} [{lo:.3f}, {hi:.3f}] {r['lin_az'][0]:5.3f}/{r['lin_az'][1]:<5.3f} "
              f"{r['knn_az'][0]:5.3f}/{r['knn_az'][1]:<5.3f} {r['linear_1000']:7.4f}")

    # Group by criterion. A local seed-42 run replaces the cluster run of the same seed.
    groups = {}
    for name, r in runs.items():
        groups.setdefault(r["criterion"], {})
        cur = groups[r["criterion"]].get(r["seed"])
        if cur is None or runs[cur]["source"] == "cluster":
            groups[r["criterion"]][r["seed"]] = name
    order = sorted(groups, key=lambda c: np.mean([runs[n]["score"] for n in groups[c].values()]))

    print("\nTABLE 2  criteria, mean over seeds (sample std in brackets; '-' with one seed)")
    print(f"{'criterion':22s} {'seeds':>9s} {'score':>14s} {'linear':>14s} {'kNN':>14s} {'alpha':>14s} {'zeta':>14s} {'score 1000-step':>15s}")
    summary = {}
    for c in order:
        names = [groups[c][s] for s in sorted(groups[c])]
        row = {}
        for k in ("score", "linear", "knn", "alpha", "zeta", "score_1000"):
            v = np.array([runs[n][k] for n in names])
            row[k] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else None)
        summary[c] = {"runs": names, **row}
        seeds = ",".join(f"{s}{'c' if runs[groups[c][s]]['source'] == 'cluster' else ''}" for s in sorted(groups[c]))
        cells = " ".join(f"{m:6.4f} ({s:.3f})" if s is not None else f"{m:6.4f}    -   " for m, s in row.values())
        print(f"{c:22s} {seeds:>9s} {cells}")
    print("  seeds marked c were trained on the cluster by teammates; alpha and zeta average both probes")

    print("\nTABLE 3  criterion minus baseline (negative = criterion better)")
    print("  seeds: difference of seed means, 95% Welch interval over seeds")
    print("  val  : same difference, 95% interval from resampling validation simulations (seeds fixed)")
    comparisons = {}
    for base in BASELINES + ["untrained"]:
        b_names = summary[base]["runs"]
        b_scores = [runs[n]["score"] for n in b_names]
        b_sim = np.mean([runs[n]["per_sim"].mean((1, 2)) for n in b_names], axis=0)
        print(f"\n  against {base} (n={len(b_names)}, mean {np.mean(b_scores):.4f})")
        print(f"  {'criterion':22s} {'n':>2s} {'diff':>8s} {'seeds 95%':>20s} {'val 95%':>20s} {'wins':>6s}")
        for c in order:
            if c == base:
                continue
            a_names = summary[c]["runs"]
            a_scores = [runs[n]["score"] for n in a_names]
            diff, lo, hi = welch(a_scores, b_scores)
            a_sim = np.mean([runs[n]["per_sim"].mean((1, 2)) for n in a_names], axis=0)
            vlo, vhi = interval(a_sim - b_sim)
            wins = sum(a < b for a in a_scores for b in b_scores)
            comparisons[f"{c} vs {base}"] = {"diff": float(diff), "seed_ci": None if lo is None else (float(lo), float(hi)),
                                             "val_ci": (float(vlo), float(vhi)), "pair_wins": wins,
                                             "pairs": len(a_scores) * len(b_scores)}
            seed_ci = f"[{lo:+.3f}, {hi:+.3f}]" if lo is not None else "one seed"
            print(f"  {c:22s} {len(a_names):2d} {diff:+8.4f} {seed_ci:>20s} [{vlo:+.3f}, {vhi:+.3f}] "
                  f"{wins:3d}/{len(a_scores) * len(b_scores):<2d}")

    print("\nTABLE 3b  score difference from vicreg at the same seed (local runs only)")
    print(f"  {'criterion':22s} " + " ".join(f"{'seed ' + str(s):>9s}" for s in (42, 43, 44)) + f" {'mean':>9s}")
    seed_pairs = {}
    for c in order:
        shared = [s for s in (42, 43, 44) if s in groups[c] and s in groups["vicreg"]
                  and runs[groups[c][s]]["source"] == "local"]
        if c == "vicreg" or len(shared) < 2:
            continue
        d = {s: runs[groups[c][s]]["score"] - runs[groups["vicreg"][s]]["score"] for s in shared}
        seed_pairs[c] = d
        print(f"  {c:22s} " + " ".join(f"{d[s]:+9.4f}" if s in d else f"{'-':>9s}" for s in (42, 43, 44))
              + f" {np.mean(list(d.values())):+9.4f}")

    print("\nTABLE 4  collapse metrics (validation features before scaling; spectrum of z-scored training features)")
    print(f"{'run':40s} {'score':>6s} {'feat std':>9s} {'eff rank':>8s} {'corr rank':>9s} {'top-1 share':>11s} {'dirs>0.01':>9s}")
    for name, r in sorted(runs.items(), key=lambda kv: kv[1]["score"]):
        print(f"{name:40s} {r['score']:6.4f} {r['std']:9.2e} {r['erank']:8.1f} {r['corr_erank']:9.1f} "
              f"{r['top1_share']:11.3f} {r['dirs_above_0.01']:9d}")
    names = list(runs)
    print("\n  Spearman rank correlation with the score over all valid runs (n=%d):" % len(names))
    for k in ("std", "erank", "corr_erank", "top1_share", "linear", "knn"):
        rho, p = stats.spearmanr([runs[n][k] for n in names], [runs[n]["score"] for n in names])
        print(f"    {k:12s} rho {rho:+.2f}  p {p:.3f}")
    rho, p = stats.spearmanr([runs[n]["linear"] for n in names], [runs[n]["knn"] for n in names])
    print(f"    linear vs kNN  rho {rho:+.2f}  p {p:.3f}")

    print("\nTABLE 5  score per validation simulation (mean of both probes and both targets)")
    cols = [c for c in ("ema-clip-corrfix", "token-clip-corrfix", "ema", "vicreg", "vicreg-corr", "sigreg", "none", "untrained") if c in summary]
    any_run = next(iter(runs.values()))
    # Undo the z-scoring for display with the training label statistics.
    yt = load(RES / next(iter(runs)) / "emb_train.npz")[1]
    raw = any_run["labels"] * yt.std(0) + yt.mean(0)
    print(f"{'alpha':>6s} {'zeta':>5s} " + " ".join(f"{c[:12]:>12s}" for c in cols))
    table = np.stack([np.mean([runs[n]["per_sim"].mean((1, 2)) for n in summary[c]["runs"]], axis=0) for c in cols], axis=1)
    for i in np.lexsort((raw[:, 0], raw[:, 1])):
        print(f"{raw[i, 0]:6.0f} {raw[i, 1]:5.0f} " + " ".join(f"{v:12.3f}" for v in table[i]))
    print(f"{'mean':>12s} " + " ".join(f"{v:12.3f}" for v in table.mean(0)))
    top = np.sort(table, axis=0)[::-1]
    print(f"{'top-3 share':>12s} " + " ".join(f"{v:12.2f}" for v in top[:3].sum(0) / top.sum(0)))

    if args.json:
        out = {"runs": {n: {k: v for k, v in r.items() if k not in ("per_sim", "sims", "labels")} for n, r in runs.items()},
               "criteria": summary, "comparisons": comparisons, "seed_differences_from_vicreg": seed_pairs,
               "per_simulation": {"alpha": raw[:, 0].tolist(), "zeta": raw[:, 1].tolist(),
                                  **{c: table[:, j].tolist() for j, c in enumerate(cols)}}}
        args.json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
