"""Draw the criterion comparison from the output of compare_runs.py.

One row per criterion, one dot per seed, in three panels on the same scale: selection score,
exact linear probe, kNN. The untrained encoder is drawn as a reference line.

Usage: python scripts/diagnostics/plot_comparison.py [comparison.json] [out.png]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/local_runs/comparison.json"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs/figures/criteria_vs_baselines.png"

BASELINE, OTHER = "#f47230", "#257de0"          # categorical slots 2 and 1
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PROVIDED = {"vicreg": "vicreg", "sigreg": "sigreg", "none": "no anti-collapse term"}
PANELS = [("score", "Score (mean of both probes)"), ("linear", "Linear probe, solved exactly"), ("knn", "kNN, k = 5")]

data = json.loads(src.read_text(encoding="utf-8"))
runs, criteria = data["runs"], data["criteria"]
untrained = runs[criteria["untrained"]["runs"][0]]
rows = [c for c in criteria if c != "untrained"]            # already sorted by mean score

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9})
fig, axes = plt.subplots(1, 3, figsize=(10.5, 6.0), sharey=True)
for ax, (key, title) in zip(axes, PANELS):
    ax.axvline(untrained[key], color=AXIS, lw=1.2, zorder=1)
    for y, c in enumerate(rows):
        values = [runs[n][key] for n in criteria[c]["runs"]]
        ax.scatter(values, [y] * len(values), s=52, color=BASELINE if c in PROVIDED else OTHER,
                   edgecolors="white", linewidths=1.5, zorder=3)
        if len(values) > 1:
            ax.plot([criteria[c][key][0]] * 2, [y - 0.32, y + 0.32], color=INK, lw=1.6, zorder=4,
                    solid_capstyle="butt")
    ax.set_title(title, loc="left", fontsize=9.5, color=INK, pad=8)
    ax.set_xlim(0.15, 0.60)
    ax.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=INK2)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("validation MSE", color=INK2)
axes[0].set_yticks(range(len(rows)))
axes[0].set_yticklabels([f"{PROVIDED[c]}  (baseline)" if c in PROVIDED else c for c in rows], color=INK)
axes[0].set_ylim(len(rows) - 0.4, -0.6)

handles = [
    Line2D([], [], marker="o", ls="", color=BASELINE, markeredgecolor="white", markersize=8, label="Provided baseline, one dot per seed"),
    Line2D([], [], marker="o", ls="", color=OTHER, markeredgecolor="white", markersize=8, label="Other criterion, one dot per seed"),
    Line2D([], [], marker="|", ls="", color=INK, markersize=11, markeredgewidth=1.6, label="Mean over seeds"),
    Line2D([], [], color=AXIS, lw=1.2, label="Untrained encoder"),
]
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 0.945), ncol=4, frameon=False,
           fontsize=8.5, labelcolor=INK2, handletextpad=0.5, columnspacing=1.8)
fig.suptitle("Validation error of every valid criterion, 6 epochs (lower is better)", x=0.015, y=0.985,
             ha="left", fontsize=11.5, color=INK, fontweight="semibold")
fig.subplots_adjust(left=0.185, right=0.985, top=0.855, bottom=0.085, wspace=0.11)
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=200, facecolor="white")
print(f"wrote {out}")
