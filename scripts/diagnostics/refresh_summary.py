"""Add the exactly solved linear probe to every saved result and rewrite the summary (CPU only)."""
import os
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts" / "local"))
import run_plan

plan = run_plan.Plan(os.environ.get("THE_WELL_DATA_DIR", "C:/jepa_local/data"), os.environ.get("JEPA_WORK_DIR", "D:/jepa_local"), 6)
before = {p.parent.name: json.loads(p.read_text()) for p in plan.results.glob("*/metrics.json")}
plan.write_summary()
changed = 0
for name, old in before.items():
    new = json.loads(plan.metrics_path(name).read_text())
    # The earlier numbers must be untouched; only the new key may be added.
    assert new["linear_probe"] == old["linear_probe"] and new["knn"] == old["knn"], name
    assert new.get("diagnostics") == old.get("diagnostics"), name
    changed += "linear_probe_exact" not in old
print(f"results: {len(before)}, exact probe added to: {changed}; earlier numbers unchanged in all")
print((plan.work / "summary.md").read_text(encoding="utf-8"))
