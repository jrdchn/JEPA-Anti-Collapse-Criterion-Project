"""Check the seed-stage choice with and without the exclude list, without touching the real work dir."""
import os
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts" / "local"))
import run_plan

plan = run_plan.Plan(os.environ.get("THE_WELL_DATA_DIR", "C:/jepa_local/data"), os.environ.get("JEPA_WORK_DIR", "D:/jepa_local"), 6)
plan.work = Path(tempfile.mkdtemp())  # seed_choice.json goes here; results/runs still read from D:/jepa_local
queue = json.loads(Path("scripts/local/queue.json").read_text(encoding="utf-8"))
criteria = dict(run_plan.CRITERIA)
for entry in queue:
    if "criterion" in entry and "overrides" in entry:
        criteria[entry["criterion"]] = entry["overrides"]
spec = next(e["seeds_for_best"] for e in queue if "seeds_for_best" in e)
print("spec:", spec)
for label, s in [("without exclude", {k: v for k, v in spec.items() if k != "exclude"}), ("with exclude", spec)]:
    plan._seed_choice = None
    jobs = plan.best_for_seeds(s, criteria)
    print(label, "->", sorted({j["criterion"] for j in jobs}), [j["name"] for j in jobs])
print("next job now:", plan.next_job(queue, set())["name"])
