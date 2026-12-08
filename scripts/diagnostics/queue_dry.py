"""Walk the queue without training: print the job order the runner would follow."""
import os
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts" / "local"))
import run_plan

plan = run_plan.Plan(os.environ.get("THE_WELL_DATA_DIR", "C:/jepa_local/data"), os.environ.get("JEPA_WORK_DIR", "D:/jepa_local"), 6)
queue = json.loads(Path("scripts/local/queue.json").read_text(encoding="utf-8"))
attempted = set()
# Mark each job attempted as it is listed, so the walk reaches the later entries.
for _ in range(60):
    job = plan.next_job(queue, attempted)
    if job is None:
        print("queue complete")
        break
    attempted.add(job["name"])
    print(job["kind"], job["name"], job.get("checkpoint", ""))
