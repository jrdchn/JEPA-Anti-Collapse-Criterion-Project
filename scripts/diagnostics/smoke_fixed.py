"""GPU smoke tests for the corrected and new criteria: 40 training micro-batches each, then validation.

Overrides are read from the real queue file, so what is tested is what the runner will launch.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

repo = Path(sys.argv[1])
names = sys.argv[2:]
out = Path(os.environ.get("JEPA_WORK_DIR", "D:/jepa_local")) / "smoke"
out.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, USER="local", THE_WELL_DATA_DIR=os.environ.get("THE_WELL_DATA_DIR", "C:/jepa_local/data"), WANDB_MODE="offline",
           PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONWARNINGS="ignore")
base = ["configs/train_activematter_fall26.yaml", f"out_path={(out / 'runs').as_posix()}",
        "++train.val_steps=1000", "train.num_epochs=1", "++train.steps=40"]
queue = json.loads((repo / "scripts/local/queue.json").read_text(encoding="utf-8"))
overrides = {entry["criterion"]: entry["overrides"] for entry in queue if "overrides" in entry}
pattern = re.compile(r"batch 0 loss|Epoch \d val loss|Traceback|Error|all checkpoints|nan")
for name in names:
    command = [sys.executable, "-u", "-m", "physics_jepa.train_jepa", *base, *overrides[name],
               f"train.run_name=smoke-{name}", "--dry_run"]
    log_path = out / f"smoke-{name}.log"
    with open(log_path, "w", encoding="utf-8") as handle:
        code = subprocess.run(command, cwd=repo, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
    text = log_path.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines() if pattern.search(line)]
    print(f"== {name}: exit {code}", flush=True)
    for line in lines[-6:]:
        print("   ", line[:170], flush=True)
    if code != 0:
        print("    --- log tail ---")
        for line in text.splitlines()[-25:]:
            print("    " + line[:200])
ema_files = sorted((out / "runs").glob("*smoke-ema-clip*/*EMA*"))
print("EMA checkpoints:", [f"{p.parent.name[-19:]}/{p.name}" for p in ema_files])
