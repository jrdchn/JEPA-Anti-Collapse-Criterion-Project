"""GPU smoke tests for the four new criteria: a few dozen training steps each, one val batch.

The EMA test runs two short epochs with a resume checkpoint, then reruns the same command to
check that the saved target encoder and EMA counter restore cleanly.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

repo = Path(sys.argv[1])
out = Path(os.environ.get("JEPA_WORK_DIR", "D:/jepa_local")) / "smoke"
out.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, USER="local", THE_WELL_DATA_DIR=os.environ.get("THE_WELL_DATA_DIR", "C:/jepa_local/data"), WANDB_MODE="offline",
           PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONWARNINGS="ignore")
base = ["configs/train_activematter_fall26.yaml", f"out_path={(out / 'runs').as_posix()}",
        "++train.val_steps=1000"]
tests = {
    "sigreg-tokens": ["train.num_epochs=1", "++train.steps=40", "++model.loss=sigreg_tokens",
                      "train.bcs_coeff=1", "++train.token_slices=256"],
    "cross-corr": ["train.num_epochs=1", "++train.steps=40", "++model.loss=cross_correlation",
                   "++train.cc_offdiag_coeff=0.005"],
    "coding-rate": ["train.num_epochs=1", "++train.steps=40", "train.std_coeff=0", "train.cov_coeff=0",
                    "++train.coding_rate_coeff=20"],
    "ema": ["train.num_epochs=2", "++train.steps=20", "train.std_coeff=0", "train.cov_coeff=0",
            "++train.ema_target=true", "++train.ema_momentum=0.98", "++train.ema_momentum_end=1.0",
            f"++train.resume_checkpoint={(out / 'ema-smoke.pt').as_posix()}"],
}
(out / "ema-smoke.pt").unlink(missing_ok=True)
pattern = re.compile(r"batch 0 loss|Epoch \d val loss|Resuming|Saved resume|Traceback|Error|all checkpoints")
for name, overrides in tests.items():
    runs = 2 if name == "ema" else 1
    for attempt in range(runs):
        command = [sys.executable, "-u", "-m", "physics_jepa.train_jepa", *base, *overrides,
                   f"train.run_name=smoke-{name}", "--dry_run"]
        log_path = out / f"smoke-{name}{'-resume' if attempt else ''}.log"
        with open(log_path, "w", encoding="utf-8") as handle:
            code = subprocess.run(command, cwd=repo, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
        lines = [line.strip() for line in log_path.read_text(encoding="utf-8").splitlines() if pattern.search(line)]
        print(f"== {name}{' (rerun)' if attempt else ''}: exit {code}")
        for line in lines[-8:]:
            print("   ", line[:160])
ema_files = sorted((out / "runs").glob("*smoke-ema*/*EMA*"))
print("EMA checkpoints:", [f"{p.parent.name[-19:]}/{p.name}" for p in ema_files])
