"""Run JEPA training and evaluation jobs from a queue file on one local GPU, resumably.

Every job trains with physics_jepa.train_jepa, then extracts pooled embeddings and evaluates
them with the repository's evaluate.py (linear probe + 5-NN, z-scored labels, validation MSE).
The queue file is re-read before every job, so jobs can be added, removed or reordered while
the runner is going. A job whose metrics.json exists is skipped, so the runner can be restarted
at any time; an interrupted training run resumes from its epoch checkpoint.

Queue entries (a JSON list, run in order):
  {"controls": true}
      Evaluate the teammates' checkpoints after epochs 2, 4 and 6, and an untrained encoder.
  {"criterion": "vicreg-corr", "inputs": "raw-n1.0", "seed": 42}
      criterion is a key of CRITERIA, or a new name given with "overrides": [Hydra overrides].
      Optional "extra_checkpoints": ["ConvEncoderEMA"] also evaluates those saved weights.
  {"seeds_for_best": {"new": 2, "baselines": 1, "seeds": [43, 44], "inputs": "raw-n1.0"}}
      Expanded only when reached: extra seeds for the best new criteria and the best baseline,
      ranked by their seed-42 validation score.
  {"intermediate_epochs": [2, 4]}
      Evaluate the checkpoints saved after those epochs for every run listed explicitly earlier
      in the queue (results named <run>_ep2, ...). Descriptive only: selection uses the final
      epoch, and mid-run checkpoints were taken before the learning-rate schedule finished.

Model selection uses only the validation split. Score = mean of the exactly solved linear
probe's validation MSE (evaluate.py --exact-linear) and the kNN validation MSE (lower is
better). The 1000-step linear probe is still run and reported next to it. After every job the
runner writes summary.md in the work directory, sorted by score.

Usage (from the repository root):
    python scripts/local/run_plan.py --data-root C:/jepa_local/data --work-dir D:/jepa_local \
        --queue scripts/local/queue.json
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = "configs/train_activematter_fall26.yaml"
STATS = "configs/dataset/active_matter_channel_stats.json"
TEAM = REPO / "checkpoints"
TEAM_RUNS = {
    "vicreg": "active_matter-4frames-cnn-jepa-vicreg-6ep-seed42_2026-11-30_19-17-29",
    "sigreg": "active_matter-4frames-cnn-jepa-sigreg-6ep-seed42_2026-12-04_06-38-45",
    "no-anticollapse": "active_matter-4frames-cnn-jepa-no-anticollapse-6ep-seed42_2026-12-01_02-56-03",
    "vicreg-corr": "active_matter-4frames-cnn-jepa-vicreg-corr-6ep-seed42_2026-12-04_07-48-09",
}
# Seed-42, raw-input results of the provided criteria come from the teammates' runs.
BASELINE_RESULTS = {
    "none": "team-no-anticollapse_ep6",
    "vicreg": "team-vicreg_ep6",
    "vicreg-corr": "team-vicreg-corr_ep6",
    "sigreg": "team-sigreg_ep6",
}

# Criterion overrides, independent of the input setting. Queue entries can add more.
CRITERIA = {
    "none": ["train.std_coeff=0", "train.cov_coeff=0"],
    "vicreg": [],
    "vicreg-corr": ["++train.zscore_for_cov=true"],
    "sigreg": ["++model.loss=gaussian_matching"],
    "sigreg-fixed-bcs1": ["++model.loss=gaussian_matching", "++train.resample_slices=true", "train.bcs_coeff=1"],
    "sigreg-fixed-bcs10": ["++model.loss=gaussian_matching", "++train.resample_slices=true", "train.bcs_coeff=10"],
    "sigreg-fixed-bcs100": ["++model.loss=gaussian_matching", "++train.resample_slices=true", "train.bcs_coeff=100"],
    "clip-only": ["++train.zscore_for_cov=true", "train.std_coeff=0", "train.cov_coeff=0",
                  "++train.clip_std_coeff=40", "++train.clip_cov_coeff=2"],
    "token-clip": ["++train.zscore_for_cov=true", "++train.clip_std_coeff=40", "++train.clip_cov_coeff=2"],
}

# Input settings: (standardize channels, training noise std).
INPUTS = {
    "raw-n1.0": (False, 1.0),
    "std-n1.0": (True, 1.0),
    "std-n0.3": (True, 0.3),
    "std-n0.0": (True, 0.0),
}


LOG_FILE = None  # set in main(); the runner appends here so restarts keep one history


def log(message):
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)
    if LOG_FILE is not None:
        with open(LOG_FILE, "a", encoding="utf-8") as handle:
            handle.write(f"[{stamp}] {message}\n")


def run_name(criterion, inputs, seed):
    return f"{criterion}_{inputs}_seed{seed}"


class Plan:
    def __init__(self, data_root, work_dir, epochs):
        self.data_root = Path(data_root)
        self.work = Path(work_dir)
        self.epochs = epochs
        self.runs_dir = self.work / "runs"
        self.results = self.work / "results"
        self.logs = self.work / "logs"
        for path in (self.runs_dir, self.results, self.logs):
            path.mkdir(parents=True, exist_ok=True)
        self.env = dict(os.environ, USER=os.environ.get("USER", "local"),
                        THE_WELL_DATA_DIR=str(self.data_root), WANDB_MODE="offline",
                        WANDB_DIR=str(self.work / "wandb"), PYTHONIOENCODING="utf-8", PYTHONUTF8="1",
                        PYTHONWARNINGS="ignore", LOKY_MAX_CPU_COUNT="8")
        (self.work / "wandb").mkdir(exist_ok=True)

    def run(self, command, log_name):
        log_path = self.logs / f"{log_name}.log"
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(f"\n$ {' '.join(command)}\n")
            handle.flush()
            result = subprocess.run(command, cwd=REPO, env=self.env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode != 0:
            raise RuntimeError(f"Command failed ({result.returncode}); see {log_path}")

    def metrics_path(self, name):
        return self.results / name / "metrics.json"

    def score(self, name):
        """Selection score: mean of the exactly solved linear probe and kNN validation MSE."""
        path = self.metrics_path(name)
        if not path.exists():
            return None
        report = json.loads(path.read_text())
        if "linear_probe_exact" not in report:
            report = self.add_exact_probe(name)
        return (report["linear_probe_exact"]["val_mse"] + report["knn"]["val_mse"]) / 2

    def add_exact_probe(self, name):
        """Add the exactly solved linear probe to metrics saved before it existed.

        Uses evaluate.py's own function on the embeddings stored next to the metrics; the
        1000-step probe and kNN numbers already in the file are left as they are.
        """
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        from evaluate import evaluate_linear_probe_exact, load_split
        folder = self.results / name
        report = json.loads(self.metrics_path(name).read_text())
        x_train, y_train = load_split(folder / "emb_train.npz")
        x_val, y_val = load_split(folder / "emb_val.npz")
        report["linear_probe_exact"] = evaluate_linear_probe_exact(x_train, y_train, x_val, y_val)
        self.metrics_path(name).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return report

    def evaluate(self, name, checkpoint):
        """Extract pooled embeddings for a checkpoint and run the repository's evaluation."""
        if self.metrics_path(name).exists():
            return
        out = self.results / name
        out.mkdir(parents=True, exist_ok=True)
        log(f"evaluate {name}")
        self.run([sys.executable, "-u", "extract_embeddings.py", "--checkpoint", str(checkpoint),
                  "--data-dir", str(self.data_root / "active_matter"), "--output-prefix", str(out / "emb"),
                  "--num-workers", "6", "--batch-size", "16"], f"{name}-eval")
        self.run([sys.executable, "evaluate.py", "--train", str(out / "emb_train.npz"),
                  "--val", str(out / "emb_val.npz"), "--probe", "both", "--exact-linear", "--diagnostics",
                  "--output", str(out / "metrics.json")], f"{name}-eval")
        log(f"done {name}: score {self.score(name):.4f}")

    def find_run_dir(self, name):
        final = f"ConvEncoder_{self.epochs - 1}.pth"
        matches = sorted(self.runs_dir.glob(f"*-{name}_*/{final}"))
        return matches[-1].parent if matches else None

    def job_done(self, job):
        names = [job["name"]] + [f"{job['name']}_{prefix.lower()}" for prefix in job["extra"]]
        return all(self.metrics_path(name).exists() for name in names)

    def train(self, job):
        """Train one configuration (unless already trained) and evaluate its checkpoints."""
        name = job["name"]
        standardize, noise = INPUTS[job["inputs"]]
        overrides = [f"train.num_epochs={self.epochs}", f"train.run_name={name}",
                     f"out_path={self.runs_dir.as_posix()}", f"++seed={job['seed']}",
                     f"train.noise_std={noise}",
                     f"++train.resume_checkpoint={(self.runs_dir / (name + '.pt')).as_posix()}"]
        if standardize:
            overrides.append(f"++dataset.channel_stats={STATS}")
        overrides += job["overrides"]
        try:
            finished = self.find_run_dir(name)
            if finished is None:
                log(f"train {name}")
                self.run([sys.executable, "-u", "-m", "physics_jepa.train_jepa", CONFIG, *overrides], name)
                finished = self.find_run_dir(name)
                if finished is None:
                    raise RuntimeError(f"No final checkpoint for {name}")
            self.evaluate(name, finished / f"ConvEncoder_{self.epochs - 1}.pth")
            for prefix in job["extra"]:
                self.evaluate(f"{name}_{prefix.lower()}", finished / f"{prefix}_{self.epochs - 1}.pth")
        except RuntimeError as error:
            # Keep going: a failed run is reported and left out of model selection.
            log(f"FAILED {name}: {error}")

    def controls(self):
        for label, run_dir in TEAM_RUNS.items():
            for epoch in (1, 3, 5):
                checkpoint = TEAM / run_dir / f"ConvEncoder_{epoch}.pth"
                if checkpoint.exists():
                    self.evaluate(f"team-{label}_ep{epoch + 1}", checkpoint)
        self.untrained(standardize=False)

    def controls_done(self):
        names = [f"team-{label}_ep{epoch + 1}" for label, run_dir in TEAM_RUNS.items() for epoch in (1, 3, 5)
                 if (TEAM / run_dir / f"ConvEncoder_{epoch}.pth").exists()]
        return all(self.metrics_path(name).exists() for name in names + ["untrained_raw_seed42"])

    def untrained(self, standardize):
        """Evaluate an untrained encoder (same architecture, seed 42) as a no-learning control."""
        label = "std" if standardize else "raw"
        folder = self.runs_dir / f"untrained-{label}-seed42"
        if not (folder / "ConvEncoder_0.pth").exists():
            sys.path.insert(0, str(REPO))
            from physics_jepa.utils.model_utils import ConvEncoder
            cfg = yaml.safe_load((TEAM / TEAM_RUNS["vicreg"] / "config.yaml").read_text())
            torch.manual_seed(42)
            encoder = ConvEncoder(in_chans=cfg["dataset"]["num_chans"], dims=cfg["model"]["dims"],
                                  num_res_blocks=cfg["model"]["num_res_blocks"],
                                  num_frames=cfg["dataset"]["num_frames"])
            folder.mkdir(parents=True, exist_ok=True)
            torch.save(encoder.state_dict(), folder / "ConvEncoder_0.pth")
            if standardize:
                cfg["dataset"]["channel_stats"] = STATS
            cfg["train"]["run_name"] = f"untrained-{label}-seed42"
            (folder / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        self.evaluate(f"untrained_{label}_seed42", folder / "ConvEncoder_0.pth")

    def best_for_seeds(self, spec, criteria):
        """Choose the best new criteria and best baseline by seed-42 validation score.

        spec["exclude"] lists criteria that are never chosen (e.g. near-copies of a baseline)."""
        inputs = spec.get("inputs", "raw-n1.0")
        excluded = set(spec.get("exclude", []))
        scored = {}
        for criterion in criteria:
            if criterion in excluded:
                continue
            result = BASELINE_RESULTS.get(criterion) if inputs == "raw-n1.0" else None
            value = self.score(result or run_name(criterion, inputs, 42))
            if value is not None:
                scored[criterion] = value
        new = sorted((c for c in scored if c not in BASELINE_RESULTS), key=scored.get)[:spec.get("new", 2)]
        base = sorted((c for c in scored if c in BASELINE_RESULTS), key=scored.get)[:spec.get("baselines", 1)]
        chosen = base + new
        if chosen != getattr(self, "_seed_choice", None):
            self._seed_choice = chosen
            log("seeds for: " + ", ".join(f"{c} {scored[c]:.4f}" for c in chosen))
            (self.work / "seed_choice.json").write_text(json.dumps({c: scored[c] for c in chosen}, indent=2))
        return [{"name": run_name(c, inputs, seed), "criterion": c, "inputs": inputs, "seed": seed,
                 "overrides": criteria[c], "extra": []} for seed in spec.get("seeds", [43, 44]) for c in chosen]

    def next_job(self, queue, attempted):
        """First unfinished job in queue order; seed expansion waits for everything before it."""
        criteria = dict(CRITERIA)
        for entry in queue:
            if "criterion" in entry and "overrides" in entry:
                criteria[entry["criterion"]] = entry["overrides"]
        for entry in queue:
            if "intermediate_epochs" in entry:
                for job in self.intermediate_jobs(queue, entry["intermediate_epochs"]):
                    if job["name"] not in attempted and not self.metrics_path(job["name"]).exists():
                        return job
                continue
            if entry.get("controls"):
                if not self.controls_done() and "controls" not in attempted:
                    return {"kind": "controls", "name": "controls"}
                continue
            if "seeds_for_best" in entry:
                jobs = self.best_for_seeds(entry["seeds_for_best"], criteria)
            else:
                criterion, inputs, seed = entry["criterion"], entry.get("inputs", "raw-n1.0"), entry.get("seed", 42)
                jobs = [{"name": run_name(criterion, inputs, seed), "criterion": criterion, "inputs": inputs,
                         "seed": seed, "overrides": criteria[criterion],
                         "extra": entry.get("extra_checkpoints", [])}]
            for job in jobs:
                if job["name"] not in attempted and not self.job_done(job):
                    return dict(job, kind="train")
        return None

    def intermediate_jobs(self, queue, epochs):
        """Evaluation jobs for mid-run checkpoints of the runs listed explicitly in the queue."""
        jobs = []
        for entry in queue:
            if "criterion" not in entry:
                continue
            name = run_name(entry["criterion"], entry.get("inputs", "raw-n1.0"), entry.get("seed", 42))
            run_dir = self.find_run_dir(name)
            if run_dir is None:
                continue
            for epoch in epochs:
                for prefix in ["ConvEncoder"] + entry.get("extra_checkpoints", []):
                    label = name if prefix == "ConvEncoder" else f"{name}_{prefix.lower()}"
                    jobs.append({"kind": "evaluate", "name": f"{label}_ep{epoch}",
                                 "checkpoint": run_dir / f"{prefix}_{epoch - 1}.pth"})
        return jobs

    def write_summary(self):
        rows = []
        for folder in sorted(self.results.iterdir()):
            path = folder / "metrics.json"
            if not path.exists():
                continue
            score = self.score(folder.name)          # also adds the exact probe to older metrics
            report = json.loads(path.read_text())
            rows.append((score, folder.name, report["linear_probe_exact"], report["linear_probe"][-1],
                         report["knn"], report.get("diagnostics", {})))
        lines = ["Score = mean of the exactly solved linear probe and kNN (validation MSE, lower is better). "
                 "The 1000-step columns are the earlier probe, kept for comparison.", "",
                 "| Run | Score | Linear exact (alpha/zeta) | kNN (alpha/zeta) | Linear 1000-step (alpha/zeta) "
                 "| Score with 1000-step | Median feature std | Effective rank |",
                 "|---|---|---|---|---|---|---|---|"]
        for score, name, exact, linear, knn, diag in sorted(rows, key=lambda row: row[0]):
            lines.append(f"| {name} | {score:.4f} | {exact['val_mse']:.4f} ({exact['val_alpha_mse']:.3f}/"
                         f"{exact['val_zeta_mse']:.3f}) | {knn['val_mse']:.4f} ({knn['val_alpha_mse']:.3f}/"
                         f"{knn['val_zeta_mse']:.3f}) | {linear['val_mse']:.4f} ({linear['val_alpha_mse']:.3f}/"
                         f"{linear['val_zeta_mse']:.3f}) | {(linear['val_mse'] + knn['val_mse']) / 2:.4f} | "
                         f"{diag.get('median_feature_std', float('nan')):.4g} | "
                         f"{diag.get('centered_effective_rank', float('nan')):.1f} |")
        (self.work / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run_queue(self, queue_path):
        attempted = set()
        self.write_summary()  # refresh at start so earlier results carry the exact probe too
        while True:
            # Re-read every time so edits to the queue take effect at the next job.
            job = self.next_job(json.loads(Path(queue_path).read_text(encoding="utf-8")), attempted)
            if job is None:
                log("queue complete")
                return
            attempted.add(job["name"])
            if job["kind"] == "controls":
                log("controls")
                self.controls()
            elif job["kind"] == "evaluate":
                try:
                    self.evaluate(job["name"], job["checkpoint"])
                except RuntimeError as error:
                    log(f"FAILED {job['name']}: {error}")
            else:
                self.train(job)
            self.write_summary()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True, help="Directory containing active_matter/")
    parser.add_argument("--work-dir", required=True, help="Where runs, embeddings, metrics and logs go")
    parser.add_argument("--queue", default=str(REPO / "scripts/local/queue.json"), help="JSON list of jobs")
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    global LOG_FILE
    LOG_FILE = Path(args.work_dir) / "runner.log"
    if sys.platform == "win32":
        # Keep Windows from sleeping while this process runs; released automatically on exit.
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    Plan(args.data_root, args.work_dir, args.epochs).run_queue(args.queue)


if __name__ == "__main__":
    main()
