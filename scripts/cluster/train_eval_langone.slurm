#!/bin/bash
# Train one configuration, then extract pooled embeddings and evaluate it with the same protocol as
# scripts/local/run_plan.py (evaluate.py --probe both --exact-linear --diagnostics).
#
#   sbatch --export=ALL,PROJECT_DIR=$PWD scripts/cluster/train_eval.slurm <criterion_name> <seed> [hydra overrides...]
#   e.g. sbatch --export=ALL,PROJECT_DIR=$PWD scripts/cluster/train_eval.slurm token-clip-corrfix-std10 42 \
#          ++train.zscore_for_cov=true ++train.clip_std_coeff=10 ++train.clip_cov_coeff=2 \
#          ++train.clip_full_gradient=true ++train.clip_corr_through_std=true
#
# Default: 6 epochs, evaluate the final checkpoint.
# Longer runs: EPOCHS=30 EVAL_EPOCHS="1 5 13 29" sbatch --time=24:00:00 ... and give the criterion a
#   distinct name (e.g. token-clip-corrfix-30ep) so it never shares a resume file with a 6-epoch run.
#   EVAL_EPOCHS are 0-based checkpoint indices (saved every 2 epochs: 1, 3, ..., EPOCHS-1).
#   The final checkpoint's results go to results/<run_name>, others to results/<run_name>_ep<index+1>.
#
# Input noise: NOISE=0.3 sbatch ... (default 1.0, as in the course config); it is part of the run name.
# Run name follows run_plan.py: <criterion>_raw-n<noise>_seed<seed>.
# Resumable: requeue/resubmit continues training from the last epoch and skips finished steps.

#SBATCH --job-name=jepa-sweep
# Langone version: pass the account and GPU partition on the command line, e.g.
#   sbatch -A <account> -p <gpu_partition> --export=ALL,PROJECT_DIR=$PWD,ENV_ACTIVATE="source ~/envs/dlproj/bin/activate",DATA_ROOT=/path/to/scratch/data scripts/cluster/train_eval_langone.slurm ...
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

CRITERION=${1:?usage: sbatch $0 <criterion_name> <seed> [overrides...]}
SEED=${2:?seed missing}
shift 2
CRIT_OVERRIDES="$*"
EPOCHS=${EPOCHS:-6}
NOISE=${NOISE:-1.0}
LAST=$((EPOCHS - 1))
EVAL_EPOCHS=${EVAL_EPOCHS:-$LAST}
NAME="${CRITERION}_raw-n${NOISE}_seed${SEED}"

PROJECT_DIR=${PROJECT_DIR:-$SLURM_SUBMIT_DIR}
ENV_ACTIVATE=${ENV_ACTIVATE:?set ENV_ACTIVATE, e.g. "source ~/envs/dlproj/bin/activate"}
export THE_WELL_DATA_DIR=${DATA_ROOT:?set DATA_ROOT to the folder that contains active_matter/}
export WANDB_MODE=offline
export HF_HUB_OFFLINE=1

ROOT=${WORK_ROOT:-$THE_WELL_DATA_DIR/../fall26}
RUNS=$ROOT/checkpoints
OUT=$ROOT/results/$NAME
mkdir -p "$ROOT/logs" "$ROOT/resume" "$RUNS" "$OUT"

echo "=== $(date) | job ${SLURM_JOB_ID:-local} | restart ${SLURM_RESTART_COUNT:-0} | $(hostname)"
echo "run: $NAME | epochs $EPOCHS | evaluate checkpoint indices: $EVAL_EPOCHS"
echo "criterion overrides: $CRIT_OVERRIDES"
echo "$CRIT_OVERRIDES" > "$OUT/overrides.txt"

# Everything below runs inside the container. Variables of this script are passed in the environment.
export NOISE NAME SEED EPOCHS LAST EVAL_EPOCHS CRIT_OVERRIDES ROOT RUNS OUT PROJECT_DIR ENV_ACTIVATE
mkdir -p "$PROJECT_DIR/logs"
/bin/bash <<'INNER'
set -euo pipefail
eval "$ENV_ACTIVATE"
python -c 'import torch; print("torch", torch.__version__, "GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")'
cd "$PROJECT_DIR"
final() { ls -d "$RUNS"/*-"${NAME}"_*/ConvEncoder_"$LAST".pth 2>/dev/null | tail -1; }

if [ -z "$(final)" ]; then
  echo '--- train'
  python -u -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml \
    train.num_epochs="$EPOCHS" train.run_name="$NAME" out_path="$RUNS" ++seed="$SEED" train.noise_std="$NOISE" \
    ++train.resume_checkpoint="$ROOT/resume/$NAME.pt" $CRIT_OVERRIDES
fi
[ -n "$(final)" ] || { echo 'no final checkpoint'; exit 1; }
RUN_DIR=$(dirname "$(final)")
echo "run dir: $RUN_DIR"

for E in $EVAL_EPOCHS; do
  CKPT=$RUN_DIR/ConvEncoder_$E.pth
  [ -f "$CKPT" ] || { echo "skip index $E: no $CKPT"; continue; }
  if [ "$E" -eq "$LAST" ]; then OUTE=$OUT; else OUTE=${OUT}_ep$((E + 1)); fi
  mkdir -p "$OUTE"
  if [ ! -f "$OUTE/emb_val.npz" ]; then
    echo "--- extract $CKPT"
    python -u extract_embeddings.py --checkpoint "$CKPT" --data-dir "$THE_WELL_DATA_DIR/active_matter" \
      --output-prefix "$OUTE/emb" --num-workers 6 --batch-size 16
  fi
  echo "--- evaluate $OUTE"
  python evaluate.py --train "$OUTE/emb_train.npz" --val "$OUTE/emb_val.npz" \
    --probe both --exact-linear --diagnostics --output "$OUTE/metrics.json" > "$OUTE/evaluate_stdout.json"
done
INNER

for M in "$OUT"/metrics.json "$OUT"_ep*/metrics.json; do
  [ -f "$M" ] || continue
  python3 -c '
import json, os, sys
d = json.load(open(sys.argv[1])); ex, kn = d["linear_probe_exact"], d["knn"]
name = os.path.basename(os.path.dirname(sys.argv[1]))
print("=== %s: score %.4f | linear exact %.4f (a %.3f z %.3f) | kNN %.4f (a %.3f z %.3f)" % (
    name, (ex["val_mse"] + kn["val_mse"]) / 2, ex["val_mse"], ex["val_alpha_mse"], ex["val_zeta_mse"],
    kn["val_mse"], kn["val_alpha_mse"], kn["val_zeta_mse"]))
' "$M"
done
echo "=== $(date) | finished"
