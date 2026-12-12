#!/bin/bash
# FINAL evaluation on the official test split. Run this once, on the final models only, after every
# choice (criterion, weights, noise, epochs, checkpoint) has been made on validation.
#
#   CONFIRM_TEST=yes sbatch -p a100_short --export=ALL,CONFIRM_TEST=yes,PROJECT_DIR=$PWD,ENV_ACTIVATE="...",DATA_ROOT=... \
#       scripts/cluster/test_eval_langone.slurm <run_name> [<run_name> ...]
#   e.g. ... token-clip-corrfix_raw-n1.0_seed42 vicreg_raw-n1.0_seed42
#
# For each run: uses its final encoder checkpoint (highest ConvEncoder_<n>.pth), reuses the train
# embeddings already exported by train_eval_langone.slurm, exports the test split, fits the same probes on
# train (exact linear, 5-NN, plus the 1000-step linear probe) and scores them on test.
# Output: <results>/<run_name>/metrics_test.json. In that file the "val_*" keys hold the TEST scores,
# because evaluate.py names its held-out split "val".

#SBATCH --job-name=jepa-test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
[ "${CONFIRM_TEST:-}" = "yes" ] || { echo "Refusing to touch the test split without CONFIRM_TEST=yes (final models only)."; exit 1; }
[ $# -ge 1 ] || { echo "usage: sbatch $0 <run_name> [...]"; exit 1; }

PROJECT_DIR=${PROJECT_DIR:-$SLURM_SUBMIT_DIR}
ENV_ACTIVATE=${ENV_ACTIVATE:?set ENV_ACTIVATE}
export THE_WELL_DATA_DIR=${DATA_ROOT:?set DATA_ROOT to the folder that contains active_matter/}
export WANDB_MODE=offline HF_HUB_OFFLINE=1
ROOT=${WORK_ROOT:-$THE_WELL_DATA_DIR/../fall26}
export PROJECT_DIR ENV_ACTIVATE ROOT RUN_NAMES="$*"

echo "=== $(date) | job ${SLURM_JOB_ID:-local} | TEST evaluation of: $*"
/bin/bash <<'INNER'
set -euo pipefail
eval "$ENV_ACTIVATE"
cd "$PROJECT_DIR"
for NAME in $RUN_NAMES; do
  OUT=$ROOT/results/$NAME
  RUN_DIR=$(ls -d "$ROOT"/checkpoints/*-"${NAME}"_* 2>/dev/null | tail -1 || true)
  [ -n "$RUN_DIR" ] || { echo "skip $NAME: no checkpoint folder"; continue; }
  LAST=$(ls "$RUN_DIR"/ConvEncoder_*.pth | sed 's/.*ConvEncoder_\([0-9]*\)\.pth/\1/' | sort -n | tail -1)
  CKPT=$RUN_DIR/ConvEncoder_$LAST.pth
  mkdir -p "$OUT"
  echo "--- $NAME: $CKPT"
  SPLITS="test"; [ -f "$OUT/emb_train.npz" ] || SPLITS="train test"
  [ -f "$OUT/emb_test.npz" ] || python -u extract_embeddings.py --checkpoint "$CKPT" \
      --data-dir "$THE_WELL_DATA_DIR/active_matter" --output-prefix "$OUT/emb" --splits $SPLITS \
      --num-workers 6 --batch-size 16
  python evaluate.py --train "$OUT/emb_train.npz" --val "$OUT/emb_test.npz" \
      --probe both --exact-linear --diagnostics --output "$OUT/metrics_test.json" > "$OUT/evaluate_test_stdout.json"
  python -c '
import json, sys
d = json.load(open(sys.argv[1])); ex, kn = d["linear_probe_exact"], d["knn"]
print("TEST %s: score %.4f | linear exact %.4f (a %.3f z %.3f) | kNN %.4f (a %.3f z %.3f)" % (
    sys.argv[2], (ex["val_mse"] + kn["val_mse"]) / 2, ex["val_mse"], ex["val_alpha_mse"], ex["val_zeta_mse"],
    kn["val_mse"], kn["val_alpha_mse"], kn["val_zeta_mse"]))
' "$OUT/metrics_test.json" "$NAME"
done
INNER
echo "=== $(date) | finished"
