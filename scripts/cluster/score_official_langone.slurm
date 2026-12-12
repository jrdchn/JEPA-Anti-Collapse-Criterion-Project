#!/bin/bash
# Score finished runs with the course's official score.py. No training: for each run it extracts test
# embeddings if missing (encoder forward pass only), packs train/val/test into one .npz, and runs
# score.py on VAL. Test MSE is printed only when CONFIRM_TEST=yes, and only for the runs in TEST_RUNS.
#
#   sbatch -p a100_short --export=ALL,PROJECT_DIR=$PWD,ENV_ACTIVATE="source /gpfs/scratch/$USER/miniforge3/bin/activate /gpfs/scratch/$USER/envs/jepa",DATA_ROOT=/gpfs/scratch/$USER/data scripts/cluster/score_official_langone.slurm
#   (optional) RUNS_GLOB="*seed4[234]" to limit which results/ folders are scored.
#   Final, once:  CONFIRM_TEST=yes TEST_RUNS="<name1> <name2> <name3>" sbatch ... (same command)
#
# Needs score.py and scripts/make_score_npz.py in PROJECT_DIR.

#SBATCH --job-name=jepa-score
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
PROJECT_DIR=${PROJECT_DIR:-$SLURM_SUBMIT_DIR}
ENV_ACTIVATE=${ENV_ACTIVATE:?set ENV_ACTIVATE}
export THE_WELL_DATA_DIR=${DATA_ROOT:?set DATA_ROOT to the folder that contains active_matter/}
export HF_HUB_OFFLINE=1 WANDB_MODE=offline
ROOT=${WORK_ROOT:-$THE_WELL_DATA_DIR/../fall26}
RUNS_GLOB=${RUNS_GLOB:-*}
CONFIRM_TEST=${CONFIRM_TEST:-no}
TEST_RUNS=${TEST_RUNS:-}

eval "$ENV_ACTIVATE"
cd "$PROJECT_DIR"
mkdir -p logs "$ROOT/official"
TABLE=$ROOT/official/val_scores.txt
: > "$TABLE"

for OUT in "$ROOT"/results/$RUNS_GLOB; do
  NAME=$(basename "$OUT")
  case "$NAME" in *_ep*) continue ;; esac            # only final checkpoints
  [ -f "$OUT/emb_train.npz" ] && [ -f "$OUT/emb_val.npz" ] || { echo "skip $NAME: no train/val embeddings"; continue; }
  CKPT=$(ls -v "$ROOT"/checkpoints/*-"$NAME"_*/ConvEncoder_*.pth 2>/dev/null | tail -1 || true)
  if [ ! -f "$OUT/emb_test.npz" ]; then
    [ -n "$CKPT" ] || { echo "skip $NAME: no checkpoint"; continue; }
    echo "--- extract test for $NAME from $CKPT"
    python -u extract_embeddings.py --checkpoint "$CKPT" --data-dir "$THE_WELL_DATA_DIR/active_matter" \
      --output-prefix "$OUT/emb" --splits test --num-workers 6 --batch-size 16
  fi
  python scripts/make_score_npz.py "$OUT/emb" "$ROOT/official/$NAME.npz" > /dev/null
  echo "--- score (val) $NAME"
  python score.py --data "$THE_WELL_DATA_DIR/active_matter" "$ROOT/official/$NAME.npz" | tail -1 | tee -a "$TABLE"
done

echo; echo "=== validation scores (official score.py) ==="; cat "$TABLE"

if [ "$CONFIRM_TEST" = yes ] && [ -n "$TEST_RUNS" ]; then
  FILES=""; for N in $TEST_RUNS; do FILES="$FILES $ROOT/official/$N.npz"; done
  echo; echo "=== TEST (final numbers, run once) ==="
  python score.py --test --data "$THE_WELL_DATA_DIR/active_matter" $FILES | tee "$ROOT/official/test_scores.txt"
fi
