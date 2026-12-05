#!/bin/bash
# Probe several epochs of one training run with the team's extract_embeddings.py + evaluate.py.
#
#   sbatch scripts/active_matter/sbatch_eval_checkpoints.slurm <run_dir_glob> [epochs...]
#   e.g. sbatch ... '*sigreg-baseline-seed42_*' 1 5 13 29
#
# For each epoch: export pooled embeddings (train + val, clean inputs), then fit the
# linear probe + 5-NN regressor and compute collapse diagnostics. Test split is not touched.
# Output: /scratch/$USER/fall26/eval/<run_name>/epoch<E>_{train,val}.npz and epoch<E>_pooled_metrics.json

#SBATCH --job-name=jepa-eval
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/%u/fall26/logs/%x_%j.out

set -euo pipefail

RUN_GLOB=${1:?usage: sbatch $0 '<run_dir_glob>' [epochs...]}
shift
EPOCHS=${*:-"1 5 13 29"}

PROJECT_DIR=${PROJECT_DIR:-$SLURM_SUBMIT_DIR}
OVERLAY=${OVERLAY:-/scratch/$USER/overlay-25GB-500K.ext3}
SIF=${SIF:-/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif}
DATA_DIR=${DATA_DIR:-/scratch/$USER/data/active_matter}

RUN_DIR=$(ls -d /scratch/$USER/fall26/checkpoints/$RUN_GLOB | head -1)
[ -d "$RUN_DIR" ] || { echo "no run dir matches $RUN_GLOB"; exit 1; }
OUT_DIR=/scratch/$USER/fall26/eval/$(basename "$RUN_DIR")
mkdir -p "$OUT_DIR"

echo "=== $(date) | job ${SLURM_JOB_ID:-local} | restart ${SLURM_RESTART_COUNT:-0}"
echo "run dir: $RUN_DIR"
echo "epochs:  $EPOCHS"
echo "output:  $OUT_DIR"

singularity exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c "
  set -euo pipefail
  source /ext3/env.sh
  cd $PROJECT_DIR
  python -c 'import torch; print(\"GPU:\", torch.cuda.get_device_name(0))'
  for E in $EPOCHS; do
    CKPT=$RUN_DIR/ConvEncoder_\$E.pth
    [ -f \$CKPT ] || { echo \"skip epoch \$E: no \$CKPT\"; continue; }
    PREFIX=$OUT_DIR/epoch\$E
    if [ ! -f \${PREFIX}_val.npz ]; then      # resumable: skip exports that already finished
      python -u extract_embeddings.py --checkpoint \$CKPT --data-dir $DATA_DIR --output-prefix \$PREFIX
    fi
    python -u evaluate.py --train \${PREFIX}_train.npz --val \${PREFIX}_val.npz \
        --probe both --diagnostics --output \${PREFIX}_pooled_metrics.json
  done
"

echo "=== $(date) | finished; summary:"
for f in "$OUT_DIR"/epoch*_pooled_metrics.json; do
  python3 - "$f" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
lp, kn, dg = d["linear_probe"][-1], d["knn"], d["diagnostics"]
print(f"{sys.argv[1].split('/')[-1]:32s} linear {lp['val_mse']:.3f} (a {lp['val_alpha_mse']:.3f}, z {lp['val_zeta_mse']:.3f}) | "
      f"kNN {kn['val_mse']:.3f} | median std {dg['median_feature_std']:.2e} | eff.rank {dg['centered_effective_rank']:.1f}")
EOF
done
