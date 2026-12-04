#!/bin/bash
#SBATCH --job-name=jepa-linear-probe
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/jc7644/physical-representation-learning/jepa-linear-probe-%j.log

set -eo pipefail

source /scratch/jc7644/jepa-miniforge/etc/profile.d/conda.sh
conda activate /scratch/jc7644/jepa-jupyter-env
cd /scratch/jc7644/physical-representation-learning

checkpoints=/scratch/jc7644/fall26/checkpoints
results="embeddings/linear-probe-${SLURM_JOB_ID:?Submit this script with sbatch}"

python -c 'import torch; print("GPU:", torch.cuda.get_device_name(0))'

run_probe() {
    local method="$1"
    local run_dir="$2"
    local prefix="$results/$method"

    echo "Evaluating $method"
    python -u extract_embeddings.py \
        --checkpoint "$checkpoints/$run_dir/ConvEncoder_5.pth" \
        --data-dir /scratch/jc7644/data/active_matter \
        --output-prefix "$prefix"

    python -u evaluate.py \
        --train "${prefix}_train.npz" \
        --val "${prefix}_val.npz" \
        --output "${prefix}_metrics.json"
}

run_probe vicreg active_matter-4frames-cnn-jepa-vicreg-6ep-seed42_2026-11-30_19-17-29
run_probe no-anticollapse active_matter-4frames-cnn-jepa-no-anticollapse-6ep-seed42_2026-12-01_02-56-03

echo "Saved both linear probe results in $results"
