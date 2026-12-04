#!/bin/bash
#SBATCH --job-name=jepa
#SBATCH --partition=c12m85-a1
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=jepa-%x-%j.log

set -e
set -o pipefail

case "${1:-}" in
    vicreg)
        loss_overrides=()
        ;;
    sigreg)
        loss_overrides=('++model.loss=gaussian_matching')
        ;;
    no-anticollapse)
        loss_overrides=('train.std_coeff=0' 'train.cov_coeff=0')
        ;;
    *)
        printf 'Usage: sbatch %s {vicreg|sigreg|no-anticollapse}\n' "$0" >&2
        exit 2
        ;;
esac

source /scratch/jc7644/jepa-miniforge/etc/profile.d/conda.sh
conda activate /scratch/jc7644/jepa-jupyter-env
cd /scratch/jc7644/physical-representation-learning

export THE_WELL_DATA_DIR=/scratch/jc7644/data
export WANDB_MODE=offline

run_name="$1-6ep-seed42"
checkpoint="/scratch/jc7644/fall26/checkpoints/${run_name}.pt"

exec python -u -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml \
    train.num_epochs=6 "train.run_name=${run_name}" \
    "++train.resume_checkpoint=${checkpoint}" "${loss_overrides[@]}"
