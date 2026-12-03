# JEPA Anti-Collapse Criterion Project

This team project builds on [Representation Learning for Spatiotemporal Physical Systems](https://arxiv.org/abs/2603.13227). We train JEPAs on The Well's active-matter simulations and evaluate how well the frozen encoders preserve information about the simulator parameters α (active dipole strength) and ζ (alignment strength).

## Active-matter workflow

Run these commands from the repo root with the project Python environment active. Use a GPU job on NYU Open OnDemand Burst for training and feature extraction. The probe evaluation runs on CPU, either on the cluster or locally with the exported files.

### 1. Train or restore a baseline

Set `THE_WELL_DATA_DIR` to the parent directory of `active_matter`. The loader reads the official splits under `active_matter/data/`. If your copy of the Fall 2026 YAML is at the repo root, copy it into `configs/` so Hydra can find the shared dataset and model configs beside it.

```bash
export THE_WELL_DATA_DIR="/scratch/$USER/data"
export WANDB_MODE=offline
if [ ! -f configs/train_activematter_fall26.yaml ]; then
    cp train_activematter_fall26.yaml configs/
fi

python -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml \
  train.num_epochs=6 train.run_name=vicreg-6ep-seed42 \
  "++train.resume_checkpoint=/scratch/$USER/fall26/checkpoints/vicreg-6ep-seed42.pt"
```

Use the same architecture, six-epoch budget, and seed (42) across baselines. Give each run a distinct `train.run_name` and resume checkpoint path.

| Baseline | Loss overrides |
|---|---|
| VICReg | Use the Fall 2026 YAML defaults. |
| SIGReg | Add `++model.loss=gaussian_matching`. |
| No anti-collapse | Add `train.std_coeff=0 train.cov_coeff=0`. |

Rerun the same training command to resume after the last completed epoch. For evaluation, use the final `ConvEncoder_5.pth` and the `config.yaml` in its run directory. The filenames count from zero, so `_5` is epoch six. Teammates can share those two files together and start at step 2. The full resume checkpoint is for continuing training.

### 2. Extract features with the frozen encoder

`extract_embeddings.py` reconstructs the encoder from the config beside the checkpoint. It runs clean context clips from the official train and validation splits through the frozen encoder and saves full feature grids, paired α and ζ labels, clip IDs, and checkpoint metadata. Use a separate prefix for each encoder.

```bash
checkpoint=/path/to/vicreg-run/ConvEncoder_5.pth

python -u extract_embeddings.py \
  --checkpoint "$checkpoint" \
  --data-dir "$THE_WELL_DATA_DIR/active_matter" \
  --output-prefix embeddings/full-grid/vicreg
```

This creates `vicreg_train.npz` and `vicreg_val.npz`. Full grids can be large, so scoring them on the cluster avoids a local transfer. Both readouts below reuse the same export.

### 3. Score the probes and diagnose collapse

`evaluate.py` fits a fresh single linear layer and/or a 5-neighbor kNN regressor on the training embeddings. It computes feature and label scaling from training data and reuses those statistics on validation. The probes predict continuous α and ζ values and report MSE for each parameter on the normalized label scale. Lower MSE indicates better parameter recovery.

- `--features pooled` averages each feature map over its spatial positions.
- `--features flattened` keeps every feature value and its position in one vector per clip.
- `--probe both` reports both probes. Use `linear` or `knn` to run one.
- `--diagnostics` adds median feature standard deviation, centered effective rank, and median Euclidean distance between validation clips before feature scaling. A small spread indicates nearly constant features. Effective rank describes how broadly their remaining variation is distributed. The report also includes distance divided by the square root of the feature count for comparing different readout widths.

```bash
for readout in pooled flattened; do
    python -u evaluate.py \
      --train embeddings/full-grid/vicreg_train.npz \
      --val embeddings/full-grid/vicreg_val.npz \
      --features "$readout" --probe both --diagnostics \
      --output "embeddings/full-grid/vicreg_${readout}_metrics.json"
done
```

Use the last linear-probe history entry and the single kNN result in each JSON report. Compare baselines using the same clips, readout, and probe settings. Use validation for development and reserve the official test split for the final comparison. For older exports that already contain two-dimensional feature vectors, omit `--features` to use them as saved.

## Upstream repository instructions

This is the official code repository for the paper [Representation Learning for Spatiotemporal Physical Systems](https://arxiv.org/abs/2603.13227).

## Installation

**Requirements:** Python 3.10+, PyTorch 2.0+ with CUDA.

Clone the repository and install dependencies:

```bash
git clone https://github.com/your-org/physics_jepa_public
cd physics_jepa_public
pip install torch torchvision einops omegaconf wandb tqdm h5py psutil scikit-learn timm the-well
pip install -e .
```

### Environment setup

Edit `scripts/env_setup.sh` to activate your virtual environment and set the path to [The Well](https://github.com/PolymathicAI/the_well) datasets. This file is sourced automatically by all scripts. The `THE_WELL_DATA_DIR` variable is required by all training and finetuning scripts that use The Well data.

## Training

### 1. JEPA pretraining

Pretrain a convolutional JEPA encoder on a physics dataset using the scripts in `scripts/<dataset>/`:

| Dataset | Script |
|---|---|
| Shear flow | `scripts/shear_flow/run_train_jepa.sh` |
| Rayleigh-Bénard | `scripts/rayleigh_benard/run_train_jepa.sh` |
| Active matter | `scripts/active_matter/run_train_jepa.sh` |

Config fields `out_path` and `cache_path` control where checkpoints and dataset caches are written. Key training hyperparameters (learning rate, number of epochs, noise level, etc.) are set in the `train:` block of the corresponding config. Config fields can be overridden from the command line by passing `key=value` arguments to the script, e.g.:

```bash
scripts/shear_flow/run_train_jepa.sh train.num_epochs=10 train.lr=5e-4
```

### 2. VideoMAE finetuning (baseline)

Fine-tune a pretrained [VideoMAE](https://github.com/MCG-NJU/VideoMAE) backbone for physical parameter estimation. Set the `CHECKPOINT_PATH` environment variable to the pretrained VideoMAE checkpoint and run the appropriate script:

| Dataset | Script |
|---|---|
| Shear flow | `scripts/shear_flow/run_finetune_videomae.sh` |
| Rayleigh-Bénard | `scripts/rayleigh_benard/run_finetune_videomae.sh` |
| Active matter | `scripts/active_matter/run_finetune_videomae.sh` |

### 3. JEPA finetuning (parameter estimation)

Fine-tune a pretrained JEPA encoder for physical parameter estimation. Set `CHECKPOINT_PATH` to a saved encoder checkpoint and run the appropriate script:

| Dataset | Script |
|---|---|
| Shear flow | `scripts/shear_flow/run_finetune_jepa.sh` |
| Rayleigh-Bénard | `scripts/rayleigh_benard/run_finetune_jepa.sh` |
| Active matter | `scripts/active_matter/run_finetune_jepa.sh` |

The same configs used for pretraining are reused here; the `ft:` block controls finetuning hyperparameters. A multi-GPU variant is available at `scripts/shear_flow/run_finetune_jepa_ddp.sh`.

## Baselines

### 4. DISCO finetuning

[DISCO](https://arxiv.org/abs/2401.09246) is a latent-space parameter estimation baseline. It operates on precomputed DISCO latent representations rather than raw data. Pass the path to a directory of DISCO inference outputs as the first argument:

```bash
scripts/run_finetune_disco.sh /path/to/disco_inference_shear_flow
```

The data directory name must match one of the dataset keys in `physics_jepa/baselines/disco.py` (e.g. `disco_inference_shear_flow`, `disco_inference_rayleigh_benard`, `disco_inference_active_matter`).

### 5. MPP finetuning

Fine-tune a pretrained [MPP](https://github.com/PolymathicAI/multiple_physics_pretraining) (Multiple Physics Pretraining) model for physical parameter estimation. Pass the dataset name and path to a pretrained MPP checkpoint:

```bash
scripts/run_mpp_param_estimation.sh shear_flow /path/to/MPP_AViT_Ti
```

`--dataset_name` should match the corresponding dataset directory name in `THE_WELL_DATA_DIR`. The checkpoint save directory can be controlled via the `CHECKPOINT_DIR` environment variable (defaults to `./checkpoints`).
