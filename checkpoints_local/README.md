# Weights of the local runs

Final weights of every run trained on Phuripong's PC between 4 and 8 December 2026, plus the untrained control. Settings, scores and validity of each run are in [docs/experiment_log.md](../docs/experiment_log.md).

Each folder is named `active_matter-4frames-cnn-jepa-<run name>_<start time>` and holds:

| File | Contents |
|---|---|
| `ConvEncoder_5.pth` | Encoder after the sixth and last epoch (epochs are numbered from 0). This is the checkpoint that was evaluated. |
| `ConvPredictor_5.pth` | Predictor after the last epoch. |
| `ConvEncoderEMA_5.pth` | Only in runs with an EMA target (`ema`, `ema-clip`, `ema-clip-corrfix`): the EMA copy of the encoder. |
| `config.yaml` | The full configuration the run was trained with. |

`untrained-raw-seed42` holds the randomly initialised encoder (`ConvEncoder_0.pth`, seed 42) used as the untrained control.

- **Six runs are not fair tests** and are kept only for the record: `clip-only`, `token-clip`, `coding-rate`, `clip-only-fixed`, `clip-pred` and `ema-clip`. See "Runs that were not fair tests" in the experiment log.
- **Not included:** the weights after epochs 2 and 4 and the training-state files used to resume a run. They remain in `D:\jepa_local\runs` on the PC (about 2.4 GB).
- **Kept apart from `checkpoints/`** because the runner and several diagnostic scripts treat every folder there as a teammate's cluster checkpoint.

To evaluate one of these, follow steps 2 and 3 of the [README](../README.md) with the encoder file as the checkpoint, and add `--exact-linear` to `evaluate.py`.
