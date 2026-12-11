# Diagnostic scripts

One-off scripts written during the local experiments of 4–8 December 2026. They produced the numbers quoted in [docs/experiment_log.md](../../docs/experiment_log.md). They only read results, with two exceptions: `refresh_summary.py` adds the exact linear probe to existing `metrics.json` files, and the two smoke tests train for a few dozen micro-batches into a separate `smoke` folder.

## Running them

Run from the repository root with the project environment active:

```bash
python scripts/diagnostics/embed_analysis.py
```

Two environment variables set where the scripts look. The defaults are the paths on the PC the experiments ran on.

| Variable | Default | Meaning |
|---|---|---|
| `JEPA_WORK_DIR` | `D:/jepa_local` | Work folder of `scripts/local/run_plan.py`. Saved embeddings are in `results/<run>/emb_train.npz` and `emb_val.npz` under it. |
| `THE_WELL_DATA_DIR` | `C:/jepa_local/data` | Parent folder of `active_matter`. |

The scripts that read saved embeddings need those embeddings (about 16 MB per run). The repo holds a copy of them in `results/local_runs/<run>/`, beside each `metrics.json`; the scripts read them from the work folder, in `results/<run>/` under `JEPA_WORK_DIR`. The lists of run names inside `whiten_check.py` and `topk_balance.py` are fixed; edit them to analyse other runs.

## Analysis of saved embeddings (CPU)

| Script | Question it answers | Arguments |
|---|---|---|
| `embed_analysis.py` | For each run: the exact least-squares linear probe, the eigenvalue spectrum of the feature correlation matrix, and how much feature variance lies between parameter classes. Source of Finding 1. | none |
| `compare_runs.py` | How does every valid run compare with the baselines? Recomputes both probes per validation clip, then prints per-run scores with intervals from resampling the 24 validation simulations, seed means, differences from each baseline, collapse metrics and per-simulation errors. Source of the "Comparison with the baselines" section. | `[--json out.json] [--bootstrap 10000]` |
| `plot_comparison.py` | Draws `docs/figures/criteria_vs_baselines.png` from the JSON written by `compare_runs.py`. | `[comparison.json] [out.png]` |
| `whiten_check.py` | How would both probes score if the pooled features were fully whitened? Post-hoc, not the official evaluation. | none |
| `topk_balance.py` | The same with only the top-k directions kept and equalised. | none |
| `knn_why.py` | Why kNN still works on embeddings whose scale has collapsed. Reads the teammates' exports under `Embeddings/`. | `<embeddings_root>` |
| `radial_pull.py` | Which way each clip-level term pushes the overall feature scale, with the loss code as first written. Source of Finding 3. | run names |
| `radial_pull_fixed.py` | The same for a correlation term whose normaliser is not detached, at two floor values. | run names |

## Reading the training logs

| Script | What it prints | Arguments |
|---|---|---|
| `wandb_terms.py` | Per-term loss histories of each run from the offline Weights & Biases files: first, quartile and last values for training, every epoch for validation. | `<wandb_dir> [name filter ...]`, for example `D:\jepa_local\wandb\wandb ema-clip` |
| `wandb_series.py` | The full logged series of chosen keys for one run. | `<wandb_dir> <exact run name> <key ...>` |

Training values are averages over the 100 micro-batches before each log point, except the first point of an epoch, which is a single micro-batch.

## Checks of the loss code (CPU, no data needed unless noted)

| Script | What it checks |
|---|---|
| `clip_fix_unit.py` | With `clip_full_gradient`, the gradient accumulated over 32 micro-batches equals the full-batch gradient; without it, it is 32 times smaller. Values are unchanged. Also exercises the context mode and the clip-level prediction term. |
| `corr_fix_unit.py` | `clip_corr_through_std`: unchanged behaviour when off, no push on feature scale when on, correct accumulated gradient, finite losses on every code path the queued runs use. Reads two saved embeddings. |
| `new_criteria_unit.py` | Token-level SIGReg, cross-correlation, coding rate and the EMA update: values on collapsed and healthy inputs, gradients, queue behaviour. |
| `coding_rate_check.py` | Values of the coding-rate term on simple inputs. |

## Probes of trained checkpoints (GPU or CPU; most need the dataset)

| Script | Question it answers | Arguments |
|---|---|---|
| `collapse_probe.py` | Is the variance VICReg sees coming from differences between clips or between spatial positions? Synthetic inputs, no dataset. | `<repo_root>` |
| `noise_share.py` | How much of each encoder's feature variance is driven by the injected input noise? Synthetic clips. | `<repo_root> [channel stds] [channel means]` |
| `real_noise_share.py` | The same on real validation clips. | `<repo_root> <active_matter_dir>` |
| `sigreg_projections.py` | What the fixed SIGReg projections of the provided code constrain. Source of Finding 6. | `<repo_root> <active_matter_dir>` |
| `dead_check.py` | Whether a collapsed run's encoder gives constant output, and why. | `<run_dir> <active_matter_dir>` |
| `val_loss.py` | Recomputes the JEPA validation loss of each shared checkpoint. | `<repo_root> <active_matter_dir>` |

The results of these six scripts are not recorded in the experiment log; rerun them to get the numbers.

## Helpers for the local runner

| Script | Purpose |
|---|---|
| `queue_dry.py` | Lists the jobs the runner would run, in order, without training. |
| `refresh_summary.py` | Adds the exact linear probe to every saved result and rewrites `summary.md`; asserts the earlier numbers are unchanged. |
| `seed_choice_check.py` | Checks which criteria the automatic seed stage would pick. |
| `smoke_new.py`, `smoke_fixed.py` | Short GPU tests of new criteria before a queue is launched: a few dozen micro-batches, then validation. `smoke_fixed.py` reads the overrides from `queue.json`. Arguments: `<repo_root>`, followed by criterion names for `smoke_fixed.py`. |
| `bench_step.py`, `bench_modes.py`, `loader_speed.py` | Timing of one training step, of speed settings and of the data loader on this machine. Used for the first runtime estimate. |
