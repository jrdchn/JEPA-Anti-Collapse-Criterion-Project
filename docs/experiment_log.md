# Local experiment log, 4–8 December 2026

This log records the experiments run on Phuripong's PC: which anti-collapse criteria were trained, with what settings, what they scored, which runs are valid tests, and what the analysis found. It was written on the evening of 2026-12-06 and last updated on 2026-12-08, after the last queued run finished at 00:12. The section [Comparison with the baselines](#comparison-with-the-baselines) holds the analysis of all valid runs.

Raw files behind every number:

| What | Where |
|---|---|
| Settings of every run | [scripts/local/queue.json](../scripts/local/queue.json) and `CRITERIA` in [scripts/local/run_plan.py](../scripts/local/run_plan.py) |
| Scores of every run (snapshot) | [results/local_runs/](../results/local_runs/), one `metrics.json` per run and `summary.md` |
| Comparison of all valid runs with the baselines | [results/local_runs/comparison.json](../results/local_runs/comparison.json) and [figures/criteria_vs_baselines.png](figures/criteria_vs_baselines.png) |
| Final weights of every local run | [checkpoints_local/](../checkpoints_local/) |
| Embeddings of every local run (pooled features, train and validation) | [results/local_runs/](../results/local_runs/), `emb_train.npz` and `emb_val.npz` beside each `metrics.json` |
| Training and evaluation logs of every local run | [logs_local/](../logs_local/), `<run>.log` (training console output) and `<run>-eval.log` (embedding extraction and probes) |
| Mid-run checkpoints, per-term loss logs (wandb offline runs) | `D:\jepa_local\` on Phuripong's PC (`runs/`, `wandb/`); not in the repo |
| Scripts that produced the analysis numbers | [scripts/diagnostics/](../scripts/diagnostics/) |
| Who did what, including LLM use | [llm_usage_record.md](llm_usage_record.md) |

## Setup shared by all local runs

- **Model and config:** the provided `configs/train_activematter_fall26.yaml` with the provided ConvEncoder (2,056,304 parameters) and predictor, unchanged. Clips are 4 context frames and 4 target frames.
- **Budget:** 6 epochs, micro-batch 8 with gradient accumulation to 256, about 304 optimizer updates. Cosine learning rate from 1e-3, input noise std 1.0, weights `sim_coeff=2`, `std_coeff=40`, `cov_coeff=2`, `bcs_coeff=1` unless a criterion overrides them.
- **Data:** the official `train` and `valid` folders of `active_matter`. The loader yields 12,950 training clips and 1,776 validation clips. The test split was never downloaded to this PC.
- **Seeds:** seed 42 unless the run name says otherwise. The seed is in every run name and in the first line of every training log.
- **Hardware:** one RTX 4080 SUPER (16 GB). One run fills the card, so runs are sequential. No mixed precision.
- **Run names:** `<criterion>_<inputs>_seed<seed>`. `raw-n1.0` means raw inputs with noise std 1.0. Names starting with `team-` are the teammates' cluster checkpoints from [checkpoints/](../checkpoints/), evaluated here.

The clip counts differ from the 8,750 and 1,200 samples quoted in the brief by the same factor in both splits (74/50). With 8-frame clips at stride 1, an 81-step trajectory gives 74 clips. The files and splits are the official ones; only the number of windows per trajectory differs.

## Evaluation and selection score

Every checkpoint goes through the repository's own pipeline: `extract_embeddings.py` on the frozen encoder with clean inputs, then `evaluate.py` on the pooled features (128 per clip). Features and labels are z-scored with training-split statistics. All numbers are validation MSE on z-scored α and ζ; lower is better.

| Probe | Definition |
|---|---|
| Linear, 1000-step | `nn.Linear(128, 2)`, full-batch SGD, lr 0.01, 1000 steps. This is the team's original probe. |
| Linear, exact | The same single linear layer solved by least squares (`evaluate.py --exact-linear`). Added on 2026-12-05. |
| kNN | k = 5, Euclidean distance, uniform weights. |

**Selection score = mean of the exact linear probe and kNN.** Until 2026-12-05 it was the mean of the 1000-step probe and kNN. Phuripong changed it after the analysis in [Finding 1](#1-the-1000-step-probe-under-reads-some-runs) showed that the 1000-step probe had not converged for many runs. Every `metrics.json` holds both linear probes, and `summary.md` shows both scores. The brief asks for "a single linear layer" trained with MSE and does not fix how it is optimised, but the leaderboard protocol has not been announced, so both are kept.

## Criteria

Everything below the first four rows was added in this work. Every new behaviour is opt-in: without the listed overrides the code trains exactly as before.

| Criterion | What it is | Overrides on top of the config |
|---|---|---|
| `none` | Prediction loss only. | `train.std_coeff=0 train.cov_coeff=0` |
| `vicreg` | Provided default. Variance and covariance terms over the tokens of a micro-batch (8 clips × 196 positions). | none |
| `vicreg-corr` | Teammate's variant: features are z-scored before the covariance term. | `++train.zscore_for_cov=true` |
| `sigreg` | Provided SIGReg: Epps–Pulley test against N(0, 1) on 1024 random projections of each clip's flattened embedding. | `++model.loss=gaussian_matching` |
| `sigreg-fixed-bcs{1,10,100}` | SIGReg with fresh random directions at every step (see [Finding 6](#6-the-provided-sigreg-reuses-the-same-directions-at-every-step)), at three weights. | `++model.loss=gaussian_matching ++train.resample_slices=true train.bcs_coeff={1,10,100}` |
| `sigreg-tokens` | The same test on token embeddings (1,568 tokens × 128 dims per micro-batch), 256 fresh directions per step. | `++model.loss=sigreg_tokens train.bcs_coeff=1 ++train.token_slices=256` |
| `cross-corr` | Barlow Twins-style: the cross-correlation between standardised predicted and target token features is pushed to the identity. No separate MSE term. | `++model.loss=cross_correlation ++train.cc_offdiag_coeff=0.005` |
| `ema` | Targets come from a no-gradient EMA copy of the encoder; momentum rises linearly from 0.98 to 1.0. No explicit anti-collapse term. | `train.std_coeff=0 train.cov_coeff=0 ++train.ema_target=true ++train.ema_momentum=0.98 ++train.ema_momentum_end=1.0` |
| `coding-rate` | Subtracts 20 × R from the loss, with R = ½ logdet(I + (C/ε²)·Cov)/C on per-clip embeddings, ε² = 0.5. | `train.std_coeff=0 train.cov_coeff=0 ++train.coding_rate_coeff=20` |
| `clip-only` | Variance hinge (weight 40) and correlation penalty (weight 2) on per-clip embeddings, i.e. each embedding averaged over its positions first. No token-level terms. | `train.std_coeff=0 train.cov_coeff=0 ++train.clip_std_coeff=40 ++train.clip_cov_coeff=2` |
| `token-clip` | `vicreg-corr` plus the clip-level terms. | `++train.zscore_for_cov=true ++train.clip_std_coeff=40 ++train.clip_cov_coeff=2` |
| `clip-pred` | `clip-only` plus an MSE between the pooled prediction and the pooled target, weight 20. | `clip-only` overrides plus `++train.clip_sim_coeff=20` |
| `ema-clip` | `ema` plus the clip-level terms, applied to the online encoder's pooled context embedding. | `ema` overrides plus `++train.clip_std_coeff=40 ++train.clip_cov_coeff=2 ++train.clip_terms_on_context=true` |

The clip-level statistics use 256 clips: the 8 of the current micro-batch plus a queue of 248 detached embeddings from the preceding micro-batches. Two suffixes mark corrected versions of the clip-level criteria:

| Suffix | Added override | What it corrects |
|---|---|---|
| `-fixed` | `++train.clip_full_gradient=true` | Gives the clip-level terms their stated weight ([Finding 3](#3-two-implementation-flaws-in-the-clip-level-terms), first flaw). |
| `-corrfix` | `-fixed` plus `++train.clip_corr_through_std=true` | Also stops the correlation term from shrinking the features (second flaw). |

The weights of the new criteria were set once and not tuned. The reasons given at the time: 256 directions for `sigreg-tokens` is twice the feature dimension; 0.005 is the Barlow Twins default; the EMA momentum is lower than the usual 0.996 because there are only 304 updates; the coding-rate weight of 20 was chosen so its push on a feature at unit std matches VICReg's variance term; the clip-level weights copy the token-level ones; the `clip-pred` weight of 20 was a guess.

## Results

Final state of the queue, 2026-12-08 00:12. Score is the mean of the exact linear probe and kNN.

### Valid runs

| Run | Score | Linear exact | kNN | Linear 1000-step | Score with 1000-step probe |
|---|---|---|---|---|---|
| ema-clip-corrfix, seed 44 | 0.2043 | 0.1882 | 0.2205 | 0.2065 | 0.2135 |
| token-clip-corrfix, seed 42 | 0.2313 | 0.1785 | 0.2842 | 0.2057 | 0.2450 |
| ema-clip-corrfix, seed 42 | 0.2329 | 0.2063 | 0.2594 | 0.2348 | 0.2471 |
| token-clip-corrfix, seed 44 | 0.2607 | 0.2286 | 0.2928 | 0.2587 | 0.2758 |
| ema, seed 42 | 0.2614 | 0.2102 | 0.3126 | 0.3244 | 0.3185 |
| team-vicreg-corr (seed 42, cluster) | 0.2742 | 0.2364 | 0.3120 | 0.2767 | 0.2944 |
| team-vicreg (seed 42, cluster) | 0.2753 | 0.2163 | 0.3343 | 0.2815 | 0.3079 |
| vicreg, seed 42 (this PC) | 0.2772 | 0.2185 | 0.3358 | 0.2802 | 0.3080 |
| ema, seed 43 | 0.2793 | 0.2369 | 0.3218 | 0.3146 | 0.3182 |
| coding-rate-fixed | 0.2821 | 0.2509 | 0.3133 | 0.3026 | 0.3080 |
| token-clip-corrfix, seed 43 | 0.2829 | 0.2677 | 0.2982 | 0.3110 | 0.3046 |
| vicreg, seed 44 | 0.2910 | 0.2505 | 0.3314 | 0.3139 | 0.3227 |
| vicreg-corr, seed 44 | 0.2970 | 0.2479 | 0.3461 | 0.3411 | 0.3436 |
| ema, seed 44 | 0.2979 | 0.2215 | 0.3744 | 0.3393 | 0.3569 |
| untrained encoder (control) | 0.2984 | 0.2865 | 0.3102 | 0.3574 | 0.3338 |
| team-sigreg (seed 42, cluster) | 0.2987 | 0.2801 | 0.3173 | 0.3062 | 0.3117 |
| vicreg-corr, seed 43 | 0.2997 | 0.2566 | 0.3428 | 0.3100 | 0.3264 |
| vicreg, seed 43 | 0.3001 | 0.2441 | 0.3561 | 0.3043 | 0.3302 |
| ema-clip-corrfix, seed 43 | 0.3005 | 0.2775 | 0.3235 | 0.3469 | 0.3352 |
| sigreg-fixed-bcs1 | 0.3010 | 0.2880 | 0.3140 | 0.3108 | 0.3124 |
| sigreg, seed 43 | 0.3024 | 0.2995 | 0.3052 | 0.3237 | 0.3145 |
| no anti-collapse term, seed 43 | 0.3196 | 0.3258 | 0.3133 | 0.3502 | 0.3317 |
| sigreg-fixed-bcs10 | 0.3472 | 0.2225 | 0.4719 | 0.4374 | 0.4546 |
| clip-only-corrfix | 0.3509 | 0.3470 | 0.3549 | 0.4280 | 0.3914 |
| clip-pred-corrfix | 0.3510 | 0.3445 | 0.3574 | 0.4488 | 0.4031 |
| sigreg, seed 44 | 0.3534 | 0.3664 | 0.3404 | 0.3815 | 0.3610 |
| cross-corr | 0.3584 | 0.2551 | 0.4616 | 0.4637 | 0.4627 |
| team-no-anticollapse (seed 42, cluster) | 0.3845 | 0.3683 | 0.4006 | 0.4011 | 0.4009 |
| sigreg-tokens | 0.3860 | 0.2551 | 0.5170 | 0.5275 | 0.5222 |
| vicreg-corr, standardised inputs, noise 1.0 | 0.3991 | 0.3602 | 0.4381 | 0.4041 | 0.4211 |
| vicreg-corr, standardised inputs, noise 0.3 | 0.4223 | 0.3925 | 0.4520 | 0.4220 | 0.4370 |
| sigreg-fixed-bcs100 | 0.4960 | 0.4391 | 0.5529 | 0.6907 | 0.6218 |

The EMA runs with seed 42 also have the EMA target copy of the encoder evaluated (`..._convencoderema`): 0.2725 for `ema` and 0.2830 for `ema-clip-corrfix`. The online encoder is better in both. The teammates' checkpoints after epochs 2 and 4 are in `summary.md`.

Means over seeds, for the criteria that have more than one seed. The last column is the sample standard deviation.

| Criterion | Seed 42 | Seed 43 | Seed 44 | Mean | Std |
|---|---|---|---|---|---|
| ema-clip-corrfix | 0.2329 | 0.3005 | 0.2043 | 0.246 | 0.049 |
| token-clip-corrfix | 0.2313 | 0.2829 | 0.2607 | 0.258 | 0.026 |
| ema | 0.2614 | 0.2793 | 0.2979 | 0.280 | 0.018 |
| vicreg | 0.2772 (this PC; cluster 0.2753) | 0.3001 (this PC) | 0.2910 (this PC) | 0.289 | 0.012 |
| vicreg-corr | 0.2742 (cluster) | 0.2997 (this PC) | 0.2970 (this PC) | 0.290 | 0.014 |
| sigreg | 0.2987 (cluster) | 0.3024 (this PC) | 0.3534 (this PC) | 0.318 | 0.031 |
| no anti-collapse term | 0.3845 (cluster) | 0.3196 (this PC) | not run | 0.352 | 0.046 |

### Runs that were not fair tests

These runs trained with a flawed implementation of the clip-level terms. They stay in the results for the record and must not be reported as tests of the ideas.

| Run | Score | Flaw | Corrected by |
|---|---|---|---|
| clip-only | 0.5623 | Both flaws | clip-only-corrfix |
| token-clip | 0.3008 | Both flaws; effectively vicreg-corr with a negligible extra term | token-clip-corrfix |
| coding-rate | 0.3662 | First flaw (1/32 weight) | coding-rate-fixed |
| clip-only-fixed | 0.5059 | Second flaw | clip-only-corrfix |
| clip-pred | 0.5098 | Second flaw | clip-pred-corrfix |
| ema-clip | 0.3725 (EMA copy 0.4297) | Second flaw | ema-clip-corrfix |

### Runs that were started and dropped

| Run | What happened |
|---|---|
| vicreg-corr, standardised inputs, noise 0.0 | Stopped about 9 minutes in on 2026-12-04, when the plan changed to new criteria. |
| token-clip, seed 43 | Cancelled 16 minutes in on 2026-12-05, when Phuripong asked for the corrected criteria to run instead. |
| token-clip-fixed | Removed from the queue before it started, once the second flaw was found. |
| Seed 44 of vicreg-corr, ema and token-clip | Planned in the first seed stage, never started. |

### Seed runs of 6 and 7 December

Four seed runs were queued on 2026-12-06 at 20:31 to give three seeds for each of the three leading criteria.

| Run | Outcome |
|---|---|
| token-clip-corrfix, seed 43 | Finished 2026-12-06 22:46. |
| token-clip-corrfix, seed 44 | Finished 2026-12-07 03:37, with one interruption (below). |
| ema-clip-corrfix, seed 44 | Started 2026-12-07 04:07, finished 05:49. |
| ema, seed 44 | Finished 2026-12-07 07:29. |

- **Interruption of seed 44.** Phuripong stopped the runner on 2026-12-06 at 23:14, after the first of six epochs (checkpoint saved at 23:08). The runner was restarted at 01:21 and the run resumed at epoch 2. The checkpoint restores weights, accumulated gradients, optimizer, schedule and all random-number states. The queue of 248 past clips used by the clip-level terms is not saved, so it started empty and refilled over the first 31 micro-batches of epoch 2. This is the one known difference from an uninterrupted run.
- **Delay of the last two runs.** At 03:15 Phuripong asked for the runner to stop after seed 44, so the two remaining entries were taken out of the queue. At 04:07 Phuripong asked for the runner to be restarted; the entries were put back and both runs started from scratch.

- **Baseline seeds.** On 2026-12-07 at 10:14 Phuripong asked for extra seeds of the baselines, so that their spread can be compared with that of the new criteria. Queued in this order on this PC: vicreg seeds 43 and 44, vicreg-corr seed 44, sigreg seeds 43 and 44, none (no anti-collapse term) seed 43. Their seed 42 runs were trained on the cluster by teammates, so seed and machine are mixed in these comparisons. vicreg seed 43 finished at 12:21 (0.3001), vicreg seed 44 at 14:22 (0.2910) vicreg-corr seed 44 at 16:23 (0.2970) and sigreg seed 43 at 18:20 (0.3024); sigreg seed 44 finished at 20:13 (0.3534) and no-anti-collapse seed 43 at 22:14 (0.3196). A local vicreg seed 42 run was added at the end of the queue as a control and finished on 2026-12-08 at 00:12 with 0.2772. The teammates' seed 42 run on the cluster scored 0.2753, so the two machines agree to 0.002. The queue was then complete and the runner exited.

After any further run, copy `D:\jepa_local\summary.md` and the new `metrics.json` into [results/local_runs/](../results/local_runs/), extend the tables above, and rerun `scripts/diagnostics/compare_runs.py --json results/local_runs/comparison.json` and `plot_comparison.py` to refresh the comparison.

## Comparison with the baselines

Analysis of 2026-12-08, after the queue finished. It covers the 32 valid final checkpoints, which are the rows of the valid-runs table above. Everything here is for the 6-epoch budget and the validation split.

- **Script:** `scripts/diagnostics/compare_runs.py`. It recomputes both probes from the saved embeddings, so that the error of every validation clip is known, and checks that it reproduces each `metrics.json`.
- **Output:** [results/local_runs/comparison.json](../results/local_runs/comparison.json).
- **Figure:** [figures/criteria_vs_baselines.png](figures/criteria_vs_baselines.png), drawn by `scripts/diagnostics/plot_comparison.py`.

![Validation error of every valid criterion](figures/criteria_vs_baselines.png)

### What the validation split can resolve

- **The split holds 24 simulations.** The 1,776 validation clips are 74 overlapping windows from each of 24 simulations, which cover 16 of the 45 (α, ζ) pairs. The simulation is the independent unit, so every interval below resamples simulations and not clips.
- **A single run's score is known to about ±0.07.** Resampling the 24 simulations gives 95% intervals with half-widths of 0.045 to 0.113 over the 32 runs. For example, vicreg seed 42 scores 0.277 with an interval of 0.211 to 0.346.
- **Differences between criteria are better determined.** Two criteria are scored on the same simulations, so the interval of their difference is narrower than either score's interval.
- **Reference levels.** Predicting the training mean scores 0.815 (α 0.772, ζ 0.859). The untrained encoder scores 0.298.
- **The two machines agree.** vicreg seed 42 trained on this PC scores 0.2772; the teammates' cluster run of the same seed scores 0.2753. Median feature std is 0.130 against 0.128 and effective rank 36.2 against 36.1. The cluster seed-42 runs of sigreg, vicreg-corr and no-anti-collapse are therefore pooled with the local seeds below.

### Criterion means

Mean over seeds; the score column adds the sample standard deviation. α and ζ average both probes. The last column is the score with the 1000-step probe in place of the exact one.

| Criterion | Seeds | Score | Linear exact | kNN | α | ζ | Score, 1000-step probe |
|---|---|---|---|---|---|---|---|
| ema-clip-corrfix | 3 | 0.246 ± 0.049 | 0.224 | 0.268 | 0.074 | 0.418 | 0.265 |
| token-clip-corrfix | 3 | 0.258 ± 0.026 | 0.225 | 0.292 | 0.081 | 0.436 | 0.275 |
| ema | 3 | 0.280 ± 0.018 | 0.223 | 0.336 | 0.081 | 0.478 | 0.331 |
| coding-rate-fixed | 1 | 0.282 | 0.251 | 0.313 | 0.146 | 0.418 | 0.308 |
| **vicreg (baseline)** | 3 | 0.289 ± 0.012 | 0.238 | 0.341 | 0.093 | 0.486 | 0.320 |
| vicreg-corr | 3 | 0.290 ± 0.014 | 0.247 | 0.334 | 0.088 | 0.493 | 0.321 |
| untrained encoder | 1 | 0.298 | 0.287 | 0.310 | 0.103 | 0.493 | 0.334 |
| sigreg-fixed-bcs1 | 1 | 0.301 | 0.288 | 0.314 | 0.138 | 0.464 | 0.312 |
| **sigreg (baseline)** | 3 | 0.318 ± 0.031 | 0.315 | 0.321 | 0.147 | 0.489 | 0.329 |
| sigreg-fixed-bcs10 | 1 | 0.347 | 0.223 | 0.472 | 0.158 | 0.536 | 0.455 |
| clip-only-corrfix | 1 | 0.351 | 0.347 | 0.355 | 0.088 | 0.614 | 0.391 |
| clip-pred-corrfix | 1 | 0.351 | 0.344 | 0.357 | 0.102 | 0.600 | 0.403 |
| **no anti-collapse term (baseline)** | 2 | 0.352 ± 0.046 | 0.347 | 0.357 | 0.146 | 0.558 | 0.366 |
| cross-corr | 1 | 0.358 | 0.255 | 0.462 | 0.136 | 0.581 | 0.463 |
| sigreg-tokens | 1 | 0.386 | 0.255 | 0.517 | 0.178 | 0.594 | 0.522 |
| vicreg-corr, standardised inputs, noise 1.0 | 1 | 0.399 | 0.360 | 0.438 | 0.246 | 0.552 | 0.421 |
| vicreg-corr, standardised inputs, noise 0.3 | 1 | 0.422 | 0.392 | 0.452 | 0.152 | 0.693 | 0.437 |
| sigreg-fixed-bcs100 | 1 | 0.496 | 0.439 | 0.553 | 0.326 | 0.666 | 0.622 |

vicreg uses its three local seeds. vicreg-corr and sigreg use the cluster run for seed 42 and local runs for seeds 43 and 44. The no-anti-collapse baseline has the cluster seed 42 and the local seed 43.

### Differences from the baselines

Difference of seed means, criterion minus baseline; negative means the criterion is better. Two intervals are given because they answer different questions:

- **Over validation simulations:** would the difference hold on other simulations, for these particular trained models? It resamples the 24 simulations with the seeds fixed.
- **Over seeds:** would the difference hold if the criteria were trained again? It is a Welch interval on the per-seed scores.

| Criterion | Baseline | Difference | 95% over validation simulations | 95% over seeds | Seed pairs won |
|---|---|---|---|---|---|
| ema-clip-corrfix | vicreg | −0.044 | −0.080 to −0.015 | −0.158 to +0.071 | 6 of 9 |
| ema-clip-corrfix | sigreg | −0.072 | −0.101 to −0.044 | −0.173 to +0.029 | 8 of 9 |
| ema-clip-corrfix | none | −0.106 | −0.147 to −0.068 | −0.264 to +0.052 | 6 of 6 |
| token-clip-corrfix | vicreg | −0.031 | −0.065 to +0.001 | −0.086 to +0.024 | 8 of 9 |
| token-clip-corrfix | sigreg | −0.060 | −0.093 to −0.030 | −0.125 to +0.005 | 9 of 9 |
| token-clip-corrfix | none | −0.094 | −0.140 to −0.056 | −0.322 to +0.135 | 6 of 6 |
| ema | vicreg | −0.010 | −0.038 to +0.018 | −0.047 to +0.027 | 6 of 9 |
| ema | sigreg | −0.039 | −0.086 to +0.012 | −0.101 to +0.024 | 9 of 9 |
| ema | none | −0.072 | −0.128 to −0.017 | −0.361 to +0.216 | 6 of 6 |
| vicreg-corr | vicreg | +0.001 | −0.009 to +0.013 | −0.029 to +0.030 | 5 of 9 |
| vicreg | sigreg | −0.029 | −0.063 to +0.010 | −0.095 to +0.038 | 8 of 9 |
| vicreg | none | −0.063 | −0.106 to −0.020 | −0.413 to +0.288 | 6 of 6 |
| sigreg | none | −0.034 | −0.058 to −0.011 | −0.236 to +0.168 | 5 of 6 |

"Seed pairs won" counts, over every pairing of a criterion's seed with a baseline's seed, how often the criterion scored lower.

- **Nothing is established across seeds.** Every seed interval includes zero, even vicreg against no anti-collapse term. Three seeds per criterion (two for the no-anti-collapse baseline) cannot do better: the smallest one-sided p-value a rank test can give with three seeds on each side is 0.05.
- **For the models as trained, ema-clip-corrfix beats all three baselines.** Its validation intervals against vicreg, sigreg and none all exclude zero.
- **token-clip-corrfix beats sigreg and none; against vicreg it is borderline** (−0.065 to +0.001). It is the more consistent of the two across seeds: at each of the three seeds it scores below the vicreg run of the same seed, by 0.046, 0.017 and 0.030. ema-clip-corrfix does so by 0.044 and 0.087 at seeds 42 and 44 and ties at seed 43 (+0.000).
- **The two clip-level criteria cannot be ranked against each other.** Their means differ by 0.012, less than either standard deviation.
- **ema and vicreg-corr are not distinguishable from vicreg.**
- **The lead of the clip-level criteria does not depend on the probe.** With the 1000-step probe they score 0.265 and 0.275 against 0.320 for vicreg. ema does depend on it: 0.280 with the exact probe, 0.331 with the 1000-step probe, behind vicreg.

### Where each baseline fails

The untrained encoder is the reference: one random initialisation (seed 42), no training.

| Criterion | Score | Difference from untrained | 95% over validation simulations | Seeds better than untrained |
|---|---|---|---|---|
| ema-clip-corrfix | 0.246 | −0.052 | −0.088 to −0.021 | 2 of 3 |
| token-clip-corrfix | 0.258 | −0.040 | −0.084 to −0.002 | 3 of 3 |
| ema | 0.280 | −0.019 | −0.059 to +0.022 | 3 of 3 |
| vicreg | 0.289 | −0.009 | −0.041 to +0.022 | 2 of 3 |
| vicreg-corr | 0.290 | −0.008 | −0.038 to +0.020 | 2 of 3 |
| sigreg | 0.318 | +0.020 | −0.004 to +0.044 | 0 of 3 |
| none | 0.352 | +0.054 | +0.023 to +0.087 | 0 of 2 |

- **No anti-collapse term: the features shrink a thousandfold and the score gets worse than no training.** Median feature std is 4.2e-5 and 4.8e-5, against 0.048 for the untrained encoder. In the local seed-43 run the prediction error falls from 0.37 to 2.6e-6. The probes standardise each feature, so they still read something from what is left (0.320 and 0.385), but less than from the random encoder. The cluster run gets worse with training: 0.358, 0.373 and 0.385 after epochs 2, 4 and 6.
- **SIGReg at the provided weight fails the same way.** Median feature std is 6.5e-5 to 7.1e-5 in all three seeds. In both local runs the SIGReg term sits at 0.4087 from the first quarter of training to the end, and the prediction error falls to 3e-6 and 6e-6. No seed beats the untrained encoder. [Finding 6](#6-the-provided-sigreg-reuses-the-same-directions-at-every-step) describes the fixed projection directions; fresh directions at the same weight (sigreg-fixed-bcs1) give the same shrink, 6.7e-5.
- **VICReg prevents the shrink but gains almost nothing over the untrained encoder.** Feature std stays at 0.13 to 0.15, but the score is 0.009 better than untrained with an interval of −0.041 to +0.022. The two probes move in opposite directions: the linear probe improves (0.238 against 0.287) and kNN gets worse (0.341 against 0.310). In the three local runs the variance term is met (about 0.01) and the prediction error ends at 1.68 to 1.75, where 2.0 would mean unrelated prediction and target at unit variance.

### Where the clip-level criteria gain

- **In kNN, not in the linear probe.** The exact linear probe gives 0.224, 0.225, 0.223 and 0.238 for ema-clip-corrfix, token-clip-corrfix, ema and vicreg. Those gaps are smaller than the seed standard deviations (0.013 to 0.047). kNN gives 0.268, 0.292, 0.336 and 0.341.
- **In ζ more than α.** α error is 0.074 to 0.093 for the same four criteria; ζ error is 0.418, 0.436, 0.478 and 0.486.
- **Only on the low-ζ simulations.** Score by ζ range, averaged over seeds:

| Criterion | ζ ≤ 7 (10 simulations) | ζ 9 to 13 (9 simulations) | ζ ≥ 15 (5 simulations) |
|---|---|---|---|
| ema-clip-corrfix | 0.239 | 0.144 | 0.443 |
| token-clip-corrfix | 0.244 | 0.154 | 0.474 |
| ema | 0.362 | 0.134 | 0.377 |
| vicreg | 0.341 | 0.140 | 0.455 |
| vicreg-corr | 0.338 | 0.134 | 0.476 |
| sigreg | 0.318 | 0.180 | 0.568 |
| none | 0.341 | 0.192 | 0.661 |
| untrained encoder | 0.331 | 0.151 | 0.497 |

The ten low-ζ simulations account for −0.043 of ema-clip-corrfix's −0.044 difference from vicreg, and for more than all of token-clip-corrfix's (−0.041 of −0.031; it is slightly worse than vicreg elsewhere). ema shows the opposite pattern: better than vicreg at high ζ, worse at low ζ. The five simulations with ζ ≥ 15 are the worst region for every criterion and carry about a third of vicreg's total error. The per-simulation table is in the script's output.

### Collapse metrics do not rank the runs

Spearman rank correlation with the score over the 32 valid checkpoints:

| Metric | ρ | p |
|---|---|---|
| Median feature std | −0.23 | 0.21 |
| Effective rank (as in `metrics.json`) | +0.01 | 0.95 |
| Effective rank of the feature correlation matrix | −0.05 | 0.79 |
| Share of variance in the top direction | +0.04 | 0.82 |

- **Effective rank does not see the shrink.** The shrunken sigreg and no-anti-collapse runs have the highest effective rank of all valid runs on raw inputs, 58 to 65, against 36 to 38 for vicreg and 38 to 46 for the clip-level criteria. Effective rank ignores overall scale; feature std is the metric that shows this failure.
- **Feature std does not see the opposite failure.** sigreg-fixed-bcs10, sigreg-tokens and cross-corr keep a feature std of 0.02 to 0.09 but have an effective rank of 5 to 12, with 58% to 90% of the variance in one direction. Their exact linear probe is good (0.223 to 0.255) and their kNN is poor (0.462 to 0.517, against 0.310 for the untrained encoder).
- **The two probes agree only moderately** across runs (ρ = 0.44), which is why the score uses both.

### What this supports

- **Supported:** at this budget, the provided SIGReg and the no-anti-collapse baseline end with features about a thousand times smaller than at initialisation and score worse than an untrained encoder; VICReg avoids that but is not measurably better than the untrained encoder; the trained ema-clip-corrfix and token-clip-corrfix models are better than the baseline models on this validation split, through kNN and the low-ζ simulations.
- **Not supported:** that either clip-level criterion beats VICReg in general (seed intervals include zero); any ranking between the two; anything about the test split, which has not been used; anything about longer training.
- **Still open:** [Finding 5](#5-prediction-is-not-being-learned-in-the-leading-runs) holds for ema-clip-corrfix seed 44 as well (prediction error 0.37 → 0.34), so the gain does not come from learning to predict.

## Findings

### 1. The 1000-step probe under-reads some runs

The 1000-step probe behaves like least squares in which each direction of the feature correlation matrix is learned by the fraction 1 − (1 − 0.01·λ)^1000, where λ is that direction's eigenvalue. This formula reproduces every official linear number to within 0.006. Directions with λ below about 0.1 are barely learned.

Many runs that scored poorly hold the information in such low-variance directions. Solving the same layer exactly shows it:

| Run | Linear 1000-step | Linear exact |
|---|---|---|
| ema | 0.324 | 0.210 |
| sigreg-fixed-bcs10 | 0.437 | 0.223 |
| cross-corr | 0.464 | 0.255 |
| sigreg-tokens | 0.528 | 0.255 |
| team-vicreg | 0.282 | 0.216 |
| team-vicreg-corr | 0.277 | 0.236 |

Script: `scripts/diagnostics/embed_analysis.py`.

### 2. kNN is governed by the dominant feature direction

The 128 pooled features are highly correlated, so one direction dominates Euclidean distances. α lies along that direction even in the untrained encoder, which is why the untrained encoder already reaches a kNN error of 0.310; ζ lies in weaker directions. Two post-hoc checks on saved embeddings (not used for any reported score):

- Whitening all 128 directions before kNN makes it much worse (0.84 to 1.08).
- Equalising only the top 24 to 32 directions is the best case (0.288 for team-vicreg-corr).

Scripts: `whiten_check.py`, `topk_balance.py`, `knn_why.py`.

### 3. Two implementation flaws in the clip-level terms

Both flaws were in code written during this work, and both were found from the training logs: the clip-level variance term never moved.

**First flaw: the terms had 1/32 of their stated weight.** Only the 8 fresh rows of the 256-row statistic carry gradient, and each micro-batch loss is divided by the 32 accumulation steps. A unit check gives an accumulated-to-full-batch gradient ratio of 0.0312 without the fix and 1.0000 with `clip_full_gradient`, which multiplies the gradient (not the value) by 32. Script: `clip_fix_unit.py`.

**Second flaw: the correlation term shrank the features.** The term divided each feature by its standard deviation but excluded that standard deviation from the gradient. The gradient then saw a covariance penalty, which falls when the features shrink. Measured with the real loss code on saved features of the untrained encoder, as the derivative of each weighted term with respect to the log of the feature scale:

| Term | Push on feature scale |
|---|---|
| Variance term, weight 40 | 1.2 toward growing |
| Correlation term, weight 2, as first coded | 349 toward shrinking |
| Correlation term with `clip_corr_through_std` | 0.002 |

The fix lets the gradient pass through the normaliser and lowers the floor inside it from 1e-4 to 1e-8, because clip-level variances are themselves about 1e-5 to 1e-3. Scripts: `radial_pull.py`, `corr_fix_unit.py`.

The committed token-level `zscore_for_cov` option uses the same detached normaliser ([physics_jepa/model.py](../physics_jepa/model.py), in `vicreg_loss`). Token-level spread is near 1 there, so its variance term is far stronger than at clip level. That balance has not been measured.

### 4. Seed noise is as large as the gaps between criteria

Each of the three leading criteria has three seeds, and so do the vicreg and vicreg-corr baselines.

- **ema-clip-corrfix** scores 0.2329, 0.3005 and 0.2043: a range of 0.096 and a sample standard deviation of 0.049. The loss curves of seeds 42 and 43 are almost identical all the same.
- **token-clip-corrfix** spans 0.052 (standard deviation 0.026) and **ema** spans 0.037 (0.018).
- **vicreg** spans 0.023 (0.012) over its three local seeds and **vicreg-corr** spans 0.026 (0.014). Seed 42 is the best seed of both. That is the seed and not the machine: the local vicreg seed 42 run scores 0.2772, against 0.2753 for the cluster run of the same seed.
- **sigreg** spans 0.055 (0.031) and the two **no-anti-collapse** runs differ by 0.065.

The seed means are 0.246 (ema-clip-corrfix), 0.258 (token-clip-corrfix), 0.280 (ema), 0.289 (vicreg) and 0.290 (vicreg-corr). The differences between neighbouring means are smaller than the standard deviations, so three seeds do not establish a ranking. A single seed must not be quoted as a criterion's result: of these fifteen runs, the best and the worst are both ema-clip-corrfix. The intervals are in [Differences from the baselines](#differences-from-the-baselines).

### 5. Prediction is not being learned in the leading runs

In these runs the prediction error ends at about the level an uninformative prediction would give, that is, near the variance of the target.

| Run | Prediction error, start → end | What the logs show |
|---|---|---|
| ema-clip-corrfix (seeds 42 and 43; seed 44 ends at 0.34) | 0.36 → 0.35 | Predictor output becomes nearly constant (token std 0.17 → 0.04). The error equals the target's variance (std 0.59, squared 0.348). |
| token-clip-corrfix | 0.36 → 0.67 | Error rises as the features grow; roughly the sum of prediction and target variances. |
| coding-rate-fixed | 0.36 → 6.3 | Features grow without bound on the token scale; error grows with them. |
| vicreg-corr, seed 43 | ends near 1.7 | 2.0 would mean unrelated prediction and target at unit variance. |
| ema | 0.36 → 0.034 | The only run with a clearly informative prediction (target variance about 0.055). |

The gain of the `-corrfix` runs therefore comes from the clip-level correlation term, which falls steadily during training, and not from prediction. The clip-level variance term itself stays almost flat in every run (for example 0.481 → 0.478 in ema-clip-corrfix); the correction stopped the collapse of clip-level spread but did not make it rise. Script: `wandb_terms.py`.

### 6. The provided SIGReg reuses the same directions at every step

`vicreg_loss_bcs` builds a new `BCS` object on every call, so its step counter, which seeds the random projections, is always 0. Every training step therefore tests the same 1024 directions. `train.resample_slices=true` keeps one `BCS` object so the directions change. With fresh directions and weight 1 the result is close to the original (0.3010 against 0.2987): the SIGReg term stays near its collapsed value while the prediction error falls to about 6e-6. Weight 10 escapes that but puts most variance in one direction; weight 100 overwhelms prediction. Script: `sigreg_projections.py`.

### 7. Smaller observations

- **Standardising input channels hurt.** vicreg-corr on standardised inputs scores 0.399 (noise 1.0) and 0.422 (noise 0.3) against 0.274 on raw inputs, so all later runs use raw inputs. The channel statistics were computed from the training split only (`scripts/compute_channel_stats.py`).
- **Clip-level terms alone do not work.** clip-only-corrfix (0.351) is worse than the untrained encoder (0.298). The terms help only together with token-level terms or an EMA target.
- **The clip-level prediction term added nothing.** clip-pred-corrfix and clip-only-corrfix score the same.
- **cross-corr** matches predictions to targets feature by feature (on-diagonal correlation about 0.94) but leaves features correlated with each other.
- **vicreg-corr's variance term is met mostly within clips.** Token std is about 1 while clip-level std is about 0.13.

## Incidents

| When | What happened | Effect |
|---|---|---|
| 2026-12-04 23:11 | A runner hand-over failed to stop the old runner (`taskkill` was not on the inherited PATH), so two copies of the sigreg-fixed-bcs10 job shared the GPU for about 6 minutes until the old one was killed by hand. | The surviving run was slowed, not altered. Later hand-overs call system tools by full path and verify the kill. |
| 2026-12-05 | The first-epoch reading of clip-only-fixed was reported as "the fix stopped the shrinking". By the end of the run the features had shrunk as before. | Corrected the next day; this led to the second flaw being found. |

## Compute accounting

| Item | GPU-hours |
|---|---|
| Evaluating the teammates' checkpoints and the untrained control | 1.0 |
| Input-standardisation runs (2 runs, plus 9 minutes of a dropped one) | 4.5 |
| Queue runs from 2026-12-04 21:04 to 2026-12-06 12:09: training | 36.9 |
| Same period: extraction and probes | 2.2 |
| Short smoke tests before launching new criteria | about 0.4 |
| token-clip-corrfix seeds 43 and 44, 2026-12-06 20:31 to 2026-12-07 03:37, with evaluation | 5.0 |
| ema-clip-corrfix seed 44 and ema seed 44, 2026-12-07 04:07 to 07:29, with evaluation | 3.4 |
| vicreg seeds 43 and 44, 2026-12-07 10:14 to 14:22, with evaluation | 4.1 |
| vicreg-corr seed 44, 2026-12-07 14:22 to 16:23, with evaluation | 2.0 |
| sigreg seed 43, 2026-12-07 16:23 to 18:20, with evaluation | 1.9 |
| sigreg seed 44, no-anti-collapse seed 43 and vicreg seed 42, 2026-12-07 18:20 to 2026-12-08 00:12, with evaluation | 5.9 |
| **Total to 2026-12-08 00:12** | **about 67.4** |

- One 6-epoch run takes about 2 hours (about 1 h 20 min with an EMA target, which needs no backward pass through the target). Evaluation takes about 6 minutes per checkpoint.
- Peak GPU memory is about 15 GB of 16 GB as reported by `nvidia-smi`, of which about 1 GB is desktop use.
- All training is in 32-bit floats. Weights & Biases ran in offline mode; the offline run folders are in `D:\jepa_local\wandb`.

## Reproducing a run

The runner trains, extracts and evaluates every entry of the queue, skips what is finished, and resumes interrupted training from the last epoch checkpoint:

```bash
python scripts/local/run_plan.py --data-root C:/jepa_local/data --work-dir D:/jepa_local \
    --queue scripts/local/queue.json
```

A single run without the runner, here ema-clip-corrfix with seed 42 (the first line of each training log holds the exact command that was used):

```bash
python -u -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml \
    train.num_epochs=6 train.run_name=ema-clip-corrfix_raw-n1.0_seed42 ++seed=42 train.noise_std=1.0 \
    train.std_coeff=0 train.cov_coeff=0 ++train.ema_target=true \
    ++train.ema_momentum=0.98 ++train.ema_momentum_end=1.0 \
    ++train.clip_std_coeff=40 ++train.clip_cov_coeff=2 ++train.clip_full_gradient=true \
    ++train.clip_terms_on_context=true ++train.clip_corr_through_std=true
```

Then steps 2 and 3 of the [README](../README.md), with `--exact-linear` added to `evaluate.py`.

## Open issues

- **Seeds.** ema-clip-corrfix, token-clip-corrfix, ema and vicreg have three local seeds each. vicreg-corr and sigreg have three, with seed 42 from the cluster. The no-anti-collapse baseline has two (cluster seed 42, local seed 43). Three seeds do not separate the leading criteria from vicreg; see [Differences from the baselines](#differences-from-the-baselines).
- **Validation size.** The validation split holds 24 simulations covering 16 of the 45 parameter pairs, so a single run's score is uncertain by about ±0.07.
- **Untrained reference.** The untrained encoder has been evaluated for one initialisation only (seed 42).
- **Prediction.** See Finding 5. The brief requires the model to remain a JEPA. The leading runs keep the predictor, the target and the prediction loss, but the prediction loss contributes little or nothing to them.
- **Where the regulariser acts in ema-clip.** The brief's formula applies the anti-collapse term to target embeddings, predictions, or both. With an EMA target the target carries no gradient, so ema-clip applies the term to the online encoder's context embedding instead. The report should say so.
- **Probe protocol.** The leaderboard details are not announced. Both linear probes are stored for every run.
- **Where things are.** The code, results and final weights of the local runs are on the branch `bill` (weights in [checkpoints_local/](../checkpoints_local/), embeddings in [results/local_runs/](../results/local_runs/), training and evaluation logs in [logs_local/](../logs_local/)). The weights after epochs 2 and 4, the training-state files and the wandb offline runs are only on `D:\jepa_local`.
- **External ideas to cite.** The new criteria draw on VICReg, Barlow Twins, SIGReg/LeJEPA (all in the brief's reading list), EMA target encoders (BYOL, I-JEPA), the coding-rate objective (MCR²) and a memory queue of past embeddings (MoCo). The arXiv entries of the four that are not in the brief were looked up on 2026-12-07 (title, authors and date only): BYOL 2006.07733, I-JEPA 2301.08243, MCR² 2006.08558, MoCo 1911.05722. What this log attributes to those papers, such as the Barlow Twins weight of 0.005 and the usual EMA momentum of 0.996, has not been checked against their text. Check each reference before citing it.
