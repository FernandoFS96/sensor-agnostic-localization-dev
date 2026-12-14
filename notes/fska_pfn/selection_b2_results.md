# Does target-dependent selection among calibration fixes help on tone B2? (4–5 December 2026)

This milestone follows [pilot_b2_results.md](pilot_b2_results.md). It asks whether letting each target choose among the calibration fixes improves tone B2 localization enough to justify full-budget training.

All runs:
- use validation deployments only (400 deployments × 6 transits × 3 evaluation draws = 7,200 targets per condition)
- score every model on identical targets, donors and windows; `paired_transits.py` verified this before any comparison
- report intervals from 2,000 deployment resamples, which cover deployment variation only

The test split was not used. The code is uncommitted on top of `1a5692f`. Outputs are under `output/fska_pfn/b2_v2_selection`. The pilot outputs and `paper_followup/make_figures.py` were left untouched.

## Decision

**No arm merits a second training seed.** None of the results justifies a 320k campaign for a selective calibration attention.

- **The uniform control nearly matches every attention arm.** It averages the learned values of all valid keys, the same for every target. It comes within 0.06 m of the best attention arm at nominal: 3.13 m against 3.07–3.09 m, or 2%. Under ±1 m depth drift no arm with working selection is better than it.
- **Gaps of this size occur without any difference in mechanism.** FSKA's weights are indistinguishable from uniform, and flattening them changes its predictions by at most 0.01 m. Yet FSKA and the uniform control still differ by −0.03 m at nominal and −0.09 m at h1. That is the size of the arm differences seen here, so they cannot be credited to selection.
- **The fully trained softmax does not rely on choosing individual fixes.** Forcing its fix weights to be uniform costs +0.04 m at nominal and gains 0.05 m under drift.
- **Rescaling FSKA was not an improvement.** fska_scaled changed the weights, and its predictions now depend on them. It does not localize better than softmax (−0.00 m nominal). It is worse under drift than the uniform control and the original fska, and its ellipses are wider.

## Setup

- **Recipe:** the archived tone B2 recipe with the pilot's shortened schedule: 100 epochs × 400 = **40,000 updates**, batch 48, 4,000 warm-up updates, cosine to zero, training seed 0. Each arm got one setting; there was no tuning.
- **Arms:** softmax, stationary_rff and fska are the pilot's checkpoints, reused because their settings match. uniform, paired_offset and fska_scaled were trained in this milestone.
- **Matching:**
  - The new blocks copy the softmax blocks' value (and, for spectral arms, query and key) initialization from the same seed.
  - They leave the global random state unchanged, so data order, context dropout and every shared tensor are identical across arms. This is tested.
  - Spectral arms use fixed evaluation draws (seed 173, saved in the checkpoint).
- **fska_scaled** uses `ELU(sqrt(32) · f) + 1`, with the multiplier applied before the ELU. With m = 32, one key's weight can be up to 2e ≈ 5.4 times another's; for the original fska the limit is 1.40.
- **uniform** computes `out_proj(mean of v_proj(keys) over the valid keys, deployment token included)` as a residual. It has no queries or keys, and its output is the same for every target in a deployment.

| arm | parameters (attention blocks) | best epoch | trainer val MAE | wall | peak GPU |
|---|---|---|---|---|---|
| softmax | 2.57 M (0.59 M) | 100 | 3.151 m | 68 min | 1.76 GiB |
| stationary_rff | 3.21 M (1.23 M) | 100 | 3.209 m | 76 min | 1.85 GiB |
| fska | 3.21 M (1.23 M) | 99 | 3.174 m | 76 min | 1.90 GiB |
| uniform | 2.27 M (0.30 M) | 100 | 3.259 m | 74 min | 1.73 GiB |
| paired_offset | 3.21 M (1.23 M) | 99 | 3.222 m | 83 min | 1.86 GiB |
| fska_scaled | 3.21 M (1.23 M) | 100 | 3.201 m | 83 min | 1.90 GiB |

Wall times are not timings. Each set of three arms trained together on the RTX 5080, and the new arms also shared the GPU with the intervention evaluations for about 40 minutes.

## 1. Interventions on trained models

Each intervention rewrites the trained attention weights at evaluation time, separately for every query, head and block. The learned values, output maps, residuals and masks are unchanged.
- **fix_uniform** keeps the deployment-token weight and spreads the remaining mass uniformly over the valid fixes.
- **all_uniform** gives every valid key, the deployment token included, the same weight.

With no valid fix, both leave the weights as they are. With one valid fix, fix_uniform leaves them as they are. These measure how sensitive each trained model is to its weights, not what a model trained without selection could do; the uniform arm in section 3 answers that.

**All four blocks together.** MAE_h in metres; Δ is the paired difference from the same model's trained weights.

| model | weights | nominal | Δ nominal | h1 | Δ h1 | Δ(h1 − d0) | cov90 nominal | NLL_h nominal |
|---|---|---|---|---|---|---|---|---|
| softmax 320k | trained | 1.30 | | 3.59 | | (+2.29) | 0.966 | 2.16 |
| | fix_uniform | 1.34 | +0.04 [+0.04, +0.05] | 3.54 | −0.05 [−0.07, −0.03] | −0.09 [−0.11, −0.07] | 0.962 | 2.23 |
| | all_uniform | 5.84 | +4.54 [+4.14, +5.01] | 6.84 | +3.24 [+2.81, +3.71] | −1.33 | 0.234 | 16.18 |
| softmax 40k | trained | 3.08 | | 4.72 | | (+1.63) | 0.924 | 4.26 |
| | fix_uniform | 3.79 | +0.71 [+0.60, +0.82] | 5.19 | +0.47 [+0.35, +0.60] | −0.23 [−0.30, −0.15] | 0.860 | 4.79 |
| | all_uniform | 6.61 | +3.54 [+3.30, +3.78] | 7.36 | +2.65 [+2.34, +2.95] | −0.87 | 0.465 | 7.92 |
| fska 40k | fix_uniform / all_uniform | 3.11 / 3.11 | +0.00 / +0.01 | 4.66 / 4.67 | +0.00 / +0.01 | −0.00 / −0.01 | 0.908 / 0.907 | 4.31 / 4.31 |
| stationary_rff 40k | fix_uniform / all_uniform | 3.17 / 3.27 | +0.04 / +0.13 | 4.73 / 4.78 | +0.01 / +0.07 | −0.02 / −0.06 | 0.907 / 0.885 | 4.32 / 4.40 |
| paired_offset 40k | fix_uniform / all_uniform | 3.12 / 3.32 | +0.03 / +0.23 | 4.73 / 4.82 | +0.01 / +0.10 | −0.02 / −0.13 | 0.918 / 0.889 | 4.28 / 4.41 |
| fska_scaled 40k | fix_uniform / all_uniform | 3.10 / 3.29 | +0.03 / +0.21 | 4.77 / 4.85 | −0.00 / +0.08 | −0.03 / −0.14 | 0.914 / 0.886 | 4.26 / 4.40 |

d0 matches nominal for every variant, within 0.03 m. Intervals for the last four rows are in `analysis/interv_<arm>.md`; every fix_uniform interval there lies within ±0.05 m.

**One block at a time.** Δ MAE_h in metres, nominal / h1.

| model | weights | block 1 | block 2 | block 5 | block 6 |
|---|---|---|---|---|---|
| softmax 320k | fix_uniform | +0.01 / −0.01 | +0.03 / −0.05 | +0.02 / −0.01 | +0.01 / +0.00 |
| softmax 320k | all_uniform | +2.83 / +1.41 | +1.41 / +0.71 | +0.34 / +0.25 | +0.80 / +0.17 |
| softmax 40k | fix_uniform | +0.13 / +0.08 | +0.37 / +0.23 | +0.09 / +0.04 | +0.25 / +0.18 |
| softmax 40k | all_uniform | +0.28 / +0.14 | +2.21 / +1.50 | +0.13 / +0.09 | +0.58 / +0.38 |
| fska 40k | either | ≤ 0.01 everywhere | | | |

**What the softmax relies on.**
- **320k model:** it depends on how much weight each block puts on the deployment token relative to the fixes, not on which fixes it picks. The most sensitive block is block 1, whose query is the learned readout before any target record. Its weights are therefore identical for every target point (verified: target-specific spread exactly 0), so this dependence is not target-dependent selection either.
- **40k model:** it is more sensitive to its fix weights, mostly in block 2. Section 3 shows that a model trained without any selection nevertheless reaches nearly the same error.

## 2. Where the selection is

These measures come from `scratch/fska_pfn/attn_selectivity.py`, run on eval draw 0 with nominal donors and 10 fixes. Each cell lists blocks 1 / 2 / 5 / 6.
- **w_dep:** the deployment-token weight (uniform gives 0.091).
- **Fix entropy:** normalized entropy of the conditional fix weights p_j = A_j / (1 − A_0), where 1 means uniform.
- **TV shared:** the total-variation distance from uniform of the transit-mean p. This is the selection shared by all targets, which see the same calibration pass.
- **Target share:** the fraction of p's squared deviation from uniform that varies across the transit's target points. This is the target-specific part.

| model | w_dep | fix entropy | TV shared | target share |
|---|---|---|---|---|
| softmax 320k | .147 / .140 / .648 / .115 | .92 / .93 / .94 / .71 | .22 / .20 / .17 / .42 | 0 / .05 / .17 / .05 |
| softmax 40k | .065 / .188 / .622 / .128 | .90 / .90 / .93 / .88 | .24 / .24 / .18 / .26 | 0 / .05 / .19 / .10 |
| stationary_rff | .064 / .089 / .128 / .078 | ≥ .997 | .030 / .043 / .028 / .035 | 0 / .01 / .05 / .12 |
| paired_offset | .065 / .090 / .120 / .072 | ≥ .996 | .032 / .047 / .030 / .039 | 0 / .008 / .010 / .005 |
| fska | .084 / .092 / .093 / .086 | ≥ .9998 | .010 / .007 / .005 / .006 | 0 / 0 / 0 / 0 |
| fska_scaled | .060 / .088 / .112 / .071 | ≥ .995 | .045 / .048 / .024 / .037 | 0 / .002 / .003 / .001 |
| uniform | .091 everywhere | 1 | 0 | 0 |

- **Softmax's selection is mostly shared.** It reweights which fixes of the pass matter, not which fix matters for this target: at most 19% of the deviation varies across targets, and 78–91% of target points share the transit's top fix.
- **The kernel arms stay close to uniform over fixes.** Their fix entropy is ≥ 0.995, and almost none of their small deviation is target-specific.
- **Rescaling FSKA moved its weights four to seven times further from uniform.** The deployment-token weight now varies by block, from 0.06 to 0.11, but there is still no target-specific selection.

## 3. Matched 40k arms

Values are MAE_h in metres. Brackets give paired differences, negative meaning the arm is better.

| arm | nominal | d0 | h1 | empty | Δ nominal vs softmax | Δ h1 vs softmax | Δ(h1 − d0) vs softmax | Δ nominal vs uniform | Δ h1 vs uniform | Δ(h1 − d0) vs uniform |
|---|---|---|---|---|---|---|---|---|---|---|
| softmax | 3.08 | 3.09 | 4.72 | 15.66 | ref | ref | ref (+1.63) | −0.06 [−0.11, −0.00] | −0.03 [−0.11, +0.05] | +0.01 [−0.06, +0.09] |
| stationary_rff | 3.13 | 3.13 | 4.72 | 15.12 | +0.06 [+0.01, +0.10] | +0.00 [−0.07, +0.08] | −0.04 [−0.11, +0.04] | −0.00 [−0.04, +0.04] | −0.03 [−0.09, +0.03] | −0.02 [−0.09, +0.04] |
| fska | 3.11 | 3.10 | 4.66 | 14.95 | +0.03 [−0.02, +0.08] | −0.05 [−0.13, +0.02] | −0.06 [−0.13, +0.01] | −0.03 [−0.07, +0.02] | −0.09 [−0.16, −0.02] | −0.05 [−0.12, +0.03] |
| uniform | 3.13 | 3.13 | 4.75 | 15.33 | +0.06 [+0.00, +0.11] | +0.03 [−0.05, +0.11] | −0.01 [−0.09, +0.06] | ref | ref | ref (+1.61) |
| paired_offset | 3.09 | 3.09 | 4.72 | 15.41 | +0.01 [−0.04, +0.06] | +0.01 [−0.07, +0.08] | +0.00 [−0.08, +0.08] | −0.05 [−0.09, −0.00] | −0.03 [−0.10, +0.06] | +0.02 [−0.06, +0.09] |
| fska_scaled | 3.07 | 3.08 | 4.78 | 15.66 | −0.00 [−0.06, +0.06] | +0.06 [−0.02, +0.14] | +0.07 [−0.01, +0.15] | −0.06 [−0.10, −0.02] | +0.03 [−0.04, +0.10] | +0.09 [+0.02, +0.16] |
| softmax 320k (reference) | 1.30 | 1.30 | 3.59 | 5.88 | | | (+2.29) | | | |

Uncertainty for the same arms:

| arm | cov90 nominal / h1 | NLL_h nominal / h1 | Δ NLL_h nominal vs softmax | 90% area nominal | Δ area vs softmax |
|---|---|---|---|---|---|
| softmax | 0.924 / 0.629 | 4.26 / 5.67 | ref | 400 m² | ref |
| stationary_rff | 0.909 / 0.624 | 4.30 / 5.63 | +0.04 [+0.01, +0.06] | 395 m² | −5 [−62, +49] |
| fska | 0.907 / 0.625 | 4.30 / 5.64 | +0.04 [+0.02, +0.07] | 396 m² | −4 [−82, +68] |
| uniform | 0.905 / 0.612 | 4.29 / 5.69 | +0.03 [−0.00, +0.05] | 467 m² | +67 [−8, +162] |
| paired_offset | 0.920 / 0.630 | 4.26 / 5.62 | −0.01 [−0.03, +0.02] | 433 m² | +32 [−52, +118] |
| fska_scaled | 0.916 / 0.602 | 4.24 / 5.71 | −0.02 [−0.05, +0.00] | 490 m² | +89 [+5, +214] |

**fska_scaled against the original fska:**
- MAE: nominal −0.03 [−0.09, +0.03], h1 +0.11 [+0.04, +0.19], drift change +0.13 [+0.07, +0.20] m.
- NLL_h: nominal −0.07 [−0.10, −0.04], h1 +0.08 [+0.01, +0.14].
- Area: +93 m² [+24, +179].

**Controls:**
- Every arm uses the calibration heavily: without fixes the error rises by 11.8–12.6 m.
- d0 reproduces nominal for every arm, within 0.02 m.
- The reused pilot arms reproduce their pilot results exactly.

## Answers

- **What the uniform control establishes.** It removes every query- and target-dependent choice, so all targets of a deployment receive the same averaged calibration summary. At 40k updates it:
  - is 0.06 m [0.00, 0.11] behind softmax at nominal, about 2%
  - shows no resolved difference at h1: +0.03 [−0.05, +0.11]
  - degrades under drift by the same amount
  - draws a similar benefit from the calibration (12.2 m against softmax's 12.6 m)
  - has coverage closer to 90% (0.905) with somewhat wider ellipses

  Target-dependent selection among fixes is therefore worth at most about 0.1 m at this budget. The calibration information reaches the targets mainly through a target-independent summary.
- **Whether softmax relies on selecting individual fixes.**
  - At 320k it does not. Uniform fix weights cost +0.04 m at nominal, at most +0.03 m in any single block, and improve h1 slightly.
  - What it relies on is the share of weight given to the deployment token. Flattening that share costs +4.5 m, and +2.8 m from block 1 alone, where the weights are the same for every target.
  - The 40k softmax is more sensitive to its fix weights (+0.71 m), but a model trained with uniform weights nearly matches it.
  - Softmax's selection is mainly shared across target points rather than target-specific.
- **Whether rescaling FSKA changed predictions as well as weights.** Yes on both counts, but not for the better.
  - The weights moved four to seven times further from uniform, and the predictions now depend on them: flattening costs +0.21 m against fska's 0.01.
  - The extra freedom went into the deployment-token share rather than into choosing fixes: fix_uniform costs only +0.03 m, and the target-specific share is ≤ 0.3%.
  - Accuracy is unchanged at nominal (−0.03 m vs fska, −0.00 vs softmax), with a slightly better NLL.
  - Under drift it is worse than fska (+0.11 m) and than the uniform control, with wider ellipses.

## What this does not establish

- **One training seed, and no 320k training of the new arms.** The FSKA–uniform pair suggests that between-arm differences of 0.05–0.10 m arise from training alone.
- **The full-budget evidence covers only the archived softmax.** It comes from interventions, not from training a uniform or selective arm to 320k.
- **Interventions are out of distribution for the trained downstream layers.** They overstate how much a model trained without selection would lose.
- **Not run:** h3 and both drift directions, the fix-count sweep, label shuffle and noise, receiver loss, latency on an idle machine, and B1.
- **A separate question.** If you want to know whether the softmax block can be replaced by averaging at full budget, that is an architecture-simplification question rather than an FSKA one. It would need its own matched 320k pair.

## Reproduce

```bash
cd /home/fer/tesis/sensor-agnostic-underwater-localization
setsid nohup scratch/fska_pfn/queue_interv_b2.sh > output/fska_pfn/b2_v2_selection/interv.log 2>&1 &                # all blocks
BLOCKS=1 setsid nohup scratch/fska_pfn/queue_interv_b2.sh > output/fska_pfn/b2_v2_selection/interv_blocks.log 2>&1 & # one block at a time
setsid nohup scratch/fska_pfn/queue_sel_b2.sh > output/fska_pfn/b2_v2_selection/queue.log 2>&1 &                    # train 3 arms + compare 6
scratch/fska_pfn/queue_interv_arms_b2.sh > output/fska_pfn/b2_v2_selection/interv_arms.log 2>&1                      # interventions, other kernels
scratch/fska_pfn/sel_report.sh && python scratch/fska_pfn/sel_tables.py                                              # tables
```

An intervened model is passed to the evaluator as `label=<best.pt>::fix_uniform` or `label=<best.pt>::all_uniform@2` (blocks counted from 1). Tests: `python -m unittest tests.test_attn_selection`, with 15 tests, alongside the earlier 30 + 4.

## Paths (under `output/fska_pfn/b2_v2_selection/`)

- **Checkpoints:** `train/{uniform,paired_offset,fska_scaled}/seed_0/{best,last}.pt`, with `config.yaml`, `train_log.csv`, and `spectral_log.csv` for the spectral arms
- **Evaluations:** `val/{arms_nominal,arms_d0,arms_h1,arms_n0}`, `val/interv_{nominal,d0,h1}`, `val/interv_blocks_{nominal,d0,h1}`, `val/interv_arms_{nominal,d0,h1}`, each with `per_transit.npz`, `results.csv`, `eval_config.json`
- **Tables:** `analysis/tables.md` (compact), `analysis/{arms_vs_softmax,arms_vs_uniform,arms_vs_fska,interv_*,interv_blocks_*}.{md,csv,json}`, `analysis/selectivity_*.csv`, `analysis/budget.md`
- **Logs:** `logs/`, `queue.log`, `interv*.log`
