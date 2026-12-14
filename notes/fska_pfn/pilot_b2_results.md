# FSKA milestone 1: implementation, tests and tone B2 validation pilot (4 December 2026)

This note records the first milestone of the FSKA guide ([README](README.md), [implementation](implementation.md), [experiments](experiments.md)): the four calibration-attention options, their tests, the evaluator changes and a single-seed validation pilot on tone B2. The code sits on commit `1a5692f` and is **not committed**. The pre-existing edit to `paper_followup/make_figures.py` was left as it was.

## Baseline reproduction

The guide's archive check was run before any change (`output/fska_pfn/b2_v1/archive_check_pre`) and again after all changes (`output/fska_pfn/b2_v1/archive_check`):

```bash
"$PY" scripts/eval/eval_calibration.py --data-dir "$B2" \
  --models "softmax=output/hydra/training/2026-11-27/PD_B_lean_win_d192_l6_f2_r320k_ln5/seed_0/best.pt" \
  --n-ctx 10 --ctx-start first --eval-seeds 0 --cap-traj 6 --save-per-transit --out-dir "$RUNS/archive_check"
```

On 4,800 pooled transits (eval draw 0) the MAE is **1.3004 m** (late40 1.4956 m) and coverage 50/90/95 is **0.705 / 0.966 / 0.985**. This matches `scratch/context_diag/fin320_b2_n10.log` (seed 0, draw 0: 1.30 m, 0.966). Results and per-transit errors are bit-identical before and after the changes. The archived checkpoint loads strictly under the new code.

## What was implemented

- **Calibration attention option** `model.spatial.ctx_kernel`: `softmax` (default, original module, unchanged state keys), `stationary_rff`, `fska` or `paired_offset`. Only the target-to-calibration blocks before layers 1, 2, 5 and 6 change, and their Q/K/V projections stay learned. [spectral_attn.py](../../src/models/spectral_attn.py) · [ctxreg.py](../../src/models/ctxreg.py)
- **Spectral blocks** follow the implementation spec:
  - Frequency pairs come from a per-head RealNVP flow (3 coupling layers, tanh hidden width 32, zero-initialized, scale bounded by 2·tanh(·/2)), with m = 32 pairs and phase x·w/√dh.
  - Padding is masked after the feature map, and the deployment token is always valid.
  - Normalization is factorized, with the denominator clamped at 1e-6.
  - Outputs are zero-initialized residuals.
  - Training draws fresh frequencies from a per-block generator. Evaluation uses a stored draw (seed 173 plus the block index) that is saved in the checkpoint.
  - The penalty is the mean over draws, heads and blocks of log q(w) − log p(w), where p is a trainable 10-component diagonal mixture per head with sd floor 0.01. It is added to the NLL with weight 0.001.
  - The flow and the feature computations run in float32 under bf16 autocast.
- **Matched initialization:** a spectral block copies the Q/K/V initialization and pre-norm of the softmax block built from the same seed. Spectral blocks are built inside a forked RNG, so for one seed all shared tensors, the data order and the context-dropout draws are identical across arms. At initialization the spectral arms predict exactly what softmax predicts.
- **Config keys** `spectral_*` are in [spatial_ctxreg.yaml](../../config/model/spatial_ctxreg.yaml). Resolved pilot configs differ from the archived one only in `exp_name`, `epochs` and these keys.
- **Trainer:**
  - The trainer prints the attention kernel and parameter counts, and writes `spectral_log.csv` with penalty, smallest denominator, clamp fraction, frequency RMS, and validation weight entropy and peak.
  - It ends with a budget line (updates, minutes, peak GPU memory).
  - `train_log.csv` is unchanged.
- **Evaluator** [eval_calibration.py](../../scripts/eval/eval_calibration.py):
  - `--split {pooled,val,test}` (pooled default) applies to targets and to alternate donor data.
  - Per-transit output adds horizontal `mae_h`, `nll_h` and `area90`, the hits at 50/90/95, `n_pts`, the donor deployment, trajectory and pool, the window start, the checkpoint seed and the condition.
  - `results.csv` gains `overall_h`, `nll_h` and `area90`.
  - Each run also writes `eval_config.json` (arguments, code version, checkpoints).
- **Paired comparison** [paired_transits.py](../../scripts/eval/paired_transits.py):
  - Pairing is verified before anything is computed.
  - The bootstrap resamples deployments (2,000 replicates, the same indices for all models and conditions), recomputing coverage from hits and counts.
  - Outputs are differences against a reference model, changes between conditions, and differences of differences.

## Tests

`python -m unittest tests.test_spectral_attention` runs 30 tests and passes in 2 s. `python -m unittest tests.test_fska_integration` runs 4 tests and passes in 13 s.

The unit tests cover:
- dense versus factorized outputs and gradients before the zero output projection
- stationarity under common shifts of projected queries and keys
- flow inverse and log determinants against autograd Jacobians
- the mixture prior and its sd floor
- the empty, one-fix, padded and mixed-length context
- receiver and fix permutations, and target independence
- the zero residual at initialization
- fixed evaluation draws versus fresh training draws
- the penalty entering only the loss
- checkpoint round trip through `model_from_checkpoint`
- bf16 autocast on CUDA

The integration tests cover:
- strict loading of the archived softmax, with predictions bit-identical to the HEAD code
- validation and test selection: 400 and 400 deployments, disjoint, equal to `splits.json`, no training IDs
- drift donors following the split
- an optimization smoke test on 8 training deployments. The NLL falls from 0.935 to −0.872, and the flow parameters move once the output projection has learned, so the localization loss reaches the flow.

## Pilot

**Protocol.**
- Tone B2 on the archived recipe (`scratch/fska_pfn/common_b2.sh`), training seed 0, one setting per arm (the guide defaults, no tuning).
- The schedule is shortened to 100 epochs × 400 = **40,000 updates** (batch 48), with a 10-epoch warm-up (4,000 updates) and cosine decay to zero. The three arms trained at the same time on the RTX 5080.
- Checkpoints were selected by the trainer's validation MAE.
- Evaluation used only the 400 validation deployments, 6 transits each, eval draws 0–2: 7,200 targets per condition. All models were scored in one evaluator call per condition.
- The test split was not touched.

```bash
setsid nohup scratch/fska_pfn/queue_pilot_b2.sh > output/fska_pfn/b2_v1/pilot/queue.log 2>&1 < /dev/null &   # training + evaluation
scratch/fska_pfn/pilot_report.sh                                                                         # tables in pilot/analysis
```

The `--split val` evaluations share these flags: `--ctx-start first --eval-seeds 0,1,2 --cap-traj 6 --batch 64 --save-per-transit`. Conditions:
- nominal: `--n-ctx 10`
- d0 and h1: `--ctx-data-dir data/drift/pathD_{d0,h1}/hermite_distinct/processed/geometry_split`
- no fixes: `--n-ctx 0`, with nominal and with h1 donors
- foreign donors: `--foreign-donor`
- last.pt instead of best.pt

**Budget.**

| arm | parameters (attention blocks) | updates | best epoch | trainer val MAE | wall (3 jobs at once) | peak GPU |
|---|---|---|---|---|---|---|
| softmax | 2.57 M (0.59 M) | 40,000 | 100 | 3.151 m | 68 min | 1.76 GiB |
| stationary_rff | 3.21 M (1.23 M, flows 0.61 M) | 40,000 | 100 | 3.209 m | 76 min | 1.85 GiB |
| fska | 3.21 M (1.23 M, flows 0.61 M) | 40,000 | 99 | 3.174 m | 76 min | 1.90 GiB |

In the single-job smoke runs an epoch took 17.2 s for softmax and 20.6 s for fska. Neither figure is a controlled timing.

**Results.** Each value is the mean over 400 validation deployments with a 95% deployment-bootstrap interval. Δ is the paired difference from the budget-matched softmax. The archived 320k-update softmax is a reproduction reference only.

| arm | nominal MAE_h | d0 | h1 | Δ nominal | Δ h1 | (h1 − d0) − softmax's | cov90 nominal / h1 | NLL_h nominal / h1 | 90% area nominal | no fixes | foreign donor |
|---|---|---|---|---|---|---|---|---|---|---|---|
| softmax 40k | 3.08 | 3.09 | 4.72 | reference | reference | reference (+1.63) | 0.924 / 0.629 | 4.26 / 5.67 | 400 m² | 15.66 | 157.6 |
| stationary_rff 40k | 3.13 | 3.13 | 4.72 | +0.06 [+0.01, +0.10] | +0.00 [−0.07, +0.08] | −0.04 [−0.11, +0.04] | 0.909 / 0.624 | 4.30 / 5.63 | 395 m² | 15.12 | 160.3 |
| fska 40k | 3.11 | 3.10 | 4.66 | +0.03 [−0.02, +0.08] | −0.05 [−0.13, +0.02] | −0.06 [−0.13, +0.01] | 0.907 / 0.625 | 4.30 / 5.64 | 397 m² | 14.95 | 159.8 |
| softmax 320k (archive) | 1.30 | 1.30 | 3.59 | | | (+2.29) | 0.966 / 0.225 | 2.16 / 7.93 | 95 m² | 5.88 | 177.3 |

- **FSKA against stationary_rff:**
  - nominal −0.03 [−0.07, +0.01] m
  - h1 −0.06 [−0.13, +0.00] m
  - drift change −0.03 [−0.09, +0.04] m
- **Spectral NLL:** +0.04 [+0.01, +0.07] above softmax at nominal, and level at h1.
- **Controls:**
  - d0 reproduces nominal for every arm: changes ≤ 0.01 m, coverage ±0.001.
  - Predictions without fixes are identical under nominal and h1 donors (paired difference exactly 0).
  - The last checkpoint equals the selected one within 0.005 m, because best = last for softmax and stationary_rff.
  - The archived model on validation (1.30 m / 0.966 at d0, 3.59 m / 0.225 at h1) matches the pooled three-seed reference (1.30 / 0.968, 3.60 / 0.225).
  - Foreign donors at 158–177 m fall within this model family's historical 150–200 m on B2.

**Attention and frequencies** (validation, eval draw 0; [attn_entropy.py](../../scratch/fska_pfn/attn_entropy.py), [flow_shift.py](../../scratch/fska_pfn/flow_shift.py)).

| | normalized entropy, blocks 1/2/5/6 | peak weight × uniform | block 5 weight on deployment token (uniform 0.091) |
|---|---|---|---|
| softmax 40k | 0.85 / 0.76 / 0.41 / 0.79 | 2.8–7.5 | 0.62 |
| stationary_rff 40k | 0.995 / 0.994 / 0.993 / 0.996 | 1.13–1.47 | 0.13 |
| fska 40k | 0.9996 / 0.9999 / 0.9999 / 0.9999 | 1.03–1.05 | 0.09 |
| softmax 320k | 0.77 / 0.81 / 0.42 / 0.63 | 3.3–7.5 | 0.65 |

- **Flows moved** from the identity: RMS(w − z)/RMS(z) is 0.03–0.39 per block, largest in FSKA block 1, while RMS(w) stays at 0.99–1.02.
- **No learned coupling between a pair's two frequencies:** the mean |corr(a, b)| across pairs is 0.13–0.15, which is the level of independent pairs (0.143 at m = 32).
- **Training stability:**
  - No denominator was clamped in training or validation; the smallest training denominators were 0.56 (stationary_rff) and 58.8 (fska).
  - The final weighted penalty was 1e-4 (stationary_rff) and 4e-5 (fska) of the loss.

## What the pilot establishes

1. **All three arms train stably on the full recipe.** Gradients stay finite with no clamping, and checkpoints reload strictly through the normal evaluator.
2. **Every arm makes heavy use of the calibration.** Without fixes the MAE rises from 3.1 m to about 15 m, and a foreign donor breaks every arm. This was step 1 of the guide.
3. **At 40k updates the arms are close.**
   - FSKA is level with softmax at nominal (+0.03 m) and slightly ahead at h1, but the interval spans zero (−0.05 m).
   - The stationary arm is 0.06 m behind at nominal.
   - The spectral arms are closer to 90% coverage at nominal (0.907–0.909 against 0.924) but have higher NLL (+0.04).
4. **FSKA's weights are uniform in practice.** This was expected from the feature map: with m = 32 the ratio between any two keys' weights is at most about 1.4. Softmax at the same budget is already selective, so selection is not needed to reach 3.1 m. Calibration information then reaches the target through the value path, so FSKA as specified behaves like learned mean pooling over the fixes.

## What it does not establish

- **Anything about the full budget.** The 40k models reach 3.1 m against 1.30 m and are still improving at the end. Their 90% ellipses are four times larger than the archived model's. Their h1 penalty is +1.6 m with coverage 0.63, against +2.3 m and 0.225 at 320k. Drift sensitivity changes with training, so the pilot's drift comparison does not predict the final one.
- **Seed variation.** One training seed per arm, and the intervals cover deployment variation only. At 320k the archived softmax seeds spread by sd 0.01 m (d0) and 0.02 m (h1); the spread at 40k is unknown.
- **Outside this pilot:**
  - the h3 condition and both drift directions
  - the 0/1/10/40-fix sweep
  - label shuffle, `--controls`, label noise and receiver loss
  - the paired_offset arm, projection removal and a frozen flow
  - B1 receiver attention
  - latency timing on an idle machine
  - the test split

## Open decision before the full campaign

FSKA's feature map `ELU(f) + 1` with f bounded by 1/√m cannot produce selective attention. Before freezing the design, decide whether to run it as specified, which makes it a learned near-uniform pooling, or to revise the feature scale. Whichever is chosen, include `paired_offset`, whose weights can reach about 19:1, in the mechanism comparison. Because uniform weights already match softmax at 40k, a uniform-attention block would also isolate what the frequencies add.

## Paths

- **Pilot root:** `output/fska_pfn/b2_v1/pilot`
- **Checkpoints:** `train/<arm>/seed_0/{best,last}.pt`, with `config.yaml`, `train_log.csv`, `spectral_log.csv`
- **Evaluations:** `val/<condition>`, each with `per_transit.npz`, `results.csv`, `eval_config.json`
- **Logs:** `logs/`
- **Tables:** `analysis/` (`budget.md`; `paired_{drift,context,last,fska_vs_stationary}.{md,csv,json}`; `attn_entropy.csv`; `flow_shift.log`; `spectral_last.txt`)
- **Smoke runs:** `output/fska_pfn/b2_v1/smoke` (excluded from any table)
