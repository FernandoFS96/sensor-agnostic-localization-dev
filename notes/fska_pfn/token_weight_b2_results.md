# Does the deployment-token weight need to vary? Evaluation-only follow-up on the 320k softmax (8 December 2026)

This follows [selection_b2_results.md](selection_b2_results.md). That milestone found that the trained softmax loses almost nothing when the fix weights are made uniform, but a great deal when the deployment-token weight is also flattened. The question here is how much the token weight must vary once the fixes are averaged uniformly: per target, per pass, or not at all.

**Answer: it must vary from pass to pass, and in block 2 also from target to target within a pass.**
- Averaging the fixes uniformly while keeping each target's own token weight costs only **+0.06 m**.
- Using one token weight per pass costs another **+0.23 m**, even when that weight comes from the evaluated targets themselves (a diagnostic, not deployable).
- Using a deployable per-pass estimate costs **+0.73 m** relative to keeping each target's weight.
- One constant per head costs **+1.34 m** relative to keeping each target's weight.

**Decision: the evidence does not warrant training a simpler gated-average PFN at 320k** (see the last section).

## Setup

- **Models:** the three archived 320k softmax checkpoints, seeds 0, 1 and 2 of `PD_B_lean_win_d192_l6_f2_r320k_ln5`, and the existing evaluator.
- **Data:** validation deployments only: 400 deployments × 6 transits × evaluation draws 0–2, giving 7,200 targets per model and condition. Each condition uses the first 10 fixes of the donor.
- **Conditions:** nominal, regenerated zero-drift donors (d0) and ±1 m depth drift (h1).
- **Matching:** all variants and seeds run in one evaluator invocation per condition, so targets, donors and windows are identical. `paired_transits.py` verified this.
- **Intervals:** 2,000 deployment resamples, shared across variants. Pooled rows average the three seeds per target; per-seed rows use `--train-seed`.

Every variant changes only the weights, separately for each head and block; values, output maps, residuals and masks are unchanged. With 10 valid fixes, all fixes get (1 − w_token) / 10. The variants differ in where the token weight w_token comes from:

| # | label | token weight | deployable? |
|---|---|---|---|
| 1 | softmax | trained weights, fixes as trained | yes |
| 2 | fixu | each target's own trained token weight (fix_uniform) | yes |
| 3 | passrest | one weight per pass: the mean trained weight of reference queries made from the donor transit's 40 unlabelled records after the fixes | yes: same pass, no labels |
| 3′ | pass | the same with the 10 calibration records themselves as reference queries | yes, but each reference query finds its own record among the fixes |
| 3d | passdiag | one weight per pass: the mean over the evaluated targets of the pass | **no: diagnostic only** |
| 4 | const | one weight per head and block: the original model's mean on 400 training deployments (2,400 passes, 10 fixes), separately for each checkpoint | yes |
| 5 | allu | 1 / (n + 1) on every valid key (all_uniform) | yes |

**How variants 3, 3′ and 3d are computed.** The reference queries pass through the same intervened network as the targets, and their outputs are discarded. A target's prediction under 3 or 3′ is independent of the other targets (tested). Under 3d it is not, which is why 3d is not deployable.

**Block 1 sanity check.** Block 1 queries with the learned readout, so its weight is identical for every query. Variants 2, 3 and 3d therefore coincide exactly there, as the per-block results confirm.

**Token-weight variation (original models).** Means are over heads on validation, using `token_constants.py`; per-head weights are often near 0 or 1.

| block | mean w_token | between-pass sd | within-pass sd |
|---|---|---|---|
| 1 | 0.06–0.21 | 0.003–0.048 | 0 |
| 2 | 0.10–0.18 | 0.12–0.14 | 0.06–0.08 |
| 5 | 0.57–0.65 | 0.08–0.12 | 0.05–0.09 |
| 6 | 0.12–0.38 | 0.07–0.12 | 0.015–0.03 |

## Results, all four blocks

MAE_h in metres. Intervals are 95% deployment bootstrap.

| variant | nominal | d0 | h1 | Δ nominal vs softmax | Δ h1 vs softmax | cov90 nominal / h1 | NLL_h nominal / h1 | 90% area nominal | nominal per seed |
|---|---|---|---|---|---|---|---|---|---|
| 1 softmax | 1.29 | 1.29 | 3.60 | ref | ref | 0.968 / 0.224 | 2.16 / 7.97 | 116 m² | 1.30 / 1.30 / 1.28 |
| 2 fixu | 1.35 | 1.35 | 3.55 | +0.06 [+0.05, +0.07] | −0.05 [−0.07, −0.03] | 0.961 / 0.264 | 2.25 / 7.58 | 116 m² | 1.34 / 1.37 / 1.35 |
| 3 passrest | 2.09 | 2.09 | 3.96 | +0.79 [+0.67, +0.92] | +0.36 [+0.24, +0.48] | 0.862 / 0.315 | 3.12 / 7.79 | 632 m² | 2.06 / 2.13 / 2.06 |
| 3′ pass | 2.60 | 2.60 | 4.52 | +1.30 [+1.06, +1.58] | +0.92 [+0.68, +1.19] | 0.918 / 0.290 | 2.60 / 7.42 | 1440 m² | 2.71 / 2.66 / 2.43 |
| 3d passdiag (diagnostic) | 1.58 | 1.59 | 3.61 | +0.29 [+0.26, +0.33] | +0.01 [−0.04, +0.05] | 0.912 / 0.295 | 2.62 / 7.71 | 198 m² | 1.51 / 1.66 / 1.59 |
| 4 const | 2.69 | 2.70 | 3.96 | +1.40 [+1.24, +1.58] | +0.36 [+0.17, +0.57] | 0.638 / 0.422 | 4.13 / 8.32 | 685 m² | 2.29 / 2.77 / 3.02 |
| 5 allu | 6.36 | 6.37 | 7.11 | +5.07 [+4.65, +5.51] | +3.51 [+3.13, +3.91] | 0.233 / 0.219 | 17.45 / 23.84 | 2587 m² | 5.84 / 4.28 / 8.96 |

**Direct comparisons.** Each row is B − A, so positive means B is worse.

| comparison | Δ MAE_h nominal | Δ h1 | Δ(h1 − d0) | Δ NLL_h nominal | Δ cov90 nominal | per seed, nominal | per seed, h1 |
|---|---|---|---|---|---|---|---|
| 2 → 3 passrest | +0.73 [+0.61, +0.86] | +0.41 [+0.30, +0.53] | −0.33 | +0.87 | −0.098 | +0.72 / +0.76 / +0.72 | +0.44 / +0.39 / +0.40 |
| 2 → 3′ pass | +1.25 [+1.00, +1.52] | +0.97 [+0.73, +1.24] | −0.28 | +0.35 | −0.043 | +1.37 / +1.29 / +1.08 | +1.20 / +0.98 / +0.74 |
| 2 → 3d passdiag | +0.23 [+0.20, +0.27] | +0.06 [+0.02, +0.10] | −0.17 | +0.37 | −0.048 | +0.17 / +0.29 / +0.24 | +0.02 / +0.07 / +0.09 |
| 3 passrest → 4 | +0.60 [+0.52, +0.70] | +0.01 [−0.12, +0.13] | −0.60 | +1.01 | −0.224 | +0.22 / +0.64 / +0.95 | −0.15 / +0.01 / +0.16 |
| 3d passdiag → 4 | +1.11 [+0.98, +1.26] | +0.35 [+0.19, +0.52] | −0.76 | +1.51 | −0.274 | +0.78 / +1.11 / +1.43 | +0.27 / +0.32 / +0.47 |

d0 matches nominal for every variant, within 0.01 m.

- **The direction is the same for every seed.** Seed 0's constants hurt least (+0.22 m against passrest), and seed 2's hurt most (+0.95 m).
- **Drift penalties shrink only because nominal accuracy is lost.** No variant beats softmax at h1 by more than fixu does (−0.05 m).
- **Uncertainty gets worse.** Constants leave the ellipses badly calibrated (90% coverage 0.64 at nominal). The deployable per-pass estimates produce large-error tails (P90 3.5–4.7 m against 1.8 m).

**Why 3′ is worse than 3.** On the original seed-0 model, calibration records used as queries give pass-mean token weights 0.02–0.03 lower than the targets' in blocks 2 and 5, because each record matches its own fix. The remainder of the pass shows no such bias. Both still scatter by about 0.06–0.12 around the targets' pass mean: a target's token weight depends on where the query is, and the reference points lie elsewhere.

## Localized to blocks

Δ MAE_h nominal, pooled over seeds; Δ at h1 in parentheses.

| block | 1 → 2 (fixes uniform) | 2 → 3d (per-pass, diagnostic) | 2 → 3 (per-pass, deployable) | 3d → 4 (constant) | 3 → 4 (constant) |
|---|---|---|---|---|---|
| 1 | +0.01 (−0.01) | 0.00 (0.00), identical as required | 0.00 (0.00), identical as required | +0.01 (−0.00) | +0.01 (−0.00) |
| 2 | +0.03 (−0.05) | **+0.19** (+0.05) | **+0.62** (+0.37) | **+0.77** (+0.27) | **+0.33** (−0.05) |
| 5 | +0.01 (−0.00) | +0.02 (+0.02) | +0.05 (+0.04) | +0.06 (+0.00) | +0.03 (−0.02) |
| 6 | +0.02 (+0.00) | −0.00 (−0.01) | +0.00 (−0.02) | **+0.26** (+0.04) | **+0.25** (+0.05) |

- **Block 2 carries almost all of the need for per-target and per-pass token weights.** Its token weight varies most from pass to pass (sd 0.12–0.14) and from target to target (0.06–0.08).
- **Block 6 needs a per-pass weight but not a per-target one.**
- **Blocks 1 and 5 tolerate constants.** Block 5 does so even though it puts about 0.6 of its weight on the token.

## Decision on a gated-average PFN at 320k

**Not warranted.**

- **The best case is parity.** A gated-average block would mix the token value and the mean fix value with a learned gate. When that gate equals the trained softmax's own per-target token weight (variant 2), the result is +0.06 m at nominal and −0.05 m at h1. Nothing in this evidence points to an accuracy, drift or uncertainty gain worth three 320k trainings.
- **A useful gate is not simple.** It must depend on the pass, and in block 2 on the target within the pass. Constants lose 1.3 m. A per-pass gate computed from other records of the same pass loses 0.7 m. Even the oracle per-pass mean loses 0.2 m. A model that works would have to compute the gate from both the query and the pass's keys, which softmax over (token, fixes) already does.
- **The interpretive point needs no training.** The trained model uses the calibration pass as a uniformly averaged set of fixes behind a target- and pass-dependent gate. That can be stated directly from these interventions.
- **If simplification for its own sake becomes a goal,** the minimal test would be one 320k seed of a gated average whose gate reads the query and the mean fix key, compared against the archived softmax seed. It is a simplification study, not a route to better localization.

## Caveats

- These are interventions on trained models. They measure what the trained downstream layers need, not what a model trained with a gate could learn.
- Constants were estimated with the original weights in every block, not under the intervention.
- Only 10 fixes were tested. The h3 condition, both drift directions, other fix counts and the test split were not run.

## Code and reproduction

- **Code:**
  - `spectral_attn.intervene` adds the `fix_uniform_pass`, `fix_uniform_pass_rest`, `fix_uniform_passdiag` and `fix_uniform_const` modes.
  - `ctxreg` appends the reference queries and drops their outputs.
  - `eval_calibration.py` passes the donor's remaining records as `ref_x` and adds `--token-const`.
  - `paired_transits.py` adds `--train-seed`.
- **Tests:** 6 new tests in `tests/test_attn_selection.py`. All 55 tests pass across the three files, and the archived checkpoint still loads strictly with bit-identical predictions.

```bash
cd /home/fer/tesis/sensor-agnostic-underwater-localization
R=output/fska_pfn/b2_v3_token; H=output/hydra/training
python scratch/fska_pfn/token_constants.py --ckpts $H/2026-11-27/PD_B_lean_win_d192_l6_f2_r320k_ln5/seed_0/best.pt \
  $H/2026-11-28/PD_B_lean_win_d192_l6_f2_r320k_ln5/seed_{1,2}/best.pt --n-ctx 10 --out $R/token_const.json
scratch/fska_pfn/queue_token_b2.sh > $R/queue.log 2>&1                                   # all blocks, 7 variants x 3 seeds
BLOCKS="1 2 5 6" MODES="fix_uniform fix_uniform_pass_rest fix_uniform_passdiag fix_uniform_const" \
  scratch/fska_pfn/queue_token_b2.sh > $R/queue_blocks.log 2>&1                           # one block at a time
scratch/fska_pfn/token_report.sh && python scratch/fska_pfn/token_tables.py token        # tables (blocks: TAG=token_blocks)
```

**Outputs:** `output/fska_pfn/b2_v3_token/`.
- `token_const.json`: constants and variation statistics
- `val/token_{nominal,d0,h1}` and `val/token_blocks_{nominal,d0,h1}`, each with `per_transit.npz`, `results.csv` and `eval_config.json`
- `analysis/token_tables.md` and `analysis/token_blocks_tables.md`, plus the per-reference and per-seed paired outputs (`token_vs_*`)

`queue_first.log` belongs to an earlier run without `passrest`; its outputs were overwritten by the full run.
