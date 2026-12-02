# Follow-up paper: status

Status as of 30 November 2026. This document hands the follow-up work over
between conversations. **Read "Current state" first**: it is the summary in
force (models, final recipe, results per benchmark, decisions, withdrawn
claims, open issues). Sections 0 and 2 are kept current. Sections 1 and 3-12
are the state of 13 November, annotated where superseded. Section 13 is the
dated log since then, in order, with markers on readings that were later
withdrawn. Where the log and "Current state" disagree, "Current state" wins.
New results go to the log (13.30 onwards); refresh the summary with them.

## Current state (30 November 2026: every main-table final is in; the two-candidate add-on is the only training left)

### The claim the evidence supports

A PFN-family model (the lean `ctxreg`: a sensor-set regressor whose layers cross-attend to a calibration context,
trained with NLL on simulated deployments) infers the environment, and on B3 the array geometry, from a short
calibration pass of another transit of the same deployment. Per benchmark:
- **Value of the context**: at the matched 160k budget it closes 91% (tone B2) and 97% (tone B1+B2) of the gap between
  the gate-closed ablation and the true-environment bound; on B1 (one environment) it adds nothing, as it should
  (negative control). The input-side AOR controls pass on every benchmark (target acoustics -> noise / zero:
  x100-340; target order exactly invariant).
- **Tone vs strong-search MFP** (exact forward model, ~1200 evaluations per environment fit): tone B2 (320k model)
  ahead in the mean (-0.13 m) and level on the typical deployment (better on 46%), with the lighter tail; tone B1+B2
  level in the mean, MFP better on the typical deployment (70%), the learned model with the lighter tail. Under GPS
  noise on the calibration positions the learned model is 2-3x better (MFP takes the noisy positions as exact; no
  EIV-style MFP was built). Under model mismatch MFP is far more robust (roughness theta 0.2 / 0.4, depth outside the
  prior). What the learned model keeps on tone: cost (milliseconds vs minutes of CPU per deployment, not yet
  measured), GPS-noise and sensor-loss robustness, calibrated uncertainty in distribution.
- **Chirp B2** (the environment enters the delays as two numbers): 0.81 m vs robust least squares 1.42 m (-43%,
  closer on 99% of transits), ahead of errors-in-variables under GPS noise (-0.39 m at 5 m). Caveats: both range
  features are tap indices on a 4.99 m grid without peak interpolation, and read jointly they carry sub-cell
  information (floor 0.42 m with true positions and environment, vs 1.20 from the peak alone; 30 November): the
  margin over peak-only LS comes largely from this (user decision 30 November: option A, a short disclosure in the
  methods, results and an appendix; no re-extraction); with 7 of 10 sensors lost the classical fit is 3x better.
- **B3 / B3-env** (unknown sensor positions, clean direct-path ranges: a trilateration problem): with exact labels
  least squares wins B3 in the mean at 20-30 points (the learned model fails more often on nearly straight
  calibration tracks) and the two are level on B3-env; the learned model is better on the typical deployment, ahead
  under GPS noise, and ahead when it extends its own flagged calibrations. The two-candidate add-on removes most of
  the straight-track failures (B3, 5 seeds: 3.24 m vs LS 4.67 at 30 points, ahead at every calibration size, under
  GPS noise and with sensors lost; B3-env seeds running).

The four arguments for the learned models approved by the user are in 13.23; points 3 and 4 need rewording (open
issue 7, still open).

### Models

| Name in the notes | What | Parameters | Role |
|---|---|---|---|
| 2.57 M (`*_lean_win_d192_l6_f2*`, `*_small_*`) | lean `ctxreg`: shared sensor-set encoder, width 192, 6 layers, feed-forward 2x, context cross-attention before layers 1, 2, 5, 6 through zero-initialized gates, centroid frame, Gaussian head | 2.57 M (2.49 M with the 4 chirp features) | **main model of every final run** |
| Gate-closed ablation (`*_nogate_*`) | `model.spatial.ctx_gate=false`: no context branch at all | 1.90 M | the no-context control |
| True-environment bound (`*_bound_*`) | the ablation given the five true environment parameters (`spatial.env_input=[h0,hr0,c,c2f,k]`) | 1.90 M + input | what the context could supply at best (tone B2, B1+B2) |
| B3 / B3-env model (`*_pilot96_warm_r160k_ln5_det`) | 2.57 M + the synthetic-pretrained geometry estimator d96 (`geo_type=pilot`, refinement pass, outlier fine-tune), read detached, warm start | 3.53 M | **B3 / B3-env finals** (adopted 24 November, 13.30) |
| Two-candidate add-on (`*_pilot96mix2_*`) | the same with a two-candidate (mirror) estimator, `geo_pilot_mix=2` | 3.53 M | add-on (user decision 28 November) |
| C (`*_lean_*`), original PFN (`*_pfnset_*`) | width 256 / set-encoder PFN | 6.10 M / 6.11 M | 80k references only |
| `*_geo_warm_*` | the earlier learned geometry stage | 3.12 M | superseded by the d96 transplant (2-2.5x worse) |

### Final recipe and training budgets

```bash
TRAIN_DD=<dataset or cell> scratch/context_diag/run_ctxreg_b2_r80k.sh <seed> <name> \
  model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0 \
  model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2 \
  data.context.sample_mode=window data.calib_label_noise_m=5 training.epochs=<400 for 160k, 800 for 320k>
```
`run_ctxreg_b2_r80k.sh` adds 48 transits per batch, lr 3e-4, 10 warm-up epochs, no early stopping (linear warm-up,
then cosine to zero, stepped per epoch), gradient clipping 1.0; `run_ctxreg_b2.sh` underneath sets
`model=spatial_ctxreg`, the calibration regime, rotation augmentation and Bernoulli sensor dropout. Ablation = the
same + `model.spatial.ctx_gate=false`; bound = the ablation + `"model.spatial.env_input=[h0,hr0,c,c2f,k]"
"data.env_input_manifests='<raw>/_manifest_*.pkl'"`, evaluated with `eval_calibration.py --env-manifests`. Evaluation
in float32. B3 / B3-env: `queue_final_b3_pilot.sh` (context 10-50, eval 40; `model.frame=absolute
model.spatial.ctx_geometry=true`, warm start from the pe15 checkpoint, d96 estimator detached).

**Budget rule (user decision 28 November):** each learned model at its better validated budget, 160k or 320k steps,
by the mean best validation MAE over its finished seeds (`budget_merge.py`); the other budget is reported as tried.
The gap-to-bound claim is made at the matched 160k budget, where all three tone models train stably (option 1,
28 November). The 320k runs double the epochs, warm-up unchanged in steps, same lr. At 320k the tone ablation and
bound break down in the long high-lr phase (their training loss rises); the chirp ablation does not.

| Benchmark | Data | Context model | Ablation | Bound | Seeds | Validation MAE, 160k -> 320k (chosen in bold) |
|---|---|---|---|---|---|---|
| Tone B2 | `data/pathD/hermite_distinct/processed/geometry_split` | **320k** (800 epochs) | 160k | 160k | 3 / 3 / 2 | context 1.54 -> **1.28**; ablation **3.80** -> 4.13; bound **1.32** -> 1.52 |
| Tone B1+B2 | `data/b1b2/cells/g16000_t6` | **320k** (160 epochs) | 160k | 160k | 3 / 3 / 2 | context 2.89 -> **2.56**; ablation **6.65** -> 7.36; bound **2.80** -> 3.27 |
| Tone B1 | `data/pfn10kd/...` + `"data.thetas=[0.1]"` | 160k (320 epochs) | 160k | - | 3 / 3 | flat validation curves, no 320k run |
| Chirp B2 | `data/pathD_chirp/hermite_distinct/processed_delay/geometry_split` | **320k** (800 epochs) | **320k** | - | 3 / 3 | context 1.18 -> **0.77**; ablation 3.13 -> **3.07** |
| B3 | `data/calib_10k/cells/g8000_t10` | 160k (96 x 1667 steps) | - | - | 5 | no 320k run (same warm-start recipe as B3-env) |
| B3-env | `data/calib_env/cells/g16000_t20` | 160k (24 x 6667 steps) | - | - | 5 | 320k check worse: test 10.9 vs 6.55 m at 30 points (+67%) |

Reporting convention (user decision 30 November): the text gives each budget in optimizer steps plus the batch size
(48 transits); epochs per benchmark go only in the appendix training table (400 steps per epoch on tone / chirp B2,
2000 on B1+B2).

### Results per benchmark

MAE in m over all 50 points, float32, 10 calibration points of another transit of the same deployment, eval seeds
0-2, unless stated; mean over training seeds (seed sd); ensembles = the 3-seed (5-seed on B3) average prediction,
reported as their own row. Paired = deployment-bootstrap 95% interval; "better on" = share of deployments.

**Tone B2** (one pinned layout, environments from the prior, positions known; 800 deployments; `budget_merge_b2.log`,
`fin320_b2_*`, `fin_b2_*`):

| | 10 points | 1 / 40 points | GPS 2 / 5 m | 3 / 5 / 7 sensors lost |
|---|---|---|---|---|
| **Context model, 320k (final)** | **1.30** (0.01) | 1.86 / 1.16 | 1.40 / 1.77 | 1.96 / 3.92 / 31.4 |
| 3-seed ensemble | 1.20 | 1.65 / 1.09 | 1.31 / 1.70 | |
| Context model, 160k (matched budget) | 1.54 (0.01) | 2.42 / 1.36 | 1.63 / 2.01 | 2.34 / 4.82 / 36.8 |
| Gate closed, 160k | 3.82 (0.02); ens. 3.62 | | | 6.14 / 13.17 / 71.5 |
| True-environment bound, 160k | 1.31 (0.02); ens. 1.23 | | | 2.02 / 4.64 / 38.2 |
| C, 80k (one seed) | 1.59 | 2.28 / 1.50 | 1.74 / 2.29 | 2.44 / 5.01 / 37.3 |
| Original PFN, 80k (one seed) | 1.78 | 1.91 / 1.75 | 1.87 / 2.24 | 2.95 / 7.88 / 60.0 |
| Strong-search MFP (environment fitted) | 1.43 | | 3.19 / 5.74 | |

- Paired context (320k) - ablation: -2.52 [-2.60, -2.46], better on 100%. Matched 160k: gap closed 91%, context -
  bound +0.23 [+0.17, +0.27].
- Held-out test half 1.31 vs validation half 1.29: no selection effect from choosing the budget on validation.
- Random-start window 1.29; self-donor (same transit) 1 / 10 / 30 points 1.84 / 1.28 / 1.16. 90% coverage 0.97 /
  0.95 / 0.82 at exact / 2 m / 5 m GPS noise.
- Drift copies (calibration pass recorded in a drifted environment): 0.2-0.5 m better than 160k but drift still
  dominates (d3h1 3.58, d10h3 9.99, h1 3.60, h3 10.00; c3 1.44, c10 2.32): tone depth drift stays a limitation.
- Paired vs MFP (`mfp_full_paired_b2_320k_early.log`, rerun by the queue): exact labels -0.13 [-0.20, -0.07], better
  on 46%, median 1.09 vs 1.11, p90 1.84 vs 2.30 (Wilcoxon p 0.16); ensemble -0.23 (65%); GPS 2 m -1.79 (93%); 5 m
  -3.96 (96%). At 160k it was +0.11 (25%).

**Tone B1+B2** (random layouts x B2 environments, positions known; 4000 deployments; `budget_merge_b12.log`):

| | 10 points | 1 / 40 points | GPS 2 / 5 m | 3 / 5 / 7 sensors lost |
|---|---|---|---|---|
| **Context model, 320k (final)** | **2.35** (0.12) | 3.16 / 2.16 | 2.43 / 2.78 | 3.62 / 7.17 / 44.2 |
| 3-seed ensemble | 2.12 | 2.78 / 1.97 | 2.21 / 2.58 | |
| Context model, 160k (matched budget) | 2.59 (0.07) | 3.64 / 2.36 | 2.66 / 2.97 | 3.96 / 7.80 / 45.8 |
| Gate closed, 160k | 6.14 (0.37); ens. 5.74 | | | 9.57 / 19.42 / 90.3 |
| True-environment bound, 160k | 2.50 (0.19); ens. 2.32 | | | 3.88 / 7.94 / 49.2 |
| C, 80k (one seed) | 2.79 | 4.06 / 2.53 | 2.88 / 3.27 | 4.28 / 8.33 / 47.2 |
| Strong-search MFP (800 deployments) | 2.30 | | 3.69 / 5.95 | |

- Paired context (320k) - ablation: -3.80 [-3.87, -3.73], better on 100%. Matched 160k: gap closed 97%, context -
  bound +0.09 [+0.01, +0.16].
- **Table footnote needed:** under the budget rule the context model (2.35) is below the bound (2.50, taken at 160k
  because it breaks down at 320k). The bound is a same-budget reference, not a strict limit; the gap claim is the
  matched-160k one.
- Validation half 2.62 vs test half 2.07 (every model shows the same split difference: validation holds the outermost
  extrapolation).
- On the B2 subset 1.40 (ens. 1.25) vs the B2 specialist 1.30: at 320k pooling costs 0.10 m (at 160k it was free,
  1.52 vs 1.54). On the B1 subset (theta 0.1) 2.17 vs gate closed 5.83.
- Random-start window 2.37; self-donor 3.14 / 2.32 / 2.14; 90% coverage 0.95 / 0.94 / 0.85.
- Paired vs MFP (`mfp_full_paired_b12_320k.log`, MFP's 800 deployments): exact labels -0.05 [-0.17, +0.07], better on
  30%, median 1.65 vs 1.48, p90 3.50 vs 4.41; ensemble -0.28 [-0.41, -0.16] (48%); GPS 2 m -1.35 (81%); 5 m -3.26 (88%).
  So: level in the mean, MFP better on the typical deployment, the learned model with the lighter tail, clearly ahead
  under GPS noise. At 160k it was +0.17 (21%).

**Tone B1** (one environment, random layouts; the negative control; 160k finals 27 November, 3 seeds; theta 0.1,
2000 deployments):
- Context model 1.83 [1.73, 1.95] vs gate closed 1.85 [1.76, 1.97]; ensembles 1.73 / 1.74. Identical at 40 points and
  under every context manipulation (empty, foreign, permuted labels, label shift: prediction shift 0.000).
- Sensors lost 3 / 5 / 7: 2.69 / 4.88 / 31.8 vs 2.71 / 4.95 / 32.2.
- Exact-physics reference (reported either way, user decision): MFP given the true fixed environment 1.77 m; paired
  context model +0.07 [-0.01, +0.16], better on 62% of deployments (median 1.43 vs 1.46, p90 2.75 vs 3.00); ensemble
  -0.03 (79%).
- Trained on theta 0.1 only; theta 0.2 transits collapse (the tone mismatch, 13.32).

**Chirp B2** (one pinned layout, environments from the prior, positions known; 800 deployments; classical = physics
fit given the layout on the same transits, donors and noise draws; `budget_merge_b2c.log`,
`fin320_paired_b2c_eiv.log`):

| | Context model, 320k (final) | Ensemble | Context model, 160k | Gate closed, 320k | Classical LS | Classical EIV |
|---|---|---|---|---|---|---|
| Exact labels | **0.81** (0.07) | 0.68 | 1.19 (0.12) | 3.09 (0.13); ens. 2.92 | 1.42 (ranging floor 1.37-1.39) | = LS |
| GPS noise 2 m / 5 m | 0.93 / 1.34 | 0.81 / 1.19 | 1.31 / 1.67 | | 1.63 / 2.40 | 1.55 / 1.72 |
| 1 / 40 points | 1.30 / 0.70 | 1.06 / 0.60 | 1.66 / 1.13 | | 1.71 / 1.37 | |
| 3 / 5 / 7 sensors lost | 1.06 / 1.57 / 15.4 | | 1.56 / 2.16 / 11.3 | 3.67 / 4.52 / 15.5 | 1.77 / 2.32 / **5.56** | |
| Drift d3h1 / d10h3 | 0.96 / 1.85 | | 1.36 / 2.35 | | 1.63 / 2.90 | |

- Paired context - ablation: -2.28 [-2.36, -2.19], better on 100%.
- Paired vs classical (14 400 transits): exact labels vs LS -0.61 [-0.63, -0.60], closer on 99% of transits; GPS
  2 m vs EIV -0.62 (98%); GPS 5 m vs EIV -0.39 [-0.41, -0.37] (79%). Ensemble -0.74 / -0.75 / -0.53.
- Validation half 0.81 = test half 0.81. Random-start window 0.78; self-donor 1.30 / 0.81 / 0.70; no-drift copy 0.81.
  90% coverage 0.99 / 0.98 / 0.91 (over-covers with exact labels).
- 7 sensors lost: the 320k model is worse than the 160k one (15.4 vs 11.3) and level with the ablation, while the
  classical fit gets 5.56: the context advantage ends there on chirp (on tone B2 it holds at 7 lost, 31 vs 72).
- Realism caveat (13.30-13.31, re-checked 30 November): both range features sit on a 4.99 m grid (tap indices, no
  peak interpolation). Peak only, true positions and environment: LS 1.38, box likelihood 1.20 m. Both ranges read
  jointly (k = first arrival - peak in cells depends on where the arrival falls inside the cell): 0.42 m
  (`floor_check_joint.py`, a diagnostic). The 320k model (0.82 on the same transits) uses part of that sub-cell
  information, the 160k model (1.19) hardly any. So the margin over LS comes from a processing artifact that a real
  system would remove by interpolating the peak; the same features feed B3 / B3-env. Decided: option A (wording in
  the 30 November 12:30 log entry).

**B3** (chirp, random layouts, one known environment, sensor positions unknown; d96 transplant, 160k, 5 seeds; LS =
sensor positions fitted with the known environment, mirror resolved per sensor; ranging floor 2.82):

| Calibration points | 20 | 30 | 40 | 50 |
|---|---|---|---|---|
| Learned, 5-seed mean (sd) | 27.55 (0.59) | 5.86 (0.15) | 3.48 (0.09) | 3.05 (0.08) |
| Learned, 5-seed ensemble | 26.76 | 5.61 | 3.32 | 2.90 |
| LS, known environment | 18.18 | 4.67 | 3.49 | 3.21 |
| Paired / learned better on | +9.37 / 48% | +1.18 [+0.62, +1.75] / 76% | -0.01 [-0.21, +0.21] / 81% | -0.16 [-0.23, -0.05] / 80% |

| | Learned | LS | Paired | Learned better on |
|---|---|---|---|---|
| B3, extend when flagged (own sd > 10 m -> continue to 50 points; 12.7% of transits, 32.5 points on average; LS with its best rule at the same share) | **3.17** | 3.73 | -0.56 [-0.69, -0.43] | 88% |

GPS noise at 30 points: 2 m 7.55 vs LS 9.23 / EIV 8.58 (-1.03 vs EIV); 5 m 11.83 vs 22.19 / 18.80 (-6.97). Sensors
lost 3 / 5 at 30 points: 7.12 / 9.96 vs 5.90 / 7.80. The mean gap at 20-30 points comes from failed calibrations on
nearly straight calibration tracks (the single-Gaussian geometry head averages each sensor with its mirror image;
LS fails there too, half as often); on the other 80% of tracks the learned model is ahead (n30 3.15 vs 3.72).
What-if hybrid (LS fallback when the learned calibration residual is high): 3.75 vs LS 4.66 at 30 points; not in the
paper unless the user decides so.

**B3-env** (B3 layouts and transits x B2 environments, positions unknown; d96 transplant, 160k, 5 seeds; LS = fully
classical, positions and environment fitted; ranging floor 2.86):

| Calibration points | 20 | 30 | 40 | 50 |
|---|---|---|---|---|
| Learned, 5-seed mean (sd) | 23.57 (0.24) | 6.50 (0.19) | 4.39 (0.21) | 3.93 (0.23) |
| Learned, 5-seed ensemble | 22.74 | 6.10 | 4.07 | 3.60 |
| LS, positions and environment fitted | 25.43 | 6.56 | 4.29 | 3.69 |
| Paired / learned better on | -1.86 [-2.92, -0.86] / 63% | -0.06 [-0.37, +0.27] / 62% | +0.10 [-0.05, +0.27] / 51% | +0.24 [+0.15, +0.34] / 36% |

| | Learned | LS | Paired | Learned better on |
|---|---|---|---|---|
| B3-env, extend when flagged (as B3; 16.3% of transits, 33.3 points on average) | **4.22** | 4.73 | -0.51 [-0.59, -0.42] | 61% |

GPS noise at 30 points: 2 m 8.77 vs EIV 11.22 (-2.45); 5 m 13.04 vs 21.28 (-8.25). Sensors lost 3 / 5: 7.93 / 11.06
vs 8.11 / 10.87 (level). Median sensor-position error at 30 / 40 / 50 points 1.6 / 1.06 / 0.87 m; 90% coverage
0.93-0.95.

**Two-candidate add-on** (user decision 28 November: an add-on remedy for the straight-track ambiguity, not the basis
of the main tables; LS already resolves the mirror per sensor, so this is parity with LS, not extra information).
B3, 5 seeds (`mfin_paired_b3.log`, `mfin_b3_intervals.log`; 1 December 00:58), exact labels:

| Calibration points | 20 | 30 | 40 | 50 |
|---|---|---|---|---|
| Two candidates, 5-seed mean (sd) | **8.94** | **3.24** (0.10) | **2.97** (0.09) | **2.92** (0.08) |
| Two candidates, 5-seed ensemble | 8.49 | 3.01 | 2.76 | 2.71 |
| Main B3 model (single candidate), 5-seed mean | 27.55 | 5.86 | 3.48 | 3.05 |
| LS, known environment | 18.18 | 4.67 | 3.49 | 3.21 |
| Two candidates - LS / transits closer | -9.24 [-10.60, -7.97] / 77% | -1.44 [-1.84, -1.09] / 76% | -0.52 [-0.62, -0.45] / 73% | -0.29 [-0.33, -0.25] / 71% |

At 30 points: GPS 2 m 5.07 vs LS 9.23 / EIV 8.58 (-3.51 vs EIV, 69%); 5 m 9.68 vs 22.19 / 18.80 (-9.12, 58%) (main model
7.55 / 11.83). Sensors lost 3 / 5: 4.15 / 6.24 vs LS 5.90 / 7.80 (main model 7.12 / 9.96: the add-on turns this row from
behind to ahead). 90% coverage 0.95 (exact), 0.94-0.95 (GPS 2 m), 0.90 (GPS 5 m). Sensor-position error at 30 points median
0.28 / mean 0.80 m (main model 0.49 / 3.74), 90% interval covers 0.94. Validation / test halves at 30 points 3.34 / 3.13.
Failed transits (> 20 m) at 30 points 0.25% vs main 1.67% / LS 0.81% (straightest 20%: 1.03% vs 7.79% / 2.67%); at 20
points 3.55% vs 12.00% / 6.61% (`straight_mix2_b3.log`). Extend when flagged (own sd > 10 m, 5.4% of transits, catches
86% of failures): 2.99 vs LS 3.83 at 31.1 points on average, -0.84 [-0.97, -0.74], 93% of deployments
(`extend_mix2_b3.log`). Context-ablation controls (empty / permuted labels / foreign context): 540-720 m vs 3.2-3.4 m
(`mfin_b3_controls.log`). No handedness shortcut (28 November log entry).

B3-env, five two-candidate seeds 0, 1, 2, 3, 5 (user decision 1 December 22:50: seed 5 replaces seed 4, not converged;
`mfin_paired_b3e5.log`, `mfin_b3e5_intervals.log`; 2 December 00:58), exact labels, LS = positions and environment fitted:

| Calibration points | 20 | 30 | 40 | 50 |
|---|---|---|---|---|
| Two candidates, 5-seed mean (sd) | **12.86** | **4.89** (0.30) | **4.04** | 3.83 |
| Two candidates, 5-seed ensemble | 12.19 | 4.49 | 3.68 | 3.46 |
| Single candidate, 5-seed mean | 23.57 | 6.50 | 4.39 | 3.93 |
| LS, positions and environment fitted | 25.43 | 6.56 | 4.29 | **3.69** |
| Two candidates - LS / transits closer | -12.57 [-13.68, -11.54] / 63% | -1.67 [-1.93, -1.42] / 53% | -0.25 [-0.33, -0.17] / 45% | +0.13 [+0.08, +0.20] / 38% |

At 30 points: GPS 2 m 7.32 vs EIV 11.22 (-3.90 [-4.40, -3.42]); 5 m 12.23 vs 21.28 (-9.05 [-9.99, -8.16]). Sensors lost
3 / 5: 6.08 / 8.80 vs LS 8.11 / 10.87. 90% coverage 0.95 (exact), 0.88 (GPS 5 m). Sensor-position error median 1.15-1.25 m,
90% interval covers 0.93. Validation / test halves 4.96 / 4.82. Failed transits at 30 points 1.04% vs LS 2.75%. Extend when
flagged (11.8% of transits, catches 73% of failures): 4.10 vs LS 4.87 at 32.4 points, -0.77 [-0.84, -0.69], 66% of
deployments. AOR controls (`aor_controls_summary_b3em5.log`): noise x133, zero x132, target order x1.00, full order
x4.53 mean / x1.08 median. At 50 points LS leads (+0.13 m, closer on 62% of transits): the add-on's gain is in the
failure tail at 20-40 points, not at 50.

### Input-side control protocol (the AOR protocol; `aor_controls_summary.log`, eval seed 0)

Error ratio = control MAE / intact MAE on the same transits, mean (sd) over training seeds; context left intact.

| Benchmark | Context model | Noise | Zero | Target order | Full order | No-acoustics reference |
|---|---|---|---|---|---|---|
| Tone B2 (10 pts) | 1.30 m | x217 | x206 | x1.00 | x1.00 | 249 m |
| Tone B1+B2 | 2.35 m | x134 | x132 | x1.00 | x1.00 | 250 m |
| Tone B1 (theta 0.1) | 1.83 m | x160 | x154 | x1.00 | x1.00 | 252 m |
| Chirp B2 | 0.81 m | x343 | x336 | x1.00 | x1.00 | 249 m |
| B3 (30 pts) | 5.86 m | x110 | x109 | x1.00 | x4.50 mean, x1.08 median | 565 m |
| B3-env (30 pts) | 6.50 m | x100 | x99 | x1.00 | x2.97 mean, x1.08 median | 565 m |

- Ablations and bounds behave the same (x52-164, x126-222).
- Target order is exactly invariant (zero per-transit difference): target points are decoded independently, so a
  trajectory shortcut on the target track is impossible by construction. Full order on tone / chirp differs by
  rounding only (at most 0.08 m on one transit).
- B3 / B3-env full order: shuffling the calibration track flips the canonical frame (oriented from its first to its
  last point) on 21-25% of transits; the calibration track's time order is legitimate information, not a shortcut.
  The paper reports both numbers with that sentence.
- The data-side control (retraining without repeated trajectories) is met by design: own trajectories per deployment,
  calibration context from another transit.

### Strongest classical baselines in use

- **Tone**: strong-search MFP with the exact forward model (`scripts/eval/mfp/`, `b2_focal.py`): environment by
  focalization from the calibration points (h0, hr0, c, c2/c, k), ~1200 forward-model evaluations per fit. It takes
  noisy calibration positions as exact (a reviewer may ask for an EIV-style MFP). B1: MFP given the true fixed
  environment (exact-physics reference).
- **Chirp B2 / B3 / B3-env**: robust Levenberg-Marquardt least squares on the peak ranges with R = (1500 / c) x
  slant range (`classical_lm.py`, `geo_classical_env.py`, `classical_drop_b2.py`), fitting s = 1500 / c, dz and,
  when unknown, the sensor positions (mirror refit per sensor). EIV also treats the calibration positions as unknowns
  with a Gaussian prior around the GPS readings, told the true GPS sd. Run on the learned models' exact transits,
  donors and noise draws; paired with `paired_cmp.py`.
- **Excluded by the user (24 November, 13.31)**: the quantization-aware (box) likelihood for the chirp ranges: it
  models a processing artifact no real system would keep (baseline realism rule).
- **Weak baselines, do not cite**: linear multilateration on first arrivals (section 7), linear least-squares
  calibration (section 8, 13.13), robust trilateration with a bias curve on chirp B2 (4.25 m, 13.15), the weak-search
  MFP (13.5 m on B2).

### Decisions in force

- Model: the 2.57 M size for every final run, one size for every benchmark (tuned on tone B2); B3 models add the d96
  transplanted estimator (detached). The localizer keeps its context attention; no exact solver inside the model; soft
  environment head.
- Training budget: the budget rule and option 1 above (28 November); B1, B3, B3-env at 160k. No stabilized 320k reruns
  of the ablation or bound.
- Reporting: budgets in steps plus batch size, epochs in the appendix (30 November). Per-deployment means with
  deployment-bootstrap 95% intervals, paired differences, Wilcoxon + Holm for pairwise claims, Friedman only as an
  omnibus test, training-seed spread reported separately; validation and test halves pooled (the paper says that
  validation holds the outermost extrapolation).
- Signals: tone for B1, B2, B1+B2; chirp for chirp B2, B3, B3-env; no chirp B1. B1 trained and scored on theta 0.1
  only.
- Protocol: the calibration pass (another transit) is the main protocol, the same-transit fallback secondary. B3 /
  B3-env headline at 30 calibration points, the 20 / 30 / 40 / 50 curve as the main figure.
- Calibration-label noise U(0, 5) m in every final run (its cost on exact labels is not isolated; open issue 4
  wording).
- B1 MFP row reported either way, as the exact-physics reference for a known environment (27 November).
- Two-candidate geometry (1 December, replaces the 28 November "add-on only" decision): if B3-env holds, both rows go
  in the main B3 / B3-env tables, the two-candidate model as the learned row and the single-candidate model directly
  below as the ablation; LS unchanged. "Holds" (fixed before the B3-env suite, same rule as for B3): the 5-seed mean at
  30 points at least 10% below the single-candidate model (6.50 m) and not worse beyond seed noise at 40 / 50 points.
  Headline = 5-seed mean, not the ensemble. Text: one factual sentence that the second candidate was added after the
  single-Gaussian head was found to average mirror solutions on straight tracks, and that it matches LS's per-sensor
  mirror check (parity, not new information). If B3-env does not hold: B3 tables as above, B3-env stays single-candidate.
  1 December 22:50 (user decision): B3-env is reported like B3 with five two-candidate seeds 0, 1, 2, 3, 5 (seed 5 in
  place of seed 4, whose localizer had not converged in the budget: best val 6.81 vs 3.93-4.78). Outputs `mfin_b3e5_*`,
  `aorc_b3em5`; the 0-4 outputs `mfin_b3e_*` are kept on disk. The two-candidate model is the learned row on B3 and B3-env,
  the single-candidate model the ablation row below it.
- Tone depth drift: not in the finals; a separate tone B2 augmentation experiment later; drift is a limitation with
  the same-transit fallback as mitigation (24 November).
- Mismatch test: SNR conditions set aside; whether mismatch is reported is the user's decision.
- Chirp features: option A (30 November): ranges read at sample resolution are disclosed in the methods, one sentence
  in the chirp B2 results, floors in an appendix; no re-extraction or retraining. Measured wording, not self-deprecating.
- Timing measurements only on an idle machine (30 November).
- Baseline realism: classical baselines use real-practice methods only (box likelihood excluded).
- Learned prior + physics polish: at most a last-minute add-on.
- Run practice: diagnostics first, report before code changes, plan before long runs; `setsid nohup`; two training
  runs at a time on the GPU (a third, evaluation-only job only with the user's approval); never edit a running queue
  script in place.

### Withdrawn or superseded claims

| Claim | Where | Now |
|---|---|---|
| A no-context regressor matches the PFN; the context adds little on B2 | sections 5, 6, 10, 11 | undertraining: with the 80k recipe the context is worth 2.5-3 m on tone B2 (13.7) |
| The PFN's floor comes from its late conditioning | 13.3 | overturned by 13.5 and 13.7 (the recipe) |
| bfloat16 numbers (bound 1.29 / 1.33, "worth 2.3 m") | 13.1-13.8 | float32 is the reference (13.9) |
| C is the main model | 13.10 | the 2.57 M size for every final run (13.28) |
| The context halves the damage of sensor-position error | 13.12 | the untrained ablation's fragility; trained with it, both lose the same (13.12) |
| Learned B3 geometry beats classical calibration (30.1 m, about 4x) | 13.13 | weak baseline; robust LS beats it (13.15); current B3 picture above |
| C beats classical 3.5x on chirp B2 (4.25 m) | 13.15 | weak baseline; physics fit 1.41 m (13.16) |
| Label-noise augmentation is not needed for tone | 13.18 | in every final run (13.22) |
| The learned sensor estimator has a precision floor of about 5 m | 13.19, 13.27 | training length: at 160k steps the synthetic estimator matches least squares (13.29) |
| Gate-closed ablations converged at 80k | 13.20 | the chirp ablation went from 4.2 to 3.13 m at 160k (13.28) |
| The 2.57 M at 160k beats C | 13.24 | budget confound: C was never trained at 160k |
| Label-noise training costs nothing on exact labels | 13.28 | confounded with the budget; on B3-env it cost at 20 / 30 points (13.29) |
| Learned chirp model robust to sensor loss | 13.14 | classical 2-3x better with 7 lost (5.56 vs 11.3 at 160k, 15.4 at 320k) |
| On chirp the context buys little (pilot 2.91 m) | section 7, 13.11 | undertraining: 0.81 m with the context, 3.09 without (320k) |
| Tone: learned 5-8x better than MFP (13.5 m on B2) | 3.1, 13.17, 13.23 | weak MFP search; strong-search MFP is level (13.30, 26-29 November) |
| Tone B2: MFP ahead of the learned model at exact labels (+0.11, better on 25%) | 26 November | 160k models; the 320k model is ahead in the mean (-0.13) and level on the typical deployment (46%) |
| Chirp B2: learned 15-20% better than LS, explained by the quantized range error | 13.30, Current state of 24 November | 320k: 43% better (0.81 vs 1.42) and below the box-likelihood floor (1.18-1.20); explanation to re-check |
| Every doubling of the budget helps every model | 26 November | the tone ablation and bound and B3-env break down at 320k (training loss rises); the chirp ablation gains under 2% |
| B1+B2: pooling costs nothing on B2 (1.52 vs 1.54) | 26 November | true at 160k; at 320k 1.40 vs 1.30 |

### Closed issues of the 24 November review

1. Tone finals: done at 160k (25-27 November) and 320k (29 November) under the budget rule.
2. Tone MFP strengthened: done (strong search; full-set paired tests on B2, B1+B2 and B1).
3. Tone depth drift: decided, a later augmentation experiment.
4. Confounds: decided, no new runs; both claims reworded (label-noise cost not isolated; C not compared at equal
   budget).
5. AOR controls: done on every final (29-30 November). Chirp ranging floor: explained at 160k by quantization; the
   320k result reopens it (pending below).
6. Validation redrawn every epoch: fixed 24 November.
7. Arguments 3 and 4 of 13.23: **still open** ("one architecture for every signal" does not hold for B3; "calibrated
   out of the box" holds in distribution only: coverage collapses under drift, mismatch and SNR shifts, and chirp
   over-covers at 0.99).
8. B3 headline at 30 points: agreed.

### Pending (30 November)

**Running** (`queue_mix2_b3.sh`, log `queue_mix2_b3.log`): the two-candidate B3 suite is done (1 December 00:58, table
above); B3-env s0-2 trained, s3-4 training (s3 about 13:40, s4 about 17:30 on 1 December), then the B3-env suite
(about 19:30). Then the idle-machine timing (`queue_timing.sh`), then the add-on's AOR controls
(`queue_aor_controls.sh b3m b3em`, minutes).

**Essential runs left: none.** Every main-table number above is final.

**Decisions for the user:**
- Mismatch results (13.32, tone and chirp halves, at the 160k models): reported or not. If reported, rescore the
  learned side with the 320k models (about 1 h of GPU evaluation; MFP / LS sides unchanged).
- Argument 2 (chirp) rewording, now that option A is decided (chirp features disclosed, 30 November 12:30).
- Prominence of the two-candidate add-on: decided 1 December (Decisions in force); only the B3-env check is left.
- Extend-when-flagged rows (B3 / B3-env) and the LS-fallback hybrid what-if: main text, appendix or out.
- Footnotes: B1+B2 bound below the 320k context model; chirp 7-lost caveat.
- Rewording of arguments 3 and 4 (open issue 7): drafts in the 30 November 11:30 log entry, for the user to edit;
  arguments 1 and 2 need rewording too (1 is withdrawn as stated; a cost-based replacement needs the timing run).
- Tutor Claude Doc (results summary of 23 November) is out of date; update only with the user's go.

**Done 1 December:** inference timing (17:40, VALID, idle machine; numbers in argument 1's draft and the 1 December 18:20
log entry). Add-on AOR controls (18:28), B3-env seed 5 and the swapped-seed B3-env suite (2 December 00:58) also done.
**No runs are running or left** unless the user decides to report mismatch (about 1 h of GPU rescoring).

**Optional, not run:** extend
when flagged under GPS noise, an EIV-style MFP (reviewer-proofing the tone GPS-noise rows), the tone depth-drift
augmentation experiment.

**Writing:** the results sections can be drafted now with the numbers above; the two-candidate add-on slots in when
its seeds land.

- Tutor documents (Claude Docs): skeleton for discussion, 16 November, superseded
  (https://claude.ai/artifact/SM91P1B6C9pDVm16GvYTqz); results summary for the tutor, 23 November (out of date).

## 0. Where things live

| What | Where |
|---|---|
| Code (private) | this repository, `FernandoFS96/sensor-agnostic-localization-dev` |
| AOR paper code (public) | `FernandoFS96/sensor-agnostic-localization`, tag `v1.0` (= commit `9592356` here) |
| AOR manuscript | `paper_elsevier/main.tex` (not tracked; text removed during the reframe is in `paper_elsevier/reserved_for_followup.tex`) |
| Training runs | `output/hydra/training/<date>/<run name>/seed_<k>/` (`best.pt`, `train_log.csv`, `.hydra/overrides.yaml`) |
| Evaluation results | `output/eval_paper/<group>/results.csv` |
| Launch scripts | `scratch/context_diag/*.sh` (follow-up since 13 November: queues, logs beside them), `scratch/acoustic/*.sh` (follow-up before), `scratch/rescore/`, `scratch/ab_traj/`, `scratch/depth/` (AOR) |
| Diagnostics, classical baselines, synthetic pilot | `scratch/context_diag/*.py`; outputs `output/eval_paper/context_diag/` (pilot: `.../pilot/`, matched classical: `.../classical_b3_eiv/`) |
| Data generation | `scratch/gen_calib_env.sh` (B3-env), `scratch/gen_b1b2.sh` (B1+B2), checks `scratch/check_*.py`; deletion lists `scratch/data_cleanup/` |
| Python | `/home/fer/miniconda3/envs/torch/bin/python` |

Machine: desktop `nemo` (RTX 5080 16 GB, 64 cores, 125 GB RAM), reached over SSH.
Launch long jobs with `setsid nohup ... &` so they survive the session (a sweep
died once when a session ended). Two training runs saturate the GPU; a
development-set run holds about 55 GB of RAM.

## 1. Starting point and question

The AOR paper (control protocol for shortcut use; benchmarks B1 and B2; PFN
with the legacy spatial front end) ends with models around **20 m** MAE:
calibration-trained PFN 19.7 m on B1 and 19.2 m on B2 with calibration context.
The follow-up asks why the models stop there and how far a better model goes.
The AOR paper deliberately leaves out the new front end, the chirp signal model,
B3 and the MFP baselines; they are reserved for this paper.

> Update 24 November: the answer so far is in "Current state". The models were
> undertrained (13.7); the context is essential where the environment is
> unknown, and the learned models' margin over strong classical baselines
> depends on the signal (tone large, chirp small, B3 negative).

## 2. Datasets and evaluation protocol

| Dataset | Path | Deployments | Trajectories each | Signal | Notes |
|---|---|---|---|---|---|
| Development set, shared | `data/random_task/hermite_shared/processed/geometry_split` | 200 (160/20/20) | 400, shared | tone | split `splits/dev.json`; raw of sets 03-199 deleted 20 Nov (13.26) |
| Development set, distinct | `data/random_task/hermite_distinct/processed_common/geometry_split` | 200 | 400, own | tone | same split; same deletion |
| B1 (unseen layouts) | `data/pfn10kd/hermite_distinct/processed/geometry_split` | 10 000 (8000/1000/1000) | 3 | tone, theta 0.1/0.2 | `splits/b1.json` |
| B2 (unseen environments) | `data/pathD/hermite_distinct/processed/geometry_split` | 4000 (3200/400/400) | 6 | tone, theta 0.1 | pinned array; `splits/b2.json` |
| Chirp B2 | `data/pathD_chirp/hermite_distinct/processed_delay/geometry_split` | 4000 | 6 | chirp | same layout, environments, trajectories and split as B2; raw 55 GB kept; finals done (13.28) |
| B1+B2 (unseen layouts and environments, positions known) | `data/b1b2/` (cells `g8000_t6`, `g16000_t6`) | 20 000 (16 000/2 000/2 000) | 6 | tone, theta 0.1 | B1's layout recipe x B2's environment prior; generated 19 Nov (13.19), raw 91 GB |
| Drift copies (evaluation only) | `data/drift/{pathD,pathD_chirp}_{d0,d3h1,d10h3}`, tone `pathD_{c3,c10,h1,h3}` | B2 held-out | 6 | tone / chirp | calibration pass under a shifted sound speed and / or depth (13.21, 13.25); val / test only, training splits deleted |
| B3 (unknown positions) | `data/calib_10k/` (`cells/g<deploy>_t<traj>`, `hermite_distinct/processed_delay`) | up to 8000 | 10 or 50 | chirp | raw 1.12 TB kept; config `config/data/calib_bb.yaml` still points to the old path `data/random_task_bb` |
| B3-env (unknown positions, varying environments) | `data/calib_env/` (`cells/g<deploy>_t<traj>`, `hermite_distinct/processed_delay/geometry_split`) | 20 000 (16 000/2 000/2 000) | 20 | chirp | B3 layouts and transits x B2 environment prior; generated 18 Nov 2026 (section 13.16), raw float32 450 GB kept |
| Synthetic geometry tasks (pilot) | `output/eval_paper/context_diag/pilot/` (`geom_pool.npz`, `test_tasks_*.npz`) | 720 000 training geometries of B3 / B3-env | - | slant-range model | tasks drawn on the fly by `pilot_geom.py` (13.19, 13.27, 13.29) |

Signals:
- **Tone** (B1, B2, development set): a single tone over 10–20 kHz at 50 Hz, 201 samples per sensor, SNR 10 dB. Each record is referenced to its own sensor's direct arrival, so arrival-time differences between sensors are absent; the record has effective rank about 2.
- **Chirp** (B3, B2 pilot): `signal_type=chirp absolute_delay=true matched_filter=true`, B = 300 Hz, df = 0.5 Hz (601 taps, about 5 m per tap), `signal_n=2048`; processed into 4 delay features per sensor (`process_data.py --delay-features --delay-df 0.5`): first-arrival range, strongest-arrival range, log peak amplitude, delay spread.

B2 environment prior (uniform): water depth 30–120 m, sound speed 1470–1540 m/s,
bottom speed 0.70–0.95 times that, spreading 1.4–2.0, receiver height 1–5 m,
source at the surface.

Evaluation conventions:
- **Calibration context** (`scripts/eval/eval_calibration.py`): the context is the first 10 points of *another* transit of the same deployment and theta; all 50 points of the target transit are scored. This is the default for the new PFN results below.
- **Prefix context** (`scripts/eval/eval_suite.py`, AOR tables): the first 10 points of the same transit are the context; points 11–50 are scored.
- MFP and the regressor are scored on points 11–50, all held-out transits.
- The held-out pool is the validation and test halves together (the validation half also selects the checkpoint). In B1 and the development set, the validation half holds the arrays farthest from the training ring; scored on the test half alone, no B2 error moves by more than 0.3 m. Re-measured 20 November (13.24): on tone and chirp B2 val = test; on the random-layout benchmarks val is the harder half (B1+B2 +0.6 to +1.1 m, B3 n = 30 +1.8), so pooling is conservative.
- Since 16 November all numbers are float32 (13.9). Context models trained with `sample_mode=window` are also scored with a random-start window (`--ctx-start random`). Classical baselines run on the learned models' exact transits, donors and noise draws; per-transit files (`--save-per-transit`) feed `split_check.py` and `paired_cmp.py` (deployment bootstrap, Wilcoxon, Holm; 13.22).
- B3 / B3-env: calibration sizes 20 / 30 / 40 / 50 (consecutive points of another transit from its first point); 10 points cannot place the sensors for any method.

## 3. Diagnosis: the front end was the bottleneck

### 3.1 Matched-field processing (`scripts/eval/mfp/`, results in `output/eval_paper/mfp/`)

The MFP uses the same noisy records with the exact forward model.

| Setting | MAE (m) |
|---|---|
| B1, true environment, 2000 held-out deployments | **3.80** (interp 2.87, extrap 4.74; median point 1.0) |
| B1 subset of 500: true environment / theta unknown | 4.06 / 4.24 |
| B1 subset: level only / level demeaned | 5.74 / 13.13 |
| B1 subset: sensor positions off by 2 m | 6.34 |
| B1 subset: c + 15 m/s / depth + 2.5 m | 16.5 / 19.3 |
| B1 subset: all three errors combined | 36.5 |
| B1, 3 / 5 / 7 sensors lost (true / combined errors) | 5.4 / 8.2 / 34.2 and 41.6 / 50.8 / 96.9 |
| **B2, true environment** | **1.11** |
| B2, environment fitted from 10 calibration points (focalization) | **13.51** (median point 2.23; 68% within 5 m; deep 7.88, shallow 19.45) |
| B2, nominal environment (center of the prior) | 181.1 |

Focalization fits (h0, hr0, c, c2/c, k) with random search plus Nelder-Mead;
median fit errors are 1.4 m depth and 11.6 m/s sound speed. A stronger search
would lower its error. The nominal-environment and combined-error rows deny MFP
information the networks have, so they are not fair head-to-heads.

> Update 24 November: MFP is still the only tone baseline; B1+B2 focalization
> gives 16.98 m (13.19); 5 m calibration-label noise barely moves it (12.81,
> 13.18). The stronger search above has not been tried (open issue 2).

### 3.2 No-context regressor (`scripts/eval/acoustic_regressor.py`)

A sensor-set transformer maps one point's 10 sensor records (plus centered
sensor positions) to the source position, with no context. Results in
`output/eval_paper/baselines/{b1,b2}/results_acoustic_<tag>.csv`.

| Tag | Setting | MAE (m), points 11–50 |
|---|---|---|
| `raw` | B1, raw records | **3.01** (interp 2.35, extrap 3.67; 86% within 5 m) |
| `raw_s1` | second seed | 3.02 |
| `tone` | B1, tone features | 3.05 |
| `tone` (b2) | B2, environment not given | **4.53** (all 50 points: 3.88) |

Raw records and tone features give the same result, so the input format is not
the problem. The regressor also beats MFP with focalization on B2 by about 3.5x.

> Update 24 November: the no-context control used now is the gate-closed
> ablation of the context model (same network and recipe, 13.6-13.7); the tone
> regressor in its own trainer is 3.55 / 3.52 m on B2 in float32 (13.9).

### 3.3 Front-end factorial (B1 regressor, points 11–50)

| Tag | Front end | MAE (m) |
|---|---|---|
| `raw_npenc` | legacy `SpatialEncoder` + MLP head | 23.16 |
| `raw_npenc_cent` | legacy + centroid frame | 13.28 |
| `raw_stack5_pos` | new encoder with the five old design choices, old position handling | 12.75 |
| `raw_stack5` | same, new position handling | 7.78 |
| `tone_npos` | new encoder, old position handling (Fourier code of absolute positions) | 3.92 |
| `raw` | new encoder, new position handling | **3.01** |

Leave-one-out from the 3.01 m baseline: no feed-forward 3.84 (1.77 M parameters),
3 layers 3.32, width 128 3.23 (1.25 M), attention pooling 3.02, linear tokenizer
3.02. There is no single main factor; the effects interact. The legacy token
projection is a single linear layer with no activation.

> Checked against the logs 25 November: the two stack5 tags were swapped in this
> table (values and descriptions were right; fixed). The legacy `SpatialEncoder`
> always applies its own Fourier code, so `raw_npenc_cent` (13.28) is the Fourier
> code of centroid-relative positions with rotations; old position handling =
> Fourier code + absolute frame + translation augmentation, new = raw coordinates +
> centroid frame + rotation augmentation. As a 3 x 2 grid (rows: AOR encoder / new
> encoder with the five AOR choices / new encoder; columns: old / new position
> handling): 23.16 / 13.28, 12.75 / 7.78, 3.92 / 3.01. The Fourier code alone was
> never isolated in any encoder.

Lighter regressors (B1, all / extrap): width 256 × 6 layers (4.92 M) 3.01 / 3.67;
128 × 6 (1.25 M) 3.23 / 3.89; 128 × 3 (0.65 M) 3.77 / 4.46; 96 × 4 (0.49 M)
3.73 / 4.43; 64 × 6 (0.32 M) 3.69 / 4.37.

## 4. The new model

> Update 24 November: this is the set-encoder PFN of 13 November ("original
> PFN" in the log). The main model is now the lean `ctxreg` (13.5-13.10) at
> 2.57 M (13.14, 13.28). The "fixdrop" recipe below (lr 1e-4, 200 epochs at
> the default batch) is superseded by the 80k recipe (13.7) and the final
> recipe ("Current state"); bfloat16 autocast by a float32 head and float32
> evaluation (13.9). The set encoder and the centroid frame are unchanged.

Code: `SensorSetEncoder` in `src/models/anp.py` (`model.spatial.encoder=set`),
`CentroidFrame` in `src/models/frame.py` (`model.frame=centroid`), both wired
through `src/models/registry.py`. Configs: `config/model/spatial_pfn_set.yaml`
and `spatial_cnp_set.yaml`. The legacy encoder stays the default, and legacy
checkpoints load unchanged.

Design: per-sensor MLP tokens of (record, centered position); 6 pre-norm
transformer layers across the sensors, width 256, 8 heads, with feed-forward
blocks; a readout token; positions relative to the array centroid
(`set_pos_scale` 100 m); labels in the centroid frame; bfloat16 autocast.
6.1 M parameters in the PFN.

**Training recipe ("fixdrop")**, used for every result below unless stated:
```bash
python scripts/train/train_np_geometry.py model=spatial_pfn_set model.readout=joint \
  data.data_dir=<dataset> data.max_train_geometries=null data.max_train_trajectories=null \
  data.max_val_trajectories=null data.rot_aug=true data.context.per_sample=true \
  data.context.calibration=true data.sensor_drop.mode=bernoulli \
  training.epochs=200 training.lr=1e-4 seed=<k> exp_name=<run name>
```
`spatial_pfn_set.yaml` sets `var_floor_phys: 0.01` (0.1 m sd). The earlier
floor (1e-3 in normalized units, a 6 m sd at the 193 m label scale) was binding
and made the model overconfident. Sensor dropout defaults: p 0.3, at least 3
sensors kept. Launch scripts: `scratch/acoustic/run_pfnset_b1.sh`,
`run_pfnset_b2.sh`, `run_pfnset_b2_fixdrop.sh`, `run_pfnset_dev.sh`.

Evaluation:
```bash
python scripts/eval/eval_calibration.py --data-dir <dataset> --models pfn=<run>/best.pt \
  --out-dir output/eval_paper/<group> [--drop k] [--pos-err m] [--n-ctx n]
```

## 5. Results of the new PFN (calibration context, all 50 points)

> Update 24 November: old recipe, undertrained. With the 80k recipe the same
> PFN gives 1.81 / 1.75 m on B2 (float32, 13.9); current numbers per benchmark
> are in "Current state". The size sweep below is superseded by the `ctxreg`
> sweep of 13.14.

| Dataset | Run (seeds) | MAE (m) | Old model | Group |
|---|---|---|---|---|
| Development set, distinct | `AB_dist_pfnset` (s0) | **1.99**; noise ratio 173.9; one context fix suffices; 1.77–1.98 under calibration context | S-AttnCNP 20.31 (prefix); 22–24 calibration | `ab_distinct_pfnset`, `dev_distinct_calibctx` |
| B1 | `CL_B_pfnset_d256_l6` (s0) | **3.72**; 3 / 5 / 7 sensors lost 5.3 / 9.7 / 49 | PFN 19.70; lost 29.0 / 47.6 / 110.4 | `b1_pfn_size_sweep_drop{0,3,5,7}` |
| B1, before the floor fix, no dropout | `CL_B_pfnset` (s0) | 3.73 (best checkpoint; last 3.48) | | `b1_calibctx_set` |
| B2 | `PD_B_pfnset_fixdrop` (s0, s1) | **4.14 / 3.90**; lost 7.19 / 18.05 / 87.16; 90% coverage 0.96 / 0.94 / 0.93 | PFN 19.23; lost 38 / 100 / 217, overconfident | `b2_calibctx_set_drop{0,3,5,7}` |
| B2, before the floor fix, no dropout | `PD_B_pfnset` (s0) | 4.80 | | `b2_calibctx_set` |

- **Context size** (B2, before the floor fix): 2 / 10 / 40 context points give 6.14 / 4.80 / 4.63 m. On B1 the context adds nothing (`b1_calibctx_set_n2`, `_n40`).
- **The AOR paper's deep-water penalty disappears** with the new front end.

### Size sweeps (fixdrop recipe; all 50 points)

| Width × layers | Parameters | B2 run → MAE | B1 run → MAE |
|---|---|---|---|
| 128 × 6 | 2.47 M | `PD_B_pfnset_d128` → 6.71 | `CL_B_pfnset_d128_l6` → 4.41 |
| 256 × 3 | 3.74 M | `PD_B_pfnset_d256_l3` → 6.20 | `CL_B_pfnset_d256_l3` → 4.40 |
| 192 × 6 | 3.99 M | `PD_B_pfnset_d192_l6` → 4.83 | `CL_B_pfnset_d192_l6` → 3.95 |
| **256 × 6** | **6.11 M** | `PD_B_pfnset_fixdrop` → **4.14 / 3.90** | `CL_B_pfnset_d256_l6` → **3.72** |
| 384 × 6 | 12.15 M | `PD_B_pfnset_d384_l6` → 4.18 | not run |

Keep 256 × 6; depth matters more than width. The PFN is far more sensitive to
width than the regressor (+2.6 m against +0.2 m at width 128). Seed noise on B2
is about 0.25 m. Groups: `{b1,b2}_pfn_size_sweep_drop{0,3,5,7}`.

## 6. Robustness and the value of the context

> Update 24 November: "a no-context regressor matches or beats the PFN" was
> undertraining (13.7). The position-error reading holds for tone with the new
> models too (13.12), but on chirp B3 the context does correct positions
> (13.13).

- **The regressor with the PFN's recipe** (B2, all 50 points; tags `tone_nll`, `tone_nll_drop`): NLL loss 3.75 m; NLL plus sensor dropout **3.62 m**, with 3 / 5 / 7 sensors lost 5.81 / 12.45 / 68.78 m, calibrated. A no-context regressor matches or beats the PFN.
- **Sensor-position error** (`PD_B_pfnset_poserr`, trained with `data.sensor_pos_err_m=6`; group `b2_poserr`; regressor tag `tone_nll_drop_poserr`):

  | Position error at test | 0 m | 2 m | 5 m | 8 m |
  |---|---|---|---|---|
  | PFN trained with position error | 4.19 | 4.84 | 7.21 | 10.26 |
  | PFN, fixdrop recipe | 4.14 | 5.07 | 8.17 | 11.93 |
  | Regressor trained with position error | 4.12 | 5.00 | 7.51 | — |

  Context size 1 / 10 / 40 at 0 m error: 4.93 / 4.19 / 4.18; at 5 m: 7.79 / 7.21 / 7.13. The context gain (about 0.7 m) is the same with and without the error, so **the context does not correct position errors**. Training with position error fixes calibration at 5 m (coverage 50/90/95%: 0.57 / 0.91 / 0.95, against 0.34 / 0.71 / 0.79).
- **Context-value check** (B2 regressor): the per-deployment mean residual is only 4% of the squared error (per transit 14%). Subtracting it using 10 fixes of another transit makes things slightly worse (3.62 → 3.68 m; affine correction 3.90).

## 7. Signal model: chirp pilot on B2

> Update 24 November: superseded. With the 80k recipe C gives 1.19 / 1.27 m
> (13.11); the final 2.57 M 1.19 m, ensemble 1.11 (13.28). The classical
> multilateration below is a weak baseline; the physics fit gives 1.41 m
> (13.16). Chirp is used for chirp B2 and B3 only (13.14).

Run `PD_B_pfnset_chirp` (s0, fixdrop recipe), launched by
`scratch/acoustic/run_queue_pilot.sh`; groups `b2_chirp_pilot_drop{0,3,5,7}`.

| | Chirp | Tone |
|---|---|---|
| New PFN | **2.97 m** (points 11–50: 3.02) | 4.14 / 3.90 |
| 3 / 5 / 7 sensors lost | **3.5 / 4.4 / 26.5** | 7.2 / 18.1 / 87 |
| 90% coverage | 0.95 | 0.96 |

Classical linear multilateration on first-arrival ranges
(`scratch/acoustic/pilot_chirp_classical.py`, group `b2_chirp_pilot_classical`,
points 11–50): true sound speed 10.45 m, nominal 13.37, calibrated 10.05. The
solver is basic and the ranges are quantized to about 5 m.

Cost of moving every result to chirp: about 1 day of data generation and
1.5–2 weeks of GPU (85–100 runs). Disk: 968 GB free after the cleanup.

## 8. B3: unknown sensor positions

> Update 24 November: superseded by 13.13-13.29. The classical numbers below
> are weak baselines (robust classical calibration: 0.69 m median sensor error,
> 3.5 m localization at 40 points, 13.15). Design (A) was built as the learned
> geometry stage G (13.13); current B3 / B3-env results are in "Current state".

Old models (legacy front end) plateau around **100 m**; groups
`b3_g<deploy>_t<traj>`.

| Method | Result |
|---|---|
| Plain MLP given the true positions | 27 m (19 m in the centroid frame) |
| Classical geometry from calibration points (`scripts/eval/b3_classical.py`, group `b3_classical`): 40 scattered / 40 contiguous / 10 contiguous | 9.9 / 11.4 / 606 m (median sensor-position error) |
| Classical source localization with the true positions / with calibrated positions (40 points) | 21.1 / 61.4 m |

Diagnosis: the legacy Fourier code memorizes layouts (60 m with raw positions
against 194 m with the Fourier code in a probe); a single linear layer per
sensor underfits (66 m training error); the B3 runs used no translation
augmentation. Old run costs: position-aware about 10 h per seed,
position-free about 3 h per seed.

Two designs, neither run yet:
- **(A) Two stages:** estimate the sensor positions from the calibration
  transit, then a PFN trained with position noise.
- **(B) Joint attention over points and sensors** (axial), in the centroid frame
  of the calibration sources.

The first step either way: the new PFN on B3 data given the true geometry, as
an upper bound.

## 9. Related results carried over from the AOR work

- **Trajectory-only network** (`scripts/eval/trajectory_baseline.py`; 10 context
  positions, no acoustics): B1 24.18, B2 24.06, development set 24.26 (distinct)
  and 25.55 m (shared); with 5 context points 21.5 m. The Hermite trajectories
  are exact cubics in the point index (knots at points 17 and 34), so the
  context determines the first segment and the next knot. Not in the AOR paper.
- **Old models under calibration context**: PFN 19.70 / 19.23 (B1 / B2),
  S-AttnCNP 28.39 / 24.38, S-RecCNP 45.21 / 49.26. Under calibration context,
  the AOR paper's "recurrent model better in deep water" result does not hold
  (B2 deep: PFN 47.5 against S-RecCNP 52.8).
- **MaNGO** (Dahlinger et al., NeurIPS 2025) also subtracts the mean node
  position: the same idea as the centroid frame. Cite and credit it.

## 10. The open problem: what does the context buy?

**Answered in sections 13.7 and 13.8 (15–16 November 2026):** the context models were undertrained. With the regressor's
budget the PFN reaches 1.8 m and the attention variant 1.7 m on B2 against 4.2 m without context; on B1 the context has
nothing to infer. The text below is the earlier state.

> Status of the candidates below (24 November): (1) B3 was run (13.13-13.29):
> the context supplies the geometry, but classical geometry wins with exact
> labels; (2) per-sensor position errors on tone B2 (13.12): the context does
> not correct them; (3) not run; (4) sound-speed and depth drift between the
> calibration pass and the targets (13.24, 13.26): harmless on chirp, harmful
> on tone (depth); (5) no real data available.

A no-context regressor with the same front end and recipe matches or beats the
PFN; the context adds little on B2 and nothing on B1, and it does not correct
position errors. As it stands, the honest headline is "a much better front end
(and signal model)", not "the PFN beats regressors".

For the PFN to be the point of the paper, it needs a setting where the context
is essential. Candidates:
1. **B3 (unknown sensor positions)**: the geometry must be inferred from the
   calibration transit. The natural candidate.
2. Per-sensor position or gain errors built into the training prior.
3. Environments outside the training range (train shallow, test deep).
4. Clock or sound-speed errors.
5. A simulation-to-real gap.

## 11. How solid each result is (24 November)

- **Solid** (several seeds, matched baselines, intervals): the chirp B2 finals
  (model and ablation, 3 seeds each; matched classical and EIV; bootstrap
  intervals); the B3 / B3-env finals (5 seeds; matched classical and EIV;
  paired tests); tone B2 at 80k (two seeds per model, seed spread 0.04-0.12 m);
  the B1 negative control (two seeds, every context manipulation); the
  classical audits (13.15-13.18, 13.22, 13.29); the front-end diagnosis of
  section 3.
- **One seed**: the 2.57 M at 160k on tone B2 (1.48 m); C on B1+B2; the B3-env
  environment head; the synthetic pilot runs and the pilot size sweep; the
  transplant runs (in training).
- **Not at the final recipe**: every tone number (B2, B1+B2, B1), including the
  gate-closed ablation and the true-environment bound.
- **Seed-unstable**: the gate-closed ablation on chirp (2.82 / 3.70 / 2.88 m at
  160k; 2.86 / 4.01 / 4.05 for the 4.92 M at 80k); the B3 finals are bimodal
  (7.7-8.0 against 11.5-12.0 m at 30 points).
- **Not audited**: tone MFP focalization (open issue 2).

The 13 November version: solid = the diagnosis, the size choice and the B2
tone result (two seeds); one seed = the new PFN on B1 and the development set,
the chirp pilot, sensor loss, position error and the size sweep.

## 12. Next steps (24 November)

The current plan is "Current state: Open issues" and "Running and next". The
13 November list, with its status:
1. Decide the paper's claim: settled in effect ("where learning pays", per
   signal; "Current state").
2. Core retrain of the new PFN and S-AttnCNP: replaced by the final runs of the
   2.57 M model and its ablation; the AOR models are not retrained with the new
   front end (not in the current plan).
3. Chirp for all benchmarks: decided against (18 November, 13.14): tone for
   B1 / B2 / B1+B2, chirp for chirp B2 and B3.
4. B3: done (13.13-13.29); transplant in training.
5. Stronger classical baselines: done for chirp (physics fit and EIV,
   13.15-13.29); open for tone MFP (open issue 2).
6. Figures and tables: no follow-up figure or table work in the log yet. The AOR scripts in `paper/scripts/` read
   `output/eval_paper/`; the removed MFP and B3 table code is in the history of
   `paper/scripts/make_tables.py` before the AOR release (and in
   `paper_elsevier/reserved_for_followup.tex` for the text).

## 13. Context diagnostics (13 November 2026)

Question of section 10: why does the context not pay off, and can it? Scripts in
`scratch/context_diag/` (logs beside them), outputs in
`output/eval_paper/context_diag/`. Nothing in `src/` or `scripts/` was changed.
All numbers are MAE in meters over all 50 points of the held-out transits,
calibration context, unless stated.

From 13.5 onwards this section is the dated log of all follow-up work, in
order. Readings later withdrawn carry a "> Superseded" note; the full list is
in "Current state".

### 13.1 Upper bound: the environment is worth 2.3 m on B2

> Superseded: bfloat16 numbers. In float32 the bound is 1.13 / 1.17 m (13.9).

`regressor_env.py`: the no-context regressor (tone features, NLL, sensor
dropout, 80k steps) with the true environment (h0, hr0, c, c2/c, k) appended to
every sensor token. Checkpoints `baselines/b2/acoustic_tone_nll_drop_env{,_s1}.pt`.

| B2 | All 50 | 3 / 5 / 7 sensors lost | Range from centroid 0–100 / 100–200 / 200–300 / 300–400 / >400 m |
|---|---|---|---|
| Regressor, environment-blind | 3.62 | 5.81 / 12.45 / 68.8 | 0.57 / 1.05 / 1.88 / 4.30 / 10.53 |
| Regressor, true environment (s0, s1) | **1.29, 1.33** | 1.80 / 3.55 / 31.2 | 0.40 / 0.48 / 0.76 / 1.27 / 3.61 |
| PFN `PD_B_pfnset_fixdrop` (s0, s1) | 4.14, 3.90 | 7.2 / 18.1 / 87 | 4.66 / 3.12 / 3.01 / 3.40 / 7.44 (s0) |
| PFN + blind regressor, fused by predicted variance | 2.43, 2.41 | | 0.56 / 0.98 / 1.57 / 2.83 / 6.21 |

The bound is for an exact environment and the oracle regressor is very
sensitive to it (`env_sensitivity.log`): it falls back to the blind
regressor's 3.6 m with an error of about 0.8 m in depth, 10 m/s in sound speed,
0.02 in the spreading factor or 0.8 m in receiver height (the bottom speed does
not matter). Fusion controls (`fusion.log`): two regressors fused 3.51, two PFN
seeds 3.46, so the 2.4 m is not an ensembling effect; fusing the PFN with the
true-environment regressor adds nothing (1.31), so what the PFN adds to the
blind regressor is environment information.

### 13.2 What the trained PFN does with its context (`ctx_controls.py`)

| Context given to the PFN | B2 (s0, s1) | B1 (`CL_B_pfnset_d256_l6`) |
|---|---|---|
| Calibration, 10 points | 4.14, 3.90 | 3.72 |
| 1 / 2 / 5 / 20 / 40 points | 4.87 / 4.45 / 4.21 / 4.11 / 4.12 (s0) | 3.72 at 1, 2 and 40 |
| 10 points of the target transit itself (prefix / interleaved) | 4.10 / 4.21 | 3.71 / 3.71 |
| Attention to the context switched off | 67.5, 66.1 | 4.17 |
| Context labels permuted among the 10 points | 7.74, 7.48 | 3.72 |
| Labels of another deployment's transit | 44.0, 43.6 | 4.12 |
| Context acoustics replaced by noise | 64.6, 119.2 | 7.01 |
| Context of another deployment | 85.3, 83.3 | 6.38 |
| Context labels shifted by 10 m: share passed to the predictions | 0.375, 0.380 | 0.014 |
| No-context regressor, same transits | 3.62 (median point 1.52; PFN 3.00) | 2.88 (raw; median 1.17; PFN 1.59) |

- **B1: the PFN ignores its context** and is a slightly worse regressor
  (residual correlation with the regressor 0.69). The environment is fixed, so
  there is nothing for the context to supply.
- **B2: the PFN depends on its context completely and uses it to resolve the
  water depth.** With another deployment's context (same array, other
  environment) the error is explained by the depth difference (R² 0.72; 24 m in
  the closest decile of depth difference, 153 m in the farthest quartile); the
  other four parameters have no effect.
- **Its front end does not localize on its own.** An MLP probe on the frozen
  per-point encoder output (`probe_frontend.py`) reaches 9.04 / 8.81 m (linear
  15 m); the regressor gets 3.62 m from the same single point. The PFN decodes
  positions relative to the context, at a flat 3 to 4.7 m at every range, and loses the
  0.6 to 1.9 m accuracy the regressor has inside 300 m (62% of the points).
  Beyond 300 m the PFN is better than the blind regressor.
- The gain from more context points is uniform over the points (about 0.7 m
  from 1 to 10, nothing after), with no dependence on the distance to the
  context labels.
- **No memorization**: on 400 training deployments the PFN scores 3.91 / 3.69
  and the regressor 3.54 (held-out 4.14 / 3.90 and 3.62). Both underfit.

### 13.3 Reading

> Superseded: overturned in 13.5 (early conditioning reproduces the PFN) and
> 13.7 (the floor was the training recipe).

On B2 the context has 2.3 m to give and the PFN reaches the information (the
fusion shows it), but its design consults the context only after each point has
been compressed by a context-blind front end, and pays with a 3 m floor. On B1
the gap to the regressor (0.85 m) is a training or capacity cost, not a context
effect. Open confound: the B2 regressor reads tone features and the PFN raw
records (equal for the regressor on B1, not checked on B2).

### 13.4 Input-format and seed controls for the B2 regressor

Same recipe as `tone_nll_drop` (NLL, sensor dropout 0.3, 80k steps); logs
`scratch/context_diag/train_b2_{raw_nll_drop,tone_nll_drop_s1}.log`.

| B2 regressor | All 50 | Points 11–50 | 3 / 5 / 7 sensors lost |
|---|---|---|---|
| `tone_nll_drop` (seed 0) | 3.62 | 4.29 | 5.81 / 12.45 / 68.8 |
| `tone_nll_drop_s1` | 3.60 | 4.25 | 5.75 / 12.20 / 67.1 |
| `raw_nll_drop` (raw records, as the NPs read) | 3.88 | 4.50 | 6.07 / 12.56 / 67.8 |

The regressor's seed noise is negligible (0.02 m). On B2 the raw records cost
0.26 m against the tone features (on B1 they were equal), so the fair
no-context reference for the raw-input PFN (4.14 / 3.90) is 3.88 m, not 3.62:
most of the PFN's deficit in the mean is the input format. Its error profile
is still different (flat floor near the array, better far away; section 13.2).

### 13.5 Context-conditioned regressor (`ctxreg`, new opt-in architecture)

`src/models/ctxreg.py`, `config/model/spatial_ctxreg.yaml` (registered in
`registry.py` and in the trainer's list of split architectures). A sensor-set
regressor (256 × 6) whose sensor tokens receive a deployment embedding through a
zero-initialized gate; the embedding comes from a second sensor-set encoder that
reads each context point with its label, followed by a 2-layer transformer over
the context points. It is a CNP with early conditioning (11.4 M parameters).
`spatial.ctx_mode=attn` replaces the summary by per-target attention to the
context tokens before every encoder layer (PFN-like, 12.9 M);
`spatial.ctx_gate=false` removes the context branch. 10% of the training samples
have their context hidden (`ctx_drop`). Launch: `scratch/context_diag/run_ctxreg_b2.sh
<seed> <name> [overrides]` (the B2 PFN recipe with `model=spatial_ctxreg`);
evaluation `eval_ctxreg_b2.sh`; queue `chain_b2.sh`.

Summary mode, `PD_B_ctxreg` (s0, s1), B2, all 50 points (`b2_ctxreg.log`,
`b2_ctxreg_drop{0,3,5,7}/`):

| | `ctxreg` summary | PFN `PD_B_pfnset_fixdrop` | Regressor raw / tone |
|---|---|---|---|
| Calibration, 10 points | 4.11, 3.90 | 4.14, 3.90 | 3.88 / 3.62 |
| Median point | 2.83, 2.71 | 3.00, 2.85 | 2.33 (11–50) / 1.52 |
| 1 / 2 / 5 / 20 / 40 points (s0) | 6.34 / 5.21 / 4.42 / 3.97 / 3.87 | 4.87 / 4.45 / 4.21 / 4.11 / 4.12 | |
| Range 0–100 / 100–200 / 200–300 / 300–400 / >400 m (s0) | 3.95 / 2.76 / 2.88 / 3.36 / 8.41 | 4.66 / 3.12 / 3.01 / 3.40 / 7.44 | tone: 0.57 / 1.05 / 1.88 / 4.30 / 10.53 |
| 3 / 5 / 7 sensors lost | 6.4 / 13.7 / 65.6 | 7.2 / 18.1 / 87 | raw: 6.1 / 12.6 / 67.8 |
| Empty context | 23.4, 23.9 | (67 with attention off) | |
| Labels permuted / other deployment's context | 18.7, 18.0 / 160, 163 | 7.7, 7.5 / 85, 83 | |
| Share of a 10 m label shift passed on | 0.34, 0.35 | 0.375, 0.380 | |
| 90% coverage | 0.91 | 0.94–0.96 | |

**Early conditioning does not fix it: the model reproduces the PFN.** Same
error, same flat 3 to 4 m profile near the array, same total dependence on the
context (residual correlation with the PFN 0.77; PFN seed to seed 0.84; with
the regressor 0.27). This overturns the reading of section 13.3: the floor is
not caused by consulting the context after compression, and the label-shift
share is not point-to-point anchoring (a summary cannot match points); it comes
with inferring the environment from labelled points. What the two models share
is the NP trainer's recipe (30k steps at lr 1e-4, batches of 128 transits, raw
records) and the reliance on an estimated environment. With its context hidden
10% of the time the model reaches only 23 m without context, about what the
regressor reaches after 10% of its steps: the budget is the suspect, and the
gate-closed control (`PD_B_ctxreg_nogate`) is the test. Queued: attention mode
(`PD_B_ctxreg_attn`), then the control.

### 13.6 Attention mode and the gate-closed control (14 November 2026)

Same trainer, recipe and transits as section 13.5; two seeds each
(`b2_ctxreg_attn.log`, `b2_ctxreg_nogate.log`, `*_drop{0,3,5,7}/`).

| B2, NP trainer (200 epochs, lr 1e-4, raw records) | All 50 (s0, s1) | 1 / 5 / 20 / 40 points (s0) | 3 / 5 / 7 sensors lost | Range 0–100 / 100–200 / 200–300 / 300–400 / >400 m (s0) |
|---|---|---|---|---|
| `PD_B_ctxreg_nogate` (no context branch: the plain regressor) | **9.50, 9.23** | | 14.4 / 27.5 / 97 | 8.82 / 8.71 / 7.42 / 8.37 / 14.73 |
| PFN `PD_B_pfnset_fixdrop` | 4.14, 3.90 | 4.87 / 4.21 / 4.11 / 4.12 | 7.2 / 18.1 / 87 | 4.66 / 3.12 / 3.01 / 3.40 / 7.44 |
| `PD_B_ctxreg` (summary) | 4.11, 3.90 | 6.34 / 4.42 / 3.97 / 3.87 | 6.4 / 13.7 / 65.6 | 3.95 / 2.76 / 2.88 / 3.36 / 8.41 |
| `PD_B_ctxreg_attn` (attention) | **3.79, 3.70** | 6.00 / 4.08 / 3.64 / 3.55 | 5.9 / 12.8 / 62.7 | 3.78 / 2.65 / 2.82 / 3.31 / 7.13 |
| Regressor in its own recipe (80k steps, lr 3e-4, iid points), raw / tone | 3.88 / 3.62 | | 6.1 / 12.6 / 68 (raw) | tone: 0.57 / 1.05 / 1.88 / 4.30 / 10.53 |

- **At equal recipe the context is worth 5.5 m.** The same backbone with the
  context branch removed reaches 9.4 m in the NP trainer; the three context
  models reach 3.7 to 4.1 m. The earlier "the context does not pay" compared
  context models trained with this recipe against a regressor trained with a
  much better one.
- **The NP trainer's recipe is the limit.** It takes the plain regressor from
  3.88 m (own recipe, same raw input) to 9.4 m. Every context model so far has
  been trained with it, so they are all far from converged (validation error
  still falling at epoch 200). Which part matters (30k against 80k steps,
  lr 1e-4 against 3e-4 with warm-up, batches of 128 transits against 2048
  independent points) is not isolated.
- **Attention is slightly better than the summary**: 0.26 m in the mean of two
  seeds, both attention seeds below both summary seeds, the same at every
  context size. With 20 or more context points it matches the tone regressor
  (3.64 / 3.54) and with 40 it passes it (3.55 / 3.46), in a worse recipe and
  on raw records. Its control profile is the same as the summary's (empty
  context 24 m, other deployment 160 m, label-shift share 0.35).
- Answered in section 13.7 (a context model trained with the regressor's budget). Bracket was: 3.62
  (blind) to 1.3 (true environment).

### 13.7 The regressor's budget in the NP trainer (15 November 2026)

Recipe (`scratch/context_diag/run_ctxreg_b2_r80k.sh`): 48 transits per batch,
200 epochs (400 steps per epoch, 80k steps), lr 3e-4 with a 10-epoch linear
warm-up then cosine (`training.warmup_epochs`, new opt-in, default 0), no early
stopping. Everything else as sections 13.5 and 13.6: raw records, calibration
context of 2 to 40 points, rotation augmentation, sensor dropout 0.3, context
hidden for 10% of samples. Runs `PD_B_ctxreg_attn_r80k` and
`PD_B_ctxreg_nogate_r80k` (2026-11-14); logs `b2_r80k_s0.log`,
`b2_ctxreg_attn_r80k.log` (both attention seeds, all conditions),
`b2_ctxreg_attn_r80k_drop*/`, `b2_ctxreg_nogate_r80k_drop*/`. Attention has two
seeds, the gate-closed ablation one.

| B2, all 50 points, 10 calibration points | MAE | Median | p90 | Range 0–100 / 100–200 / 200–300 / 300–400 / >400 m |
|---|---|---|---|---|
| Attention, 80k recipe (s0; s1 = **1.72**, median 1.05) | **1.68** | 1.01 | 3.22 | 0.68 / 0.82 / 1.07 / 1.62 / 4.27 |
| Gate closed, 80k recipe (s0) | **4.24** | 2.19 | 9.90 | 0.93 / 1.84 / 2.49 / 4.79 / 11.18 |
| Tone regressor, own recipe (s0) | 3.62 | 1.52 | 9.08 | 0.57 / 1.05 / 1.88 / 4.30 / 10.53 |
| Regressor given the true environment (13.1) | 1.29, 1.33 | | | 0.40 / 0.48 / 0.76 / 1.27 / 3.61 |
| Attention, old recipe (s0), for reference | 3.79 | 2.76 | 6.64 | 3.78 / 2.65 / 2.82 / 3.31 / 7.13 |

Attention, 80k recipe, seed 0, by condition (all 50 points):

| Context | 1 | 2 | 5 | 10 | 20 | 40 points | spread 10 | empty |
|---|---|---|---|---|---|---|---|---|
| MAE (m) | 2.40 | 2.02 | 1.77 | 1.68 | 1.62 | 1.60 | 1.71 | 8.01 |

| Control | labels permuted | other deployment | other deployment's labels / records | noise records | labels +10 / +30 m | own transit, prefix / spread |
|---|---|---|---|---|---|---|
| MAE (m) | 20.1 | 174 | 54.8 / 164 | 48.0 | 7.71 / 20.8 (share 0.33 / 0.31) | 1.66 / 1.71 |

- **The context model was undertrained, not useless.** With the regressor's
  budget the attention model goes from 3.79 to 1.68 m and the gate-closed
  ablation from 9.50 to 4.24 m. At equal recipe the context is worth 2.56 m
  (a factor 2.5), and the attention model sits 0.35 to 0.4 m above the
  true-environment bound of section 13.1. It beats the tone regressor on every
  one of the 800 held-out deployments and on 96% of the transits.
- **The flat 3 to 4 m floor near the array is gone** (0.68 m at 0–100 m): it
  was undertraining, as the gate-closed model of 13.6 suggested.
- **One labelled point already gives 2.40 m**; the gain saturates by 10 to 20
  points. Context from the target's own transit is no better than from another
  transit (1.66 against 1.68): the model uses the deployment, not the track.
- Controls keep the profile of 13.2 and 13.5: wrong deployment 174 m, permuted
  labels 20 m, label-shift share 0.33. Without context the model gives 8.0 m
  (24 m in the old recipe), still twice the gate-closed model: a deployable
  no-context fallback would need more context dropout or a fusion with the
  ablation.
- The gate-closed model in the NP trainer (4.24 m; sensors lost 3 / 5 / 7:
  6.6 / 13.7 / 73) is 0.36 m above the raw-record regressor in its own trainer
  (3.88 m); one seed, not explained (batches of whole transits, label scaling).
- Residual correlation: attention with gate closed 0.46, with tone regressor
  0.47, gate closed with tone regressor 0.85.
- **Seed 1 confirms**: 1.72 m (1 / 5 / 20 / 40 points 2.46 / 1.82 / 1.67 /
  1.63; empty 8.41; other deployment 176; permuted labels 19.6; shift share
  0.33; own transit 1.71). Seed to seed 0.04 m.
- **Sensors lost** (attention, both seeds; three draws each):

  | Sensors lost | 0 | 3 | 5 | 7 |
  |---|---|---|---|---|
  | Attention, 80k recipe (s0, s1) | 1.68, 1.72 | 2.46, 2.53 | 4.86, 5.04 | 35.2, 37.4 |
  | Gate closed, 80k recipe (s0) | 4.24 | 6.60 | 13.7 | 73.0 |
  | Tone regressor, own recipe | 3.62 | 5.75 | 12.2 | 67.1 |
  | Regressor given the true environment | 1.3 | 1.80 | 3.55 | 31.2 |

  With 5 sensors lost the attention model (4.9 m) is near the blind regressor
  with all 10 (3.6 m). 90% interval coverage 0.905 with all sensors, 0.89 with
  3 or 5 lost, 0.94 with 7 lost.
- Launched 15 November 17:49 (`scratch/context_diag/queue_r80k_2.sh`, log
  `queue_r80k_2.log`), two runs at a time: B2 gate-closed seed 1
  (`PD_B_ctxreg_nogate_r80k`), the original PFN with this recipe, two seeds
  (`PD_B_pfnset_r80k`, `MODEL=spatial_pfn_set`), then B1 attention and
  gate-closed, two seeds each (`CL_B_ctxreg_{attn,nogate}_r80k`; 48 per batch,
  80 epochs = 80k steps, 4-epoch warm-up). Evaluations follow each pair
  (`b2_ctxreg_nogate_r80k`, `b2_pfnset_r80k`, `b1_ctxreg_{attn,nogate}_r80k`).
- **Gate-closed seed 1** (15 November 19:22): 4.25 m (seed 0 4.24); sensors
  lost 3 / 5 / 7: 6.55 / 13.4 / 70.6. At equal recipe the context is worth
  2.5 m with two seeds per side (4.24, 4.25 against 1.68, 1.72).
- **Original PFN with this recipe, seed 0** (`PD_B_pfnset_r80k`, 20:18; first
  look `b2_pfnset_r80k_s0.log`): **1.82 m** (old recipe 4.14), median 1.06,
  by range 0.86 / 0.96 / 1.10 / 1.63 / 4.71. Context size 1 / 2 / 5 / 10 / 20 /
  40 points: 1.97 / 1.88 / 1.84 / 1.82 / 1.81 / 1.80. Controls: attention off
  59 m, permuted labels 8.5, other deployment 77, shift share 0.33, own
  transit 1.81. So the existing PFN was undertrained too; no new architecture
  is needed to pass the regressor. Against the attention model it is 0.10 to
  0.14 m worse with 10 points and 0.4 m better with one (1.97 against 2.40),
  with half the parameters (6.11 M against 12.95 M); residual correlation
  between the two 0.76 (attention seed to seed 0.85). One PFN seed; seed 1
  running.
- B1 confirmed at 48 000 training transits (1000 steps per epoch); B1
  attention seed 0 started 20:18 at about 107 s per epoch.
- **Original PFN with this recipe, two seeds** (15 November 21:54;
  `b2_pfnset_r80k.log`, `b2_pfnset_r80k_drop*/`): **1.82, 1.76 m**.

  | B2, 80k recipe (s0, s1) | 10 points | 1 point | 40 points | 3 sensors lost | 5 lost | 7 lost | 90% coverage (0 / 3 / 5 lost) |
  |---|---|---|---|---|---|---|---|
  | Original PFN (6.11 M) | 1.82, 1.76 | 1.97, 1.91 | 1.80, 1.74 | 3.00, 2.92 | 7.98, 7.80 | 60.5, 59.5 | 0.98 / 0.95 / 0.93 |
  | Attention (12.95 M) | 1.68, 1.72 | 2.40, 2.46 | 1.60, 1.63 | 2.46, 2.53 | 4.86, 5.04 | 35.2, 37.4 | 0.905 / 0.89 / 0.89 |
  | Gate closed (4.92 M) | 4.24, 4.25 | | | 6.59, 6.55 | 13.7, 13.4 | 73.0, 70.6 | 0.89 / 0.88 / 0.90 |

  - With 10 points the attention model is 0.09 m better (paired over the 800
    held-out deployments: 0.095 +- 0.012 m; both attention seeds below both
    PFN seeds, but two seeds each). The clear differences are elsewhere: the
    PFN is better with one context point (1.9 against 2.4 m) and nearly flat
    in context size; the attention model keeps improving with context and
    degrades much less with lost sensors (4.9 against 7.9 m with 5 lost).
  - The PFN's intervals are too wide with all sensors (90% interval covers
    0.98, 50% covers 0.76); the attention model's are calibrated.
  - PFN controls, both seeds: attention off 59 / 61 m, other deployment 77 /
    76, permuted labels 8.5 / 7.7, shift share 0.33, own transit 1.81 / 1.74.
  - Averaging the predicted means: two PFN seeds 1.66, two attention seeds
    1.52, all four 1.46 m.

### 13.8 B1 with the same recipe: the context has nothing to do (16 November 2026)

Runs `CL_B_ctxreg_attn_r80k` and `CL_B_ctxreg_nogate_r80k`, two seeds each
(48 transits per batch, 80 epochs = 80k steps, lr 3e-4, 4-epoch warm-up);
logs `b1_ctxreg_{attn,nogate}_r80k.log`, `*_drop{0,3,5,7}/`. 12 000 held-out
transits, all 50 points, 10 calibration points.

| B1 (s0, s1) | MAE | Median | 3 / 5 / 7 sensors lost | Range 0–100 / 100–200 / 200–300 / 300–400 / >400 m (s0) |
|---|---|---|---|---|
| Attention, 80k recipe | 3.25, 3.20 | 1.29, 1.29 | 4.68, 4.59 / 8.18, 7.99 / 42.6, 42.3 | 0.84 / 0.91 / 1.50 / 3.28 / 9.29 |
| Gate closed, 80k recipe | 3.24, 3.18 | 1.27, 1.26 | 4.66, 4.59 / 8.10, 8.07 / 42.1, 42.8 | 0.82 / 0.88 / 1.47 / 3.26 / 9.37 |
| Raw-record regressor `acoustic_raw`, own recipe (Euclidean loss, no sensor dropout, 60k steps) | 2.88 | 1.17 | | 0.72 / 0.77 / 1.38 / 3.13 / 7.96 |
| Old PFN `CL_B_pfnset_d256_l6` | 3.72 | 1.59 | 5.3 / 9.7 / 49 | 1.59 / 1.27 / 1.79 / 3.57 / 10.13 |

- **With and without context the model is the same on B1**: 3.25, 3.20 against
  3.24, 3.18 m, and the same with sensors lost. The attention model's error
  does not move under any context manipulation: 1, 2, 5, 40 points, empty,
  permuted labels, another deployment, noise records all give 3.25 (s0) and
  3.20 (s1); label-shift share 0.000. Individual predictions differ between
  conditions only at the level of bfloat16 rounding (section 13.9). Residual
  correlation attention with gate closed 0.84, attention seed to seed 0.86.
- So B1 (fixed environment, random layouts with known positions) gives the
  context nothing to infer, and B2 (unknown environment) is where it is
  essential (2.5 m, section 13.7). This answers section 10.
- Both are 0.5 m better than the old PFN and 0.3 m behind the regressor in
  its own trainer. That regressor reads raw records too (on B1 raw records
  and tone features give the same, section 3.2), so the input format does
  not explain the gap; it was trained with a Euclidean loss and no sensor
  dropout, and no B1 regressor with the NLL and sensor dropout exists.
  (Corrected 16 November: this row was first labelled "tone regressor".)

### 13.9 bfloat16 rounds the outputs (evaluation-only check, 16 November 2026)

`ctxreg` runs its output head inside the bfloat16 autocast, and so does the
no-context regressor (`acoustic_regressor.py`); the PFN's head is in float32
(only its sensor-set encoder is in bfloat16). bfloat16 has 8 significant bits:
in model units (194 m per unit) a coordinate beyond 194 m is rounded to steps
of 1.5 m, 97 to 194 m to 0.76 m. Same checkpoints, B2, 10 calibration points
(`scratch/context_diag/precision_check.py`, `precision_check_reg.py`):

| B2 MAE (m) | bfloat16 (as reported so far) | head in float32 | all float32 |
|---|---|---|---|
| Attention 80k, s0 / s1 | 1.68 / 1.72 | 1.62 / 1.65 | **1.57 / 1.59** |
| Gate closed 80k, s0 | 4.24 | 4.21 | 4.15 |
| Original PFN 80k, s0 | 1.82 | | 1.81 |
| Tone regressor, s0 / s1 | 3.62 / 3.60 | | 3.55 / 3.52 |
| Raw-record regressor | 3.88 | | 3.80 |

- Every model with a bfloat16 output gains 0.07 to 0.13 m when evaluated in
  float32, without retraining; the PFN gains 0.02. No conclusion changes; the
  attention model's margin over the PFN grows from 0.09 to about 0.2 m.
- All numbers in sections 13.1 to 13.8 are the bfloat16 ones. The
  true-environment bound (1.3 m) comes from the same regressor code and is
  probably rounded too (not rechecked).
- **Applied 16 November** (approved by the user): `ctxreg` computes its head in
  float32 and uses bfloat16 only while training; `eval_suite.load_model`
  switches bfloat16 off for every loaded model (`EVAL_BF16=1` restores it);
  `acoustic_regressor.py` computes its head in float32 and evaluates in
  float32; same in `ctx_controls.py`, `eval_env_regressor.py`, `fusion.py`.
  Re-evaluation `scratch/context_diag/reeval_fp32.sh` (tags `*_fp32`,
  `results_<tag>_robust_fp32.csv`); retraining test with the float32 head
  `PD_B_ctxreg_attn_r80k_h32` (seed 0).

**B2 in float32** (all 50 points, 10 calibration points; s0, s1). These replace
the bfloat16 numbers of sections 13.7 and 13.1 as the reference:

| B2, float32 | MAE | 1 / 5 / 40 points (s0) | 3 sensors lost | 5 lost | 7 lost | 90% coverage (0 / 3 / 5 lost) |
|---|---|---|---|---|---|---|
| Attention, 80k (12.95 M) | **1.57, 1.59** | 2.32 / 1.67 / 1.49 | 2.37, 2.43 | 4.85, 5.02 | 35.0, 37.0 | 0.94 / 0.92 / 0.91 |
| Original PFN, 80k (6.11 M) | **1.81, 1.75** | 1.95 / 1.82 / 1.78 | 2.98, 2.91 | 7.91, 7.73 | 59.9, 59.1 | 0.98 / 0.95 / 0.93 |
| Gate closed, 80k (4.92 M) | 4.14, 4.16 | | 6.51, 6.48 | 13.6, 13.3 | 72.4, 70.6 | 0.91 / 0.89 / 0.91 |
| Tone regressor, own trainer | 3.55, 3.52 | | 5.75, 5.69 | 12.4, 12.2 | 68.7, 67.0 | 0.91 / 0.90 / 0.90 |
| Raw-record regressor, own trainer | 3.80 | | 6.01 | 12.5 | 67.8 | 0.90 |
| Regressor given the true environment | **1.13, 1.17** | | 1.66, 1.74 | 3.43, 3.76 | 31.1, 32.1 | 0.96 / 0.94 / 0.93 |

**B1 in float32** (s0, s1): attention 3.16, 3.10 (3 / 5 / 7 sensors lost 4.60, 4.50 /
8.12, 7.92 / 42.6, 42.3); gate closed 3.13, 3.07 (4.57, 4.48 / 8.01, 7.98 / 42.1,
42.7); regressors in their own trainer: raw records 2.80, 2.79, tone features
2.82. Context still makes no difference on B1 (empty or another deployment's
context: same error).

**Retraining with the float32 head** (`PD_B_ctxreg_attn_r80k_h32`, seed 0, log
`b2_ctxreg_attn_r80k_h32.log`): 1.55 m against 1.57 for the old seed 0
evaluated in float32 (1 / 5 / 40 points 2.30 / 1.66 / 1.45; sensors lost 2.36 /
4.78 / 34.4; 90% coverage 0.92 against 0.94; empty context 7.60). The 0.02 m is
within seed noise: training with rounded outputs did no lasting harm, and the
existing checkpoints need no retraining, only float32 evaluation.

Cost (measured 16 November on the shared GPU, B2): inference 25 / 26 / 21
microseconds per position for PFN / attention / gate closed (1200 transits,
10 context points); training 80k steps with another job on the GPU: PFN
2 h 28, attention 2 h 06 (1 h 28 mostly alone), gate closed 1 h 21 to 1 h 33.
PFN and attention cost the same; the attention model's extra parameters are
its separate context encoder.

### 13.10 Where the attention model's parameters are, and what the trained model uses (16 November 2026)

The user's concern: 12.95 M parameters, twice the PFN, for 0.2 m. Breakdown
(`scratch/context_diag/trim_probe.py`, log `trim_probe.log`):

| Component | Original PFN (6.11 M) | Attention model (12.95 M) |
|---|---|---|
| Sensor encoder, 256 × 6 | 4.74 M, one for context and target points | 4.74 M for target points + **4.74 M second copy for context points** |
| Input maps, norms, head | 0.19 M | 0.31 M |
| Mixing across the context points | 6 blocks at width 128, 1.19 M (also the readout) | transformer over context points, 2 layers at width 256, **1.58 M** |
| Context to target | inside those 6 blocks | 6 cross-attention blocks at width 256, **1.58 M** |

Compute is equal (section 13.9): both pass every point through a 256 × 6 sensor
encoder. Evaluation-only probes on the two trained attention seeds (B2, float32,
intact 1.57 / 1.59 m; removing a part without retraining):

| Probe | s0 | s1 |
|---|---|---|
| Drop the cross-attention block before layer 1 / 2 / 3 / 4 / 5 / 6 | 130 / 17.2 / 2.12 / 1.63 / 3.87 / 5.62 | 124 / 17.4 / 2.72 / 1.68 / 3.29 / 9.85 |
| Context transformer: no layers / first layer only | 73 / 2.80 | 106 / 3.12 |
| Context encoder truncated to 5 / 4 / 3 layers | 2.70 / 4.65 / 8.95 | 2.84 / 5.18 / 8.14 |
| Context encoder running on the target encoder's layers | 44 | 21 |

No part of the trained model is idle, so nothing can be cut without
retraining. The only cheap hint: the cross-attention blocks before layers 3 and
4 carry least (0.06 to 1.1 m), those before layers 1 and 2 are essential.
Implemented 16 November (approved): three opt-in options in `ctxreg`
(`config/model/spatial_ctxreg.yaml`), defaults unchanged and old checkpoints
load and score as before (1.57 m): `ctx_share` (context points run through the
target encoder's layers; own input map, readout token and norm),
`ctx_pool_layers: 0` (no transformer over the context points, attn mode only),
`ctx_attn_layers` (which target-encoder layers, from 1, get a context
attention). Sizes in attn mode: full 12.95 M; A shared encoder 8.21 M; B shared
+ 1-layer context transformer 7.42 M; C shared, no context transformer,
attention before layers 1, 2, 5, 6: 6.10 M (the PFN has 6.11 M).

Launched 12:05 (`scratch/context_diag/chain_trim.sh`, log `chain_trim.log`),
B2, 80k recipe, seed 0, side by side at 37 s per epoch:
A `PD_B_ctxreg_attn_share_r80k`, C `PD_B_ctxreg_attn_lean_r80k`; evaluation
`b2_ctxreg_trim.log`, `b2_ctxreg_trim_drop*/`. References (float32): full model
1.57, 1.59; original PFN 1.81, 1.75.

**Results (finished 14:25, one seed each; B2 held-out, float32, MAE in m, all 50
points; sensor loss with evaluation seed 0):**

| Model | Parameters | 10 points | 1 / 2 / 5 / 40 points | Lost 3 / 5 / 7 | 90% coverage |
|---|---|---|---|---|---|
| Full attention (s0, s1) | 12.95 M | 1.57, 1.59 | s0 2.32 / 1.93 / 1.67 / 1.49 | 2.37, 2.43 / 4.85, 5.02 / 35.0, 37.0 | 0.94 |
| A, shared encoder (s0) | 8.21 M | 1.62 | 2.49 / 1.99 / 1.72 / 1.52 | 2.48 / 5.15 / 37.2 | 0.92 |
| **C, lean (s0)** | **6.10 M** | **1.61** | 2.30 / 1.96 / 1.72 / 1.53 | 2.48 / 5.19 / 37.3 | 0.92 |
| Original PFN (s0, s1) | 6.11 M | 1.81, 1.75 | s0 1.95 / 1.86 / 1.82 / 1.78 | 2.98, 2.91 / 7.91, 7.73 / 59.9, 59.1 | 0.98 |

Controls for A / C: empty context 8.68 / 8.53; permuted labels 18.3 / 16.2;
other deployment 174 / 175; shift share 0.33 / 0.33; own-transit context 1.60 /
1.60. Same behaviour as the full model. Best validation error 1.600 (A), 1.599
(C), against 1.532 for the full model retrained with the float32 head (the
like-for-like validation number).

Reading: the second sensor encoder is not needed (A), and neither are the
transformer over the context points nor the attention blocks before layers 3
and 4 (C equals A). At the PFN's size, C costs 0.02 to 0.05 m at 10 points and
0.2 to 0.3 m with 5 sensors lost against the full model, and keeps its whole
advantage over the original PFN (0.14 to 0.20 m at 10 points, 5.2 against 7.8 m
with 5 sensors lost, calibrated intervals). The PFN stays better with 1 or 2
context points. One seed: the cost against the full model is within about twice
its seed spread, so a second seed of C is needed before stating it.

Compute does not change with the trimming: inference on an idle GPU is 11 us
per position for the PFN, the full model, A and C alike
(`bench_trim.py` in the session scratchpad, 1200 transits x 50 points; the 25 us
of section 13.9 was measured with a training run on the same GPU), and A and C
trained side by side in 2 h 03 min. The saving is in parameters only.

**Second seed of C (approved, 16 November 14:48 to 15:56;**
`scratch/context_diag/chain_lean_s1.sh`, 1 h 04 min of training alone on the
GPU; two-seed evaluation `b2_ctxreg_lean_r80k.log`, `b2_ctxreg_lean_r80k_drop*/`):

| Model | Parameters | 10 points | 1 point | 40 points | Lost 3 | Lost 5 | Lost 7 | 90% coverage |
|---|---|---|---|---|---|---|---|---|
| **C, lean (s0, s1)** | **6.10 M** | **1.61, 1.57** | 2.30, 2.26 | 1.53, 1.48 | 2.48, 2.40 | 5.19, 4.97 | 37.3, 36.1 | 0.92, 0.92 |
| Full attention (s0, s1) | 12.95 M | 1.57, 1.59 | 2.32, 2.37 | 1.49, 1.50 | 2.37, 2.43 | 4.85, 5.02 | 35.0, 37.0 | 0.94, 0.94 |
| Original PFN (s0, s1) | 6.11 M | 1.81, 1.75 | 1.95, 1.89 | 1.78, 1.72 | 2.98, 2.91 | 7.91, 7.73 | 59.9, 59.1 | 0.98, 0.98 |

Seed 1 controls: empty 7.99, permuted labels 15.9, other deployment 170, shift
share 0.33, own-transit context 1.55; best validation error 1.558.

Conclusion: with two seeds C equals the full model (means 1.59 and 1.58 m at 10
points, 5.08 and 4.94 m with 5 sensors lost, both inside the seed spread) at
less than half the parameters and the PFN's size. **C is the main model**:
`model=spatial_ctxreg model.spatial.ctx_mode=attn model.spatial.ctx_share=true
model.spatial.ctx_pool_layers=0 model.spatial.ctx_attn_layers=[1,2,5,6]` with
the 80k recipe (`run_ctxreg_b2_r80k.sh`). Its gate-closed ablation is the
existing `PD_B_ctxreg_nogate_r80k` (4.14, 4.16 m): with the gate closed no
context module exists, so the ablation is the same network for the full model
and for C. Only remaining weakness against the original PFN: 1 or 2 context
points.

> Superseded 20 November: the 2.57 M size (d192, feed-forward 2x) is used for
> every final run (13.14, 13.28); C stays the largest reference, at 80k only.

### 13.11 Chirp B2 with the 80k recipe and model C (launched 16 November 2026, 17:56)

Approved. `scratch/context_diag/queue_chirp.sh` (log `queue_chirp.log`), data
`data/pathD_chirp/hermite_distinct/processed_delay/geometry_split`, two runs at
a time: C `PD_B_ctxreg_attn_lean_chirp_r80k` (s0, s1; 6.00 M with the 4 delay
features), then gate closed `PD_B_ctxreg_nogate_chirp_r80k` (s0, s1). Evaluation
tags `b2c_ctxreg_lean_r80k` and `b2c_ctxreg_nogate_r80k` (controls and 0/3/5/7
sensors lost). `run_ctxreg_b2.sh` now takes `TRAIN_DD=<dir>`.

Reference, evaluation only, float32 (`b2_chirp_pilot_fp32`): the old-recipe
chirp pilot PFN (`PD_B_pfnset_chirp`, section 7) gives 2.91 m with 10 context
points, 3.10 with 1 point, 3.03 with 5, 2.62 with 40; empty context 3.10,
permuted labels 2.98, other deployment 9.91. So that pilot took only 0.2 m from
its context at 10 points: on chirp the gap between C and its ablation may be
much smaller than on tone (2.6 m).

**C on chirp B2 (trained 17:57 to 19:55 side by side, evaluated 20:03; float32,
MAE in m, all 50 points; `b2c_ctxreg_lean_r80k.log`, `b2c_ctxreg_lean_r80k_drop*/`):**

| | C chirp (s0, s1) | C tone (s0, s1) | Old-recipe chirp pilot PFN |
|---|---|---|---|
| 10 context points | **1.19, 1.27** | 1.61, 1.57 | 2.91 |
| 1 / 2 / 5 / 40 points | 1.45, 1.58 / 1.31, 1.41 / 1.23, 1.31 / 1.17, 1.24 | 2.30, 2.26 / 1.96, 1.93 / 1.72, 1.67 / 1.53, 1.48 | 3.10 / - / 3.03 / 2.62 |
| Lost 3 / 5 / 7 | 1.54, 1.66 / 2.11, 2.28 / 11.0, 12.8 | 2.48, 2.40 / 5.19, 4.97 / 37.3, 36.1 | 3.5 / 4.4 / 26.5 (bf16) |
| 90% coverage | 0.92, 0.93 | 0.92, 0.92 | 0.95 |
| Empty context | 4.58, 4.86 | 8.53, 7.99 | 3.10 |
| Permuted labels | 11.8, 11.5 | 16.2, 15.9 | 2.98 |
| Other deployment | 10.7, 9.9 | 175, 170 | 9.91 |
| Shift share | 0.37, 0.37 | 0.33, 0.33 | - |

Best validation error 1.195, 1.270. Seed spread on chirp 0.08 m (0.04 on tone).
The new recipe takes the chirp result from 2.91 to 1.2 m, and the model now
uses its context (empty context 4.6 to 4.9 m). A wrong deployment's context
costs 10 m, not 170 m as on tone. **Gate-closed ablation on chirp B2 (`PD_B_ctxreg_nogate_chirp_r80k`, 4.87 M,
trained 19:55 to 21:22; `b2c_ctxreg_nogate_r80k.log`, `b2c_ctxreg_nogate_r80k_drop*/`):**

| | C chirp (s0, s1) | Gate closed chirp (s0, s1) | Gate closed tone (s0, s1) |
|---|---|---|---|
| All 50 points | 1.19, 1.27 | **2.86, 4.01** | 4.14, 4.16 |
| Lost 3 | 1.54, 1.66 | 3.43, 4.59 | 6.51, 6.48 |
| Lost 5 | 2.11, 2.28 | 4.21, 5.35 | 13.6, 13.3 |
| Lost 7 | 11.0, 12.8 | 11.2, 14.0 | 72.4, 70.6 |
| 90% coverage | 0.92, 0.93 | 0.93, 0.91 | 0.91, 0.91 |

The context is worth 1.6 to 2.8 m on chirp (factor 2.3 to 3.4), so the old
pilot's weak use of its context was undertraining. The ablation's two seeds
differ by 1.15 m: validation error of s0 falls from 4.18 (epoch 140) to 3.11
(epoch 160) and 2.86 at the end, s1 stays at 4.0 to 4.2 (`train_log.csv`).
The no-context model on chirp is therefore not settled at this budget (it may
improve with more steps or another seed); C's two seeds differ by 0.08 m. With
7 sensors lost C and the ablation are equal (11 to 14 m): with 3 sensors left
the context does not help.

### 13.12 Sensor-position error, evaluation only, 80k-recipe checkpoints (16 November 2026)

`scratch/context_diag/poserr_r80k.sh` (`eval_calibration.py --pos-err`, evaluation
seed 0; logs `b2_poserr_r80k_e*.log`, `b2c_poserr_r80k_e*.log`). Gaussian error
(sd per axis) on the sensor positions given to the model, the same wrong
positions for the calibration and the target transit. **None of these models was
trained with position error.** MAE in m, all 50 points, 10 context points, (s0, s1):

| Position error | 0 m | 2 m | 5 m | 8 m |
|---|---|---|---|---|
| Tone: C | 1.61, 1.57 | 3.23, 3.22 | 6.90, 6.93 | 10.72, 10.77 |
| Tone: original PFN | 1.81, 1.75 | 3.36, 3.33 | 7.03, 7.04 | 11.02, 11.05 |
| Tone: gate closed | 4.14, 4.16 | 7.15, 7.11 | 14.26, 14.37 | 23.03, 23.34 |
| Chirp: C | 1.20, 1.28 | 2.49, 2.53 | 5.94, 5.99 | 9.71, 9.81 |
| Chirp: gate closed | 2.86, 4.01 | 5.84, 5.43 | 10.32, 8.71 | 13.89, 11.71 |

Context size at 5 m (1 / 10 / 40 points): tone C 7.44, 7.49 / 6.90, 6.93 / 6.73,
6.75; tone PFN 7.22 / 7.03 / 6.83; chirp C 6.03, 6.09 / 5.94, 5.99 / 5.79, 5.86.
90% coverage at 5 m: tone C 0.13, 0.12; PFN 0.26; gate closed 0.27, 0.25; chirp C
0.14, 0.16; chirp gate closed 0.14, 0.28.

Reading: (1) untrained for it, every model loses about the size of the position
error (the mean norm of a single sensor's error is 2.5 / 6.3 / 10.0 m), on tone
and on chirp alike, and the intervals collapse; (2) the context model loses half
of what its ablation loses on tone (5.3 against 10.2 m at 5 m), so the gap to
the ablation grows from 2.6 to 7.4 m; (3) more calibration points do not recover
the loss (0.7 m from 1 to 40 points, the same as without error), so the context
does not correct the positions; (4) C and the original PFN behave the same;
(5) on chirp the better ablation seed (s0) is the more position-sensitive one.
The decisive test, C and its ablation trained with `data.sensor_pos_err_m=6`
(sd drawn from U(0, 6) m per sample, shared by context and targets), was
approved and launched 16 November 21:46: `scratch/context_diag/queue_poserr.sh`
(log `queue_poserr.log`), tone B2, 80k recipe, two at a time:
`PD_B_ctxreg_attn_lean_poserr_r80k` (s0, s1), then
`PD_B_ctxreg_nogate_poserr_r80k` (s0, s1), then the third chirp ablation seed
(`PD_B_ctxreg_nogate_chirp_r80k` s2). Evaluation tags
`b2_ctxreg_lean_poserr_r80k`, `b2_ctxreg_nogate_poserr_r80k` (true positions:
controls, sensors lost), `b2_poserr_trained_{lean,nogate}_e{2,5,8}` and
`_e5_n{1,40}` (position error), `b2c_ctxreg_nogate_r80k_s2_drop*`.

**C trained with position error (trained 21:47 to 23:48, evaluated 23:58; tone
B2, float32, MAE in m, all 50 points, 10 context points, (s0, s1)):**

| Position error at test | 0 m | 2 m | 5 m | 8 m |
|---|---|---|---|---|
| C trained with position error | 2.09, 2.09 | 2.98, 2.96 | 5.54, 5.49 | 8.46, 8.40 |
| C trained without (13.12 table) | 1.61, 1.57 | 3.23, 3.22 | 6.90, 6.93 | 10.72, 10.77 |
| 90% coverage, trained with | 0.995 | 0.96 | 0.79 | 0.74 |
| 90% coverage, trained without | 0.92 | 0.40, 0.38 | 0.13, 0.12 | 0.08, 0.07 |

Context size, trained with position error: at 0 m 1 / 2 / 5 / 10 / 20 / 40
points 2.87 / 2.49 / 2.20 / 2.09 / 2.02 / 1.98; at 5 m 1 / 10 / 40 points 6.10 /
5.52 / 5.34. Sensors lost 3 / 5 / 7 at true positions: 3.07, 3.04 / 5.62, 5.43 /
35.4, 33.8. Controls at true positions: empty 8.99, 8.81; permuted labels 15.8,
13.5; other deployment 179, 178; shift share 0.36. Best validation error 2.076,
2.074.

Reading: training with position error costs 0.5 m at true positions and gains
0.25 / 1.4 / 2.3 m at 2 / 5 / 8 m, but the error stays close to the size of the
position error, and more calibration points give the same 0.8 m with and
without error. The model does not learn to correct sensor positions from this
calibration context (10 contiguous points of another transit). Intervals are
far better than untrained but not adapted to the error level (too wide at 0 m,
too narrow at 5 and 8 m; 8 m is outside the training range): the model cannot
tell how wrong its positions are. Likely an information limit of the protocol,
not shown: classical geometry from 10 contiguous calibration points does not
determine sensor positions either (section 8: 606 m; 40 points 11.4 m, chirp).
**Gate-closed ablation trained with position error (`PD_B_ctxreg_nogate_poserr_r80k`,
trained 23:48 to 01:17, 17 November; `b2_ctxreg_nogate_poserr_r80k*`,
`b2_poserr_trained_nogate_e*`), both trained with `data.sensor_pos_err_m=6`:**

| Position error at test | 0 m | 2 m | 5 m | 8 m |
|---|---|---|---|---|
| C (s0, s1) | 2.09, 2.09 | 2.98, 2.96 | 5.54, 5.49 | 8.46, 8.40 |
| Gate closed (s0, s1) | 5.09, 5.12 | 5.84, 5.83 | 8.48, 8.36 | 12.18, 11.98 |
| Gap (means) | 3.0 | 2.9 | 2.9 | 3.7 |
| 90% coverage, gate closed | 0.97 | 0.94 | 0.81 | 0.75 |

Gate closed, sensors lost 3 / 5 / 7 at true positions: 7.6 / 14.1 / 68 (C: 3.1 /
5.5 / 35). Best validation error 5.07, 5.10.

Conclusion on position error: once both are trained with it, C and its ablation
lose the same amount (3.4 m at 5 m), so the context neither corrects nor
protects against position error; its contribution is a constant 3 m, the
environment. The "context halves the damage" of the untrained comparison was the
untrained ablation's fragility (4.2 to 14.3 m). Training with position error
costs the ablation 0.95 m at true positions (4.15 to 5.10) and C 0.5 m.

**Third chirp ablation seed (`PD_B_ctxreg_nogate_chirp_r80k` s2, 01:17 to 01:58):**
4.05 m; sensors lost 3 / 5 / 7: 4.61 / 5.31 / 12.2; coverage 0.905. Three seeds:
2.86, 4.01, 4.05. Seed 0 is the exception (late drop after epoch 140; s2
validation 4.4 at epoch 140, 4.05 at the end). Typical chirp ablation 4.0 m, so
the context is worth about 2.8 m on chirp (1.6 m against the best seed).

### 13.13 Plan for B3 with model C (proposed 17 November 2026, not approved)

Facts: B3 = `data/calib_10k/hermite_distinct/processed_delay/geometry_split`,
8000 / 1000 / 1000 random layouts, 50 transits each, 10 sensors, chirp with the
same 4 delay features as chirp B2, one fixed environment (like B1). The model is
not given the sensor positions, so the calibration context must supply the
geometry. C works in the array-centroid frame and needs positions
(`ctxreg` raises without them). The trainer already draws calibration contexts
up to 50 points (clipped to the transit length), `sample_mode: first`.
Classical geometry from calibration points (section 8): 10 consecutive 606 m,
40 consecutive 11.4 m, 40 scattered 9.9 m (median sensor-position error); source
localization with true / calibrated positions 18 / 32 m median. Old learned
models 100 to 200 m. Section 13.12: C loses about the size of its position error.

Decisions for the user: (1) protocol: 40 consecutive points of another transit
as the headline (10 cannot determine the geometry even classically), with the
10 / 20 / 50 curve; (2) architecture: a learned geometry stage G inside the
model (recommended) or joint per-sensor attention.

Steps (B3 recipe: cell `data/calib_10k/cells/g8000_t10`, 80 000 transits, 80k
steps at 48 per batch, lr 3e-4, warm-up, context 10 to 50 consecutive points,
validation at 40):
1. No code change, about 2 h side by side: C given the true positions (upper
   bound) and C trained with `data.sensor_pos_err_m=15`; then evaluation only at
   0 / 5 / 10 / 15 / 20 m position error (how good the geometry must be).
2. Code: opt-in geometry stage G in `ctxreg` (per-sensor attention over the
   calibration points, inputs label + that sensor's 4 features, output position
   and variance per sensor; auxiliary loss on the true positions; C fed G's
   positions and G's centroid as the frame). Pilot 20k steps, one seed, about
   30 min: G's sensor-position error against classical 11.4 m.
3. C + G, full recipe, two seeds, about 2 h 15 side by side: context curve, G's
   sensor-position error, controls, sensors lost.
Fallback only if G's geometry is good but C + G is far from the step-1 curve:
joint per-sensor attention. GPU total about 5 h.

Both decisions approved 17 November (40 consecutive calibration points as the
headline; learned geometry stage G). Step 1 launched 11:40
(`scratch/context_diag/queue_b3_step1.sh`, log `queue_b3_step1.log`):
`B3_ctxreg_lean_r80k` (true positions) and `B3_ctxreg_lean_pe15_r80k`
(`data.sensor_pos_err_m=15`), seed 0, side by side, 6.00 M parameters, train
80 000 / validation 10 000 transits, 48 epochs x 1667 steps, warm-up 3 epochs.
Evaluation tags `b3_step1_n{10,20,40,50}`, `b3_step1_n40_e{5,10,15,20}`,
`b3_step1_controls`.

**Step 1 results (trained 11:40 to 13:53, 2 h 13 side by side; evaluated 14:00;
B3 held-out, float32, MAE in m, all 50 points, one seed each; best validation
2.85 and 3.34):**

| Calibration points (true positions) | 10 | 20 | 40 | 50 |
|---|---|---|---|---|
| C given the true positions | 2.77 | 2.77 | 2.76 | 2.76 |
| C trained with up to 15 m position error | 3.27 | 3.22 | 3.20 | 3.21 |

| Position error at test (sd per axis), 40 points | 0 | 5 | 10 | 15 | 20 |
|---|---|---|---|---|---|
| C given positions, trained without error | 2.76 | 10.54 | 21.31 | 32.60 | 44.15 |
| C trained with up to 15 m error | 3.20 | 5.13 | 7.87 | 11.11 | 15.07 |
| its 90% coverage | 0.94 | 0.94 | 0.93 | 0.88 | 0.82 |

Context size at 10 m error, model trained with error: 1 / 10 / 40 / 50 points
13.03 / 10.07 / 7.87 / 7.66 m. Controls at true positions (400 deployments):
bound model unchanged by any context manipulation (2.77: fixed environment,
nothing to supply, as on B1); error-trained model empty 3.32, other deployment
36.5, permuted labels 76.4.

Reading: (1) the upper bound is 2.76 m, against 18 m median for classical
localization with true positions and 100 to 200 m for the old models; (2) on B3
the context DOES correct position errors (13.0 to 7.7 m from 1 to 50 points at
10 m error), unlike tone B2 (section 13.12). Likely reason, not tested: chirp
records carry absolute delays (ranges to each sensor), tone records are
referenced to each sensor's own direct arrival, so tone calibration points
carry little information on sensor positions. (3) Required geometry: a Gaussian
error of sd e per axis has median norm about 1.18 e, so classical 40-point
calibration (11.4 m median) corresponds to e of about 10, i.e. about 8 m of
localization error with this model. The geometry stage pays off if its median
sensor error is well below 11 m: about 5 m median would give about 5 m.

Pilot approved and launched 17 November 14:14 (`queue_b3_step2_pilot.sh`, log
`queue_b3_step2_pilot.log`): `B3_ctxreg_lean_geo_pilot` s0, 6.63 M, 20k steps,
alone on the GPU; evaluation `b3_geo_pilot.log` (geometry), `b3_geo_pilot_n{10,40}`
(localization).

**Pilot results (14:14 to 14:33, 93 s per epoch alone; held-out, 400
deployments for the geometry, full protocol for localization):**

| Calibration points | 10 | 20 | 40 | 50 |
|---|---|---|---|---|
| Learned sensor-position error, median / mean / p90 (m) | 161 / 246 / 605 | 14.6 / 73 / 215 | **6.1** / 20.2 / 41 | 7.6 / 22.4 / 46 |
| 90% interval coverage of the positions | 0.93 | 0.91 | 0.90 | 0.86 |
| Localization MAE (m) | 280.5 | - | 29.3 | - |

Classical at 40 consecutive points: median 11.4, mean 18.9. So the geometry
stage halves the classical median after a quarter of the budget, with a
similar mean (heavy tail) and calibrated intervals; localization is far from
what its geometry should allow. Validation error was still falling 3 to 8 m per
epoch at the end (34.1 m at epoch 12); the bound run was at 10.8 m after the
same number of steps (different learning-rate phase).

Diagnosis (`scratch/context_diag/geo_diag.py`, log `b3_geo_pilot_diag.log`,
evaluation only, 40 points): replacing the geometry stage's positions by the
true ones (its own variances kept) takes the pilot from 29.3 to 12.8 m (median
transit 12.6 to 6.8). Both parts are short: the localizer is undertrained
(12.8 m with the true geometry, against 3.2 m for the step-1 model trained with
position error), and the geometry tail costs the rest. By the estimate's
median sensor error: below 5 m (47% of transits) 11.5 m (7.2 with the true
geometry); 5 to 10 m (28%) 17.7; 10 to 20 m (12%) 28.7; 20 to 50 m (7.5%) 63;
above 50 m (6%) 181 (69 with the true geometry).

**Warm start (implemented 17 November, approved):** opt-in
`training.init_from=<checkpoint>` (`init_from_checkpoint` in
`scripts/train/train_np_geometry.py`, `config/train.yaml`): copies every
tensor whose name and shape match (CentroidFrame prefix `inner.` ignored); a
sensor-set input map with more columns (geometry mode) gets the checkpoint's
columns with zero columns for the new log-standard-deviation inputs; tensors
not in the checkpoint keep their initialization; the checkpoint's statistics
are used and a mismatch is reported. Check: the step-1 error-trained model
copied into the pilot's architecture gives 3.20 m with the true geometry
swapped in (step 1: 3.20 m), and with the pilot's geometry stage 29.95 m (median
transit 7.9 m: the tail dominates).

Step 3 first pair launched 14:56 (`scratch/context_diag/queue_b3_step3.sh`, log
`queue_b3_step3.log`), seed 0, side by side, full recipe:
`B3_ctxreg_lean_geo_r80k` (cold) and `B3_ctxreg_lean_geo_warm_r80k` (warm start
from `B3_ctxreg_lean_pe15_r80k` s0). Evaluation tags `b3_geo_step3` (geometry),
`b3_geo_step3_n{10,20,40,50}`, `b3_geo_step3_n40_drop{3,5,7}`,
`b3_geo_step3_controls`, logs `b3_geo_step3_diag_{cold,warm}.log`. The second
seed of the better start is not launched (needs approval).

**Step 3 first pair results (14:56 to 17:30, side by side; seed 0 each; held-out,
float32; localization on the full protocol, geometry and diagnostics on 400
deployments):** best validation 10.56 m cold (epoch 46), 8.90 m warm (epoch 48).

| | cold | warm |
|---|---|---|
| Localization MAE at 10 / 20 / **40** / 50 calibration points (m) | 226.0 / 48.2 / **9.75** / 10.73 | 226.0 / 44.0 / **8.17** / 9.76 |
| 90% coverage at 40 points | 0.93 | 0.93 |
| 40 points, 3 / 5 / 7 of 10 sensors lost | 11.90 / 17.06 / 68.5 | 10.06 / 13.70 / 48.2 |
| Learned sensor-position error at 40 points, median / mean / p90 (m) | 3.09 / 8.69 / 14.7 | 3.81 / 10.22 / 18.5 |
| Same at 10 / 20 / 50 points, median | 104 / 4.9 / 4.0 | 115 / 5.7 / 5.0 |
| Position-interval 90% coverage at 40 points | 0.91 | 0.90 |
| Localization with the true geometry swapped in (`geo_diag`) | 5.71 | 3.90 |
| Controls (400 deployments): calibration / empty / permuted labels / other deployment | 9.52 / 510 / 764 / 659 | 8.02 / 487 / 727 / 652 |

> Superseded 18 November (13.15): the classical reference below (linear least
> squares on first arrivals, 30.1 m) is a weak baseline. Robust classical
> calibration gives 0.69 m median sensor error and 3.5 m localization, ahead of
> every learned B3 model; the readings below that compare against 30.1 m are
> withdrawn.

Two-stage reference (`scratch/context_diag/geo_classical.py`, log
`b3_geo_step3_classical.log`, same transits and donors, 40 points): classical
least-squares calibration (median sensor error 9.05 m, mean 19.3, p90 34.7 on
this pool) fed to the step-1 model trained with position error gives **30.1 m**
(median transit 8.2); the same model with the true positions 3.20; the warm
geometry model 8.02 (median transit 3.84). The learned stage wins in every
straightness bin below.

Where the rest goes (`scratch/context_diag/geo_tail.py`, logs
`b3_geo_step3_tail_{warm,cold}.log`): the calibration transit's straightness
(smallest / largest singular value of the 40 calibration positions). Warm model
(classical + step-1 model in brackets):

| Straightness bin (share) | 0.001-0.063 (10%) | 0.063-0.109 (15%) | 0.109-0.173 (25%) | 0.173-0.245 (25%) | 0.245-0.613 (25%) |
|---|---|---|---|---|---|
| Learned sensor error median / mean (m) | 6.7 / 36.8 | 4.1 / 10.7 | 3.6 / 7.2 | 3.6 / 6.6 | 3.6 / 6.0 |
| Localization MAE (m) | 32.8 (109.1) | 7.62 (42.3) | 5.39 (22.7) | 4.77 (16.6) | 4.26 (12.0) |

The straightest 10% of calibration transits carry 41% of the warm model's
error; the other 90% average 5.3 m. Mirror flips across the transit line are
not the mechanism (only 8% of sensors off by more than 20 m are closer to their
reflection): a nearly straight calibration transit leaves the positions poorly
determined, for the learned stage as for least squares.

Hybrid (evaluation only): the warm localizer with the cold geometry stage gives
7.48 m (median transit 3.67), better than either model as trained, so a better
geometry stage transfers directly.

Reading: (1) with unknown sensor positions and 40 calibration points the model
reaches 8.2 m, against 30.1 m for classical calibration feeding the same
localizer and 2.76 m for the true-positions bound; context is the only source of
the array's location (empty context about 500 m). (2) Warm beats cold on
localization at every size from 20 points and under sensor loss, mainly through
its localizer (3.90 against 5.71 with the true geometry), while the cold run
learned the better geometry stage (median 3.09 against 3.81); one seed each.
Note the warm recipe costs two 80k-step runs. (3) 10 consecutive points are not
enough for either method (226 m learned, 606 m median classical sensor error).
(4) Open oddity: 50 points are worse than 40 for both models and the pilot
(geometry median 3.1 to 4.0 m cold, coverage 0.91 to 0.87), although training
draws sizes 10 to 50 inclusive; not investigated.

Second seeds approved and launched 17 November 21:16
(`scratch/context_diag/queue_b3_step3_s1.sh`, log `queue_b3_step3_s1.log`), seed 1,
cold and warm side by side, same recipe. The warm seed 1 starts from the same
step-1 model as seed 0 (only `B3_ctxreg_lean_pe15_r80k` s0 exists), so only the
geometry stage's initialization and the data order differ. Evaluation tags
`b3_geo_step3_s1*`, plus `geo_tail` per model with the cross-model hybrid
(`b3_geo_step3_s1_tail_{cold,warm}.log`). 

**Second-seed results (21:16 to 23:52; two seeds per start, seed 0 / seed 1):**
best validation cold 10.56 / 15.50, warm 8.90 / 6.70 m.

| 40 calibration points unless stated | cold s0 / s1 | warm s0 / s1 |
|---|---|---|
| Localization MAE (m) | 9.75 / 13.58 (mean 11.7) | 8.17 / **5.75** (mean **7.0**) |
| at 10 / 20 / 50 points | 226 / 48.2 / 10.7; 210 / 38.8 / 17.1 | 226 / 44.0 / 9.8; 138 / 20.4 / 6.9 |
| 3 / 5 / 7 of 10 sensors lost | 11.9 / 17.1 / 68.5; 16.0 / 21.0 / 66.5 | 10.1 / 13.7 / 48.2; 7.1 / 9.9 / 39.7 |
| Learned sensor error median / mean (m) | 3.09 / 8.69; 3.77 / 9.19 | 3.81 / 10.22; 2.92 / 6.51 |
| With the true geometry swapped in | 5.71 / 6.75 | 3.90 / 3.53 |
| Straightest 10% of calibration transits | 34.9 / 31.7 | 32.8 / 14.5 |
| Controls s1: empty / permuted labels / other deployment | 532 / 778 / 638 | 498 / 721 / 683 |

Hybrids (evaluation only): seed 0 warm localizer + cold geometry 7.48 (from
8.02); seed 1 warm localizer + cold geometry 7.86 (from 5.81), cold localizer +
warm geometry 11.71 (from 14.03). Reading: (1) warm beats cold on both seeds,
at every size from 10 points and under every sensor loss; the advantage is
the localizer (3.5 to 3.9 m with the true geometry against 5.7 to 6.8), not the
geometry stage, whose ranking flips between seeds (seed 0's "cold learns the
better geometry" was seed noise). A better geometry stage helps whichever
localizer uses it. (2) Seed spread on B3 is large: 2.4 m between the warm
seeds, 3.8 m between the cold ones, against about 0.25 m on B2; report B3 as
the two-seed mean. Both warm seeds share the step-1 model, so pretraining
variation is not sampled. (3) B3 recipe: warm start (two 80k-step runs). With
unknown positions and 40 calibration points, 7.0 m mean (5.75 to 8.17), against
30.1 m for classical calibration feeding the step-1 localizer and 2.76 m with
the true positions.

Calibration window (`scratch/context_diag/geo_window.py`, log
`b3_geo_step3_window_warm.log`, warm s0 / s1, 400 deployments): first 40
points 8.02 / 5.81; first 45 7.93 / 6.05; all 50 9.33 / 6.92; points 10 to 49
24.9 / 25.2 (median transit only 4.3 / 4.0: tail); every other point 9.56 / 7.20;
first 25 19.2 / 9.6. Transits approach the array and then leave it: median
source distance to the array centroid 629 m at point 0, 481 m at point 10, 828 m
at 40, 973 m at 49; 85% end farther than they start. So the 50-point oddity
comes from the last points (far from the array and, with prefix training,
present in few training contexts: point k appears only when the drawn size
exceeds k). The two causes are not separated. Consequence: the model is
trained and evaluated on contexts that start at the transit's first point; a
calibration window starting elsewhere is out of its training distribution
(training on random windows would be the fix; not run). The headline protocol
(first 40 points) matches training.

**Calibration window on every benchmark (18 November, evaluation only,
`scratch/context_diag/ctx_window.py`, log `ctx_window_all.log`, 400 deployments,
localization MAE in m, seed 0 / seed 1).** All runs so far draw the calibration
context as the FIRST n points of the donor transit (`data.context.sample_mode:
first`, the default); B2 training draws 2 to 40 points, so points 40 to 49 never
appear in a training context.

| Window of the donor transit | [0,10) | [10,20) | [20,30) | [30,40) | [40,50) | 10 spread over the transit | 10 random |
|---|---|---|---|---|---|---|---|
| B2 tone, C | 1.63 / 1.58 | 1.73 / 1.67 | 2.70 / 2.30 | 5.98 / 4.81 | 10.52 / 8.90 | 1.68 / 1.64 | 1.67 / 1.61 |
| Chirp B2, C | 1.20 / 1.27 | 1.24 / 1.34 | 1.56 / 1.75 | 2.73 / 3.60 | 4.15 / 6.33 | 1.19 / 1.26 | 1.19 / 1.26 |

B3, 40 points ([0,40) / [10,50) / 40 spread / 40 random): bound (true positions)
2.77 everywhere; step-1 model with position error 3.20 / 3.27 / 3.24 / 3.23;
geometry models seed 1: cold 14.03 / 34.10 / 17.53 / 18.83, warm 5.81 / 25.19 /
7.02 / 7.40. Transit structure: B2 transits move away from the array (median
source distance to the array centroid 137 m at point 0, 163 at 10, 220 at 20,
308 at 30, 378 at 40, 453 at 49); B3 transits approach and leave (573, 427, 506,
659, 815, 960 m).

Reading: every context-using model trained on prefixes degrades when the
calibration comes from the far end of a transit, while subsets spread over the
transit (mixing near and far points) are as good as the prefix on B2. Models
that do not need the context for positions (B3 with true positions) are
insensitive. The gate-closed ablation uses no context and is unaffected. Two
causes are not separated: far points carry less information, or they are
absent from training contexts. Training on random windows (a contiguous
window at a random start) removes the second; proposed 18 November, implemented
the same day (section 13.14).

### 13.14 Decisions of 18 November: signals, size sweep, window training

**Signals (agreed 18 November):** tone stays for B1 and B2 (same data as the AOR
paper, so the comparison with the legacy models isolates the model; passive
narrowband scenario; MFP is narrowband); chirp for chirp B2 (bridge, same
environments) and B3. The chirp delay features are absolute ranges
(`delay_features` in `data/process_data.py`), so they assume a known waveform
and emission time (cooperative, synchronized source). No chirp B1.

**One size for every benchmark (agreed):** tuned on B2 tone, confirmed on chirp
B2 and B3. The gate-closed ablation follows C's size. The acceptance rule is
left open until the sweep results are in (user, 18 November).

**Options implemented 18 November (opt-in; defaults unchanged):**
- `data.context.sample_mode=window` (calibration regime only; raises
  otherwise): the n context points are consecutive points of the donor transit
  from a uniformly random start. Validation uses the same mode. The online
  collate refuses it. `scripts/train/train_np_geometry.py`, `config/data/_base.yaml`.
- `model.spatial.set_ffn_mult` (default 4) in `ctxreg`: feed-forward width of
  the sensor-set and context layers in units of d. `src/models/ctxreg.py`,
  `config/model/spatial_ctxreg.yaml`.
- `--ctx-start first|random` in `scripts/eval/eval_calibration.py` and
  `scratch/context_diag/geo_eval.py`: calibration window from the donor's first
  point (default) or from a random start (own generator, so position-error and
  sensor-loss draws are unchanged; same windows for every model).

Checks: B2 C s0 and B3 warm s0 predictions on a fixed batch bit-identical
before and after; window collate on B2 validation data: 64/64 contexts are
consecutive points of another transit of the same deployment, 27 distinct
starts (0 to 43), sizes 2 to 40, padding correct; first mode still the donor's
first points; bad modes raise. Evaluators in first mode reproduce earlier
numbers (B2 C s0 1.61 m; B3 warm s0 geometry 3.81 / 10.22 / 18.46 m). Random
start, prefix-trained models: B2 C s0 4.13 m (coverage 50/90/95
0.45/0.80/0.86, overconfident); B3 warm s0 geometry median 4.23, mean 15.0 m.
Smoke runs (one epoch, d192 f2, 2.57 M): window and first both train, save and
reload (`SMOKE_b2_window_d192_f2`, `SMOKE_b2_first_d192_f2`); 17 s per epoch
alone.

Parameters and CPU time (one thread, random weights, 10 context + 50 target
points per call; `scratch/context_diag/bench_size.py`, log `bench_size_cpu1.log`;
GPU time is 11 us per position for every size):

| Size (width, layers, feed-forward) | Parameters | CPU per position |
|---|---|---|
| 256, 6, 4x (C) | 6.10 M | 1.10 ms |
| 256, 6, 2x | 4.52 M | 0.76 ms |
| 256, 4, 4x (context attention at 1-4) | 4.52 M | 0.72 ms |
| 192, 6, 4x | 3.46 M | 0.65 ms |
| 192, 6, 2x | 2.57 M | 0.49 ms |
| 128, 6, 4x | 1.56 M | 0.37 ms |
| gate closed, 256, 6, 4x | 4.92 M | 0.83 ms |

**Size sweep (approved and launched 18 November 10:50, log `queue_size_sweep_b2.log`; first pair
at 32.5 / 28.9 s per epoch side by side, results expected about 16:30):** `scratch/context_diag/queue_size_sweep_b2.sh`,
the six sizes above with window training, seed 0, three pairs side by side;
evaluation at 10 points from the first point and from a random start, sensors
lost 3/5/7, the window profile (`ctx_window.py`), and the prefix-trained C seeds
with a random start.

**B2 size sweep results (trained 10:50 to 15:50, three pairs of about 100 min;
evaluated 15:57; window training, seed 0 each; float32; B2 held-out 2400
transits, 10 calibration points of another transit; MAE in m, mean of three
evaluation seeds, which agree to 0.01-0.02):**

| Size | Params | CPU ms/pos | First 10 points | Random start | [40,50) window | 3 / 5 / 7 sensors lost | 90% coverage |
|---|---|---|---|---|---|---|---|
| d256 l6 f4 (C) | 6.10 M | 1.10 | 1.64 | 1.70 | 1.98 | 2.53 / 5.20 / 38.4 | 0.92 |
| d256 l6 f2 | 4.52 M | 0.76 | 1.86 | 1.94 | 2.30 | 2.82 / 5.87 / 42.9 | 0.92 |
| d256 l4 f4 | 4.52 M | 0.72 | 1.92 | 1.97 | 2.31 | 3.02 / 6.51 / 44.4 | 0.91 |
| d192 l6 f4 | 3.46 M | 0.65 | 1.92 | 1.99 | 2.36 | 2.94 / 6.10 / 43.2 | 0.92 |
| d192 l6 f2 | 2.57 M | 0.49 | 1.98 | 2.06 | 2.47 | 3.05 / 6.43 / 44.7 | 0.92 |
| d128 l6 f4 | 1.56 M | 0.37 | 2.27 | 2.38 | 2.89 | 3.54 / 7.95 / 50.5 | 0.92 |
| Prefix-trained C (s0, s1), for reference | 6.10 M | 1.10 | 1.61 / 1.57 | 4.11 / 3.52 | 10.5 / 8.9 | 2.5 / 5.19 / 36 | 0.92 |

Reading: (1) window training costs 0.03-0.07 m on the first-10-points protocol
and removes the late-window failure (random start 1.70 against 3.5-4.1, last
window 1.98 against 9-10.5); sensor loss unchanged. (2) Every trim costs at least
0.22 m (13%): 4.52 M +0.22 / +0.28, 3.46 M +0.28, 2.57 M +0.34 (21%), 1.56 M
+0.63 (38%); the curve is flat between 4.5 and 2.6 M and drops at 1.56 M; with
sensors lost the gaps grow (5 lost: 5.2 against 5.9-8.0). Width and depth cost
about the same at equal parameters (d256 l4 1.92 against d256 f2 1.86). Seed
spread on B2 is about 0.04 m, so these gaps are real at one seed. No size is
within 0.2 m of C. The last pair trained in 99 min while the B3-env generation
ran (nice 10), the same as the first two pairs (97-104 min). Acceptance rule
not applied (user decides).

User likes the 2.57 M size (d192 l6 f2, 18 November). Extra evaluation, same
protocol (`b2_size_pick_n{1,40}`, mean of three evaluation seeds): 1 point 3.25
(window-trained C 2.58, prefix-trained C 2.30 / 2.26), 40 points 1.73 (window C
1.47, prefix C 1.53 / 1.48). Window training costs about 0.3 m at 1 point.
Against B2 references (float32, 10 points): it is 2.1x better than the
gate-closed ablation (4.14) and 1.8x better than the tone regressor (3.55) at
half their size, about 0.2 m behind the original PFN (1.78 mean; 2.4x its size)
but better with sensors lost (5 lost 6.4 vs 7.8, 7 lost 44.7 vs 59.5), and it
recovers 72% of the context's room (gate closed 4.15 to bound 1.15; C 84%).

**Confirmation round for the 2.57 M size (approved 18 November, launched 16:55;
`scratch/context_diag/queue_small_confirm.sh`, log `queue_small_confirm.log`).**
The model (2.57 M) and its gate-closed ablation at the same settings (identical
overrides plus `ctx_gate=false`, which builds no context branch: 1.90 M), 80k
recipe, window training, two runs at a time: tone B2 model s1 (s0 from the
sweep) and ablation s0, s1 (`PD_B_lean_win_d192_l6_f2`,
`PD_B_nogate_win_d192_l6_f2`); chirp B2 model s0, s1 and ablation s0, s1, s2
(`PD_B_lean_win_d192_l6_f2_chirp`, `PD_B_nogate_win_d192_l6_f2_chirp`).
Evaluation tags `b2_small_*` and `b2c_small_*` (10 points first and random
start, 1 and 40 points, sensors lost 3/5/7, window profile, context controls).
Expected about 5 h. B3-env with both sizes goes into the B3-env training plan.

Tone B2 results (evaluated 19:54; float32, mean of three evaluation seeds; model
s0 / s1, ablation s0 / s1):
| Protocol | 2.57 M model | Its ablation (1.90 M) | C, 6.10 M (window s0 / prefix s0, s1) | 4.92 M ablation |
|---|---|---|---|---|
| 10 points from the first | 1.98 / 2.10 | 4.61 / 4.72 | 1.64 / 1.61, 1.57 | 4.14 / 4.16 |
| 10 points, random start | 2.06 / 2.18 | same | 1.70 / 4.11, 3.52 | same |
| 1 point / 40 points | 3.25, 3.55 / 1.73, 1.83 | | 2.58 / 1.47 (window) | |
| Sensors lost 3 / 5 / 7 | 3.05, 3.23 / 6.40, 6.85 / 45.3, 46.5 | 7.38, 7.55 / 15.8, 16.0 / 77.5, 77.8 | 2.53 / 5.20 / 38.4 (window) | |
| Last window [40,50) | 2.47 / 2.66 | | 1.98 (window) | |
90% interval coverage 0.92 (ablation 0.90). Controls (s0 / s1): empty context
11.9 / 11.7, permuted labels 16.4 / 20.5, another deployment's context 177 / 171,
share of a 10 m label shift passed on 0.33 / 0.33 (C: 8.5 / 8.0, 16.2 / 15.9,
175 / 170, 0.33). Reading: the small model uses its context exactly as C does;
context makes it 2.3x better than its own ablation and recovers 75% of the
room (own ablation 4.67 to bound 1.15; C 84%). Seed spread 0.12 m against 0.04
for C. Its ablation is 0.5 m worse than the 4.92 M ablation, so the trunk size
matters without context too.

Chirp B2 results (round done 22:01; same protocol; model s0 / s1, ablation s0 /
s1 / s2):
| Protocol | 2.57 M model | Its ablation (1.90 M) | C, 6.10 M prefix (s0, s1) | 4.92 M ablation | Physics classical, pinned layout |
|---|---|---|---|---|---|
| 10 points from the first | 1.34 / 1.31 | 4.23 / 4.22 / 4.17 | 1.19 / 1.27 | 2.86 / 4.01 / 4.05 | 1.41 (floor 1.37) |
| 10 points, random start | 1.35 / 1.30 | same | | | |
| 1 point / 40 points | 1.75, 1.70 / 1.29, 1.24 | | 1.45, 1.58 / | | 40 points 1.37 |
| Sensors lost 3 / 5 / 7 | 1.71 / 2.35 / 15.5, 13.3 | 4.7-4.8 / 5.4-5.5 / 14.2-15.9 | 1.5-1.7 / 2.1-2.3 / 11-13 | 3.4-4.6 / 4.2-5.4 / 11-14 | not run |
Window profile flat (1.29-1.39 over all windows, window training works on chirp).
Controls: empty 5.2 / 5.0, another deployment 9.6 / 9.6, permuted labels 9.9 /
10.6, label-shift share 0.39 / 0.36 (C: empty 4.6-4.9, other deployment ~10).
The small ablation is seed-stable (4.17-4.23) where the 4.92 M one was not.
Reading: on chirp B2 the 2.57 M model is 0.1 m behind C, 3.2x better than its
ablation, and 5-7% better than the physics classical baseline that is given
the layout. With 7 sensors lost model and ablation are equal (3 sensors left);
the classical baseline with lost sensors (`classical_drop_b2.py`, the model's
exact transits, donors and lost sensors; layout given, environment fitted from
the 10 points; log `b2c_classical_drop.log`): 1.42 / 1.77 / 2.32 / 5.56 m with
0 / 3 / 5 / 7 lost (model 1.31-1.34 / 1.71 / 2.35 / 13-15; C 1.19-1.27 / 1.5-1.7
/ 2.1-2.3 / 11-13). So on chirp the learned models match classical with up to 5
sensors lost and are 2-3x WORSE with 7 lost: no robustness claim on chirp.

### 13.15 Strong classical baselines (18 November, evaluation only, CPU)

Requested by the user after the B3 results: the earlier classical numbers (linear
least squares on the first-arrival range: 9.05 m median sensor error, 30.1 m
through the step-1 localizer, 21.1 m source localization with the true
positions) used the noisier range and no bias correction. **They were weak
baselines, and the claims built on them ("the learned stage wins about 4x",
"beats classical even given the true positions") are withdrawn.**

Range quality, B3 (true geometry; sources at 0 m, sensors at 1 m, so 2-D): first
arrival bias +6 m below 200 m and -5 m beyond 500 m, scatter (MAD) 3.8 m; peak
range bias +2 m, scatter 1.5 m; outliers above 20 m 0.7%. Chirp B2: bias varies
with the environment (deployment medians -6 to +23 m), scatter within a
deployment 5 to 7.5 m, outliers about 10%.

Methods (`scratch/context_diag/geo_classical_robust.py`, `src_classical_robust.py`,
`src_classical_b2.py`; logs `b3_classical_robust.log`, `b3_src_classical_robust.log`,
`b2chirp_src_classical_robust.log`): ranges bias-corrected with a curve from 300
training layouts (median residual in 25 m bins of the measured range), weights
and Huber scale from the scatter per bin; batched Huber Gauss-Newton with
Levenberg damping, best of several starts (linear solution, its mirror across
the calibration line, the centroid).

**B3, 40 calibration points, same 20 000 transits and donors:**

| Pipeline | Sensor error median / mean (m) | Localization MAE (m) |
|---|---|---|
| Linear LS calibration (first arrival) + step-1 localizer (old baseline) | 9.05 / 19.3 | 30.1 |
| Nonlinear LS, first arrival + step-1 localizer | 5.21 / 13.5 | 23.5 |
| Robust, first, corrected + step-1 localizer | 3.34 / 5.08 | 7.56 |
| **Robust, peak, corrected + step-1 localizer** | **0.69 / 1.28** | **3.99** |
| Robust, both ranges, corrected + step-1 localizer | 0.88 / 1.43 | 4.10 |
| **Fully classical: robust calibration + robust trilateration (peak / both)** | 0.69 | **3.53 / 3.46** |
| Classical robust trilateration with the TRUE positions (peak / both) | - | 2.83 / 2.76 |
| C given the true positions (bound model) | - | 2.76 |
| Learned end to end, warm start (s0 / s1) | 3.81 / 10.2; 2.92 / 6.51 | 8.17 / 5.75 |

Straightest 10% of calibration transits: robust classical calibration + step-1
localizer 6.5 m, fully classical 4.4 m, learned warm 32.8 / 14.5 m.

**Chirp B2 (known sensor positions, 10 calibration points, 2400 transits):**
robust classical trilateration with the training curve only: first 9.41, peak
8.01 m; re-centring each deployment's ranges by the calibration points' pooled
median residual (the classical use of the context): first 6.73, **peak 4.25 m**
(per-sensor re-centring from 10 points is too noisy: 9.6 to 10.9). Learned: C
1.19 / 1.27 m, gate-closed ablation 2.86 / 4.01 / 4.05 m.

Reading: (1) on B3 (one fixed, known environment, clean direct-path ranges)
classical ranging is close to optimal: with the true positions it equals C
(2.76 m), and the fully classical pipeline with unknown positions (3.5 m) beats
every learned B3 model, whose geometry stage is four times worse than robust
calibration (median 2.9 to 3.8 against 0.69 m). (2) On chirp B2, where the
channel changes between deployments, C beats the strongest classical pipeline
3.5 times (1.2 against 4.25 m), and the context-free ablation is about as good as
classical with context. Learning pays where the environment is uncertain, not
where ranges are clean.

> Superseded 18 November (13.16): reading (2) used a weak chirp B2 baseline.
> The physics fit (sound speed and depth fitted from the calibration points)
> gives 1.41 m, so C is 10-15% better, not 3.5x. Reading (1) stands. (3) The B3 window and 5-seed campaign should wait for a
decision on what B3 is for (proposed 18 November).

**Classical calibration under varying environments** (`scratch/context_diag/geo_classical_b2.py`,
log `b2chirp_geo_classical.log`): chirp B2 has ONE array layout and 3200
environments (6 transits each), so it cannot serve as a learned B3 (the layout
would be memorized), but the classical method can be run with the positions
hidden. 40 calibration points, robust fit on corrected peak ranges, alternating
with a per-deployment bias: sensor error median 11.7 to 12.4 m (mean 16.6 to 17.1;
B3: 0.69 / 1.28), full classical localization 15.4 to 15.7 m (B3: 3.5); with the
true positions and the pooled bias 3.47 m; C given the true positions 1.19 /
1.27 m. Part of the gap may be geometry (B2 transits recede radially from 137 to
453 m) rather than the channel; not separated.

Why classical wins on B3 (reasoning, 18 November): the calibration points
determine the positions almost exactly there (40 ranges per sensor with about
1.9 m scatter and 0.7% outliers, 2 unknowns), classical solves r = |p - s|
exactly, and the learned stage approximates trilateration (sub-metre precision
over a +-700 m area); the localizer is not the problem (with the true positions
C equals classical). The channel is fixed and benign, so B3 is a pure geometry
problem. Options proposed: (A) a B3 with varying environments (random layouts x
B2-like channels, chirp), where classical calibration degrades to about 12 m;
(B) a geometry stage with an exact differentiable solver (learned per-point range
corrections and confidences from the records, robust Gauss-Newton inside the
model, its covariance as C's uncertainty input).

**Step 2 code (implemented 17 November during step 1; not trained yet):** opt-in
`model.spatial.ctx_geometry=true` in `ctxreg` (`GeometryStage`, 0.63 M, options
`geo_d_model`, `geo_layers`, `geo_sensor_layers`, `geo_heads`, `geo_weight`), with
`model.frame=absolute` (the registry refuses the centroid wrapper, which reads
the true positions). The frame is the calibration points' centroid plus the
estimated array centroid; C receives the estimated positions relative to their
centroid and each sensor's log standard deviation (`SetBody(pos_dim=4)`); the
true positions enter only the auxiliary NLL. `ctx_drop` is off in this mode.
The trainer sets the label statistics (`set_y_stats`). Checks: an old lean
checkpoint predicts bit-identically on B2 (1.61 m); moving the true positions
by 50 m, or not passing them, changes no prediction (also through
`eval_calibration.py --pos-err 20` on B3); shifting the context labels shifts
predictions and estimated positions by exactly that amount; gradients reach
every parameter; empty contexts, partial contexts and lost sensors run. Smoke
run through the trainer on 50 layouts (`SMOKE_b3_geo`, 2 epochs) fine.
Evaluation: `scratch/context_diag/geo_eval.py` (sensor-position error and
interval coverage per context size). Pilot script ready, not launched:
`scratch/context_diag/queue_b3_step2_pilot.sh` (20k steps, one seed).

### 13.16 B3-env dataset: B3 with varying environments (generation launched 18 November, 14:17)

Decision (user, 18 November): no exact solver inside the model (option B
rejected); generate option A, rich and big enough to train C properly, however
long it takes.

Recipe (`scratch/gen_calib_env.sh`, log `scratch/gen_calib_env.log`, output
`data/calib_env/`):
- Layout and transits exactly B3's: random 10-sensor array per deployment
  (aperture_frac 0.20, offset_frac 0.3), Hermite transits at 2-5 m/s, 50 points.
  The array is fitted to a 50-trajectory field as in B3 and the first 20 are
  simulated (new option `random_task.layout.field_n_traj=50`). With B3's seed
  the generator reproduces B3's layouts and trajectories bit for bit (checked on
  sets 0 and 1).
- Environment drawn per deployment from B2's prior (depth 30-120 m, c 1470-1540
  m/s, bottom 0.70-0.95 c, spreading 1.4-2.0, receivers 1-5 m above the bottom,
  source at the surface).
- B3's chirp and features (B 300 Hz, df 0.5 Hz, absolute delay, matched filter,
  SNR 10 dB, theta 0.1; 4 delay features per sensor, `scratch/preprocess_10k.py`).
- 20 000 deployments x 20 transits (split 16 000 / 2 000 / 2 000 by array
  centroid, as B3): 2x B3's deployments, 4x the transits of B3's training cell,
  5x chirp B2's environments.
- Seeds: master_seed 100000 (layouts 101000+p, transits 102000+p), environments
  150000+p (`env_seed_offset=50000`); disjoint from B3 and B2 (master 11).
- Cells for a data-scaling check: `g16000_t20`, `g16000_t10`, `g8000_t10`,
  `g4000_t10`; shared validation 2 000 deployments x 10 transits.
- After processing, the script runs `scratch/check_calib_env.py` (log
  `scratch/gen_calib_env/checks.log`) and the model-free classical baseline
  with positions hidden, `geo_classical_b2.py --n 40` (log
  `scratch/context_diag/b3env_geo_classical.log`).

Generator changes (opt-in, defaults unchanged): `make_trajectories` no longer
simulates a whole channel only to draw the trajectories and throw the channel
away (trajectories bit-identical, cost per deployment about halved);
`random_task.layout.field_n_traj`; `channel.save_float32` (records saved in
float32, half the disk; the features are float32 anyway).

Cost: about 1.1 s per deployment with 5-6 lanes of 10 workers next to the GPU
sweep (nice 10), so about 6-7 h of generation, then about 40 min of processing.

Dry run (60 deployments in the scratchpad, whole pipeline, 1.5 min):
| | B3 | B3-env (dry run) |
|---|---|---|
| Array span; transit-array distance at points 0 / 49 | 286 m; 429 / 970 m | 283 m; 403 / 956 m |
| Peak-range bias across deployments, p5 / p95 | -0.3 / -0.2 m | -12.7 / +12.5 m |
| Peak-range scatter within a deployment | 1.9 m | 4.9 m |
| Classical calibration, sensor error median (40 points) | 0.69 m | 12.4 m |
| Full classical localization | 3.5 m | 21 m (7.3 m with true positions) |
The dry run's classical numbers are from 20 held-out deployments and a range
curve from only 40 training layouts; the full run replaces them. The classical
baseline here is 2-D with an additive per-deployment bias; the bias from a
wrong sound speed is proportional to range, and depth adds a slant-range
offset, so a fair strong baseline should also fit a per-deployment range scale
(effective sound speed) and the water depth. To do before any comparison.

**Generation result (18 November).** Generation 14:17-20:31 (373 min), 20 000 /
20 000 deployments, 20 manifests, 450 GB raw; processing 64 min (train 320 000,
val 40 000, test 40 000 transits); cells built (`make_cells.py` prints "GB
resident" for what is really MB / 1024: g16000_t20 is about 3.2 GB in memory,
2.7 GB on disk). Checks (`scratch/gen_calib_env/checks.log`): 20 000 environments
inside the prior, source at the surface; 20 000 distinct layouts, distinct
transits; array span 284 m (B3 285), transit-array distance at points
0/10/20/30/40/49 412/437/534/675/821/960 m (B3 413/439/535/675/821/965);
features finite. Peak-range bias across deployments p5/p50/p95 -19.3 / -2.7 /
+14.0 m (B3 -0.3 / -0.2 / -0.2), scatter within a deployment 4.3 m (B3 1.9),
outliers above 20 m 0.3%. The weak classical baseline (`geo_classical_b2.py`,
bias curve against horizontal range, no scale): sensor error median 12.1 m,
localization 22.1 m (true positions 6.5 m).

**Physics check: the environment enters the timing through two numbers.**
Against R = (1500 / c) * sqrt(h^2 + dz^2), with c the water sound speed and dz
= depth - receiver height (source at the surface), the peak range is off by
-0.2 m with scatter 1.9 m at every range (0 to 3000 m), and the per-deployment
bias is -0.3 / -0.2 / -0.1 m (p5/p50/p95): exactly B3's ranging. The first
arrival is -6.6 m with scatter 3.5 m. The bottom (c2, spreading) does not touch
the delays. So on chirp data the environment is a 2-parameter range model, and
a classical method can fit it.

**Physics-based classical baseline** (`scratch/context_diag/geo_classical_env.py`,
CPU): from the first n points of another transit, robust LM (Huber 3 m) jointly
on s = 1500 / c, dz and the 10 sensor positions (22 unknowns), linear sensor
start at three scales x two depths, per-sensor mirror check; targets
trilaterated with the slant model. Told neither the layout nor the environment.
Smoke test, 20 B3-env deployments (400 transits), 40 points:
| | Localization MAE |
|---|---|
| Ranging floor (true positions, true environment) | 2.71 |
| True positions, environment fitted (c error 0.6 m/s, dz error 0.4 m) | 2.71 |
| Positions fitted (sensor error median 0.73 m), true environment | 3.26 |
| Fully classical: positions and environment fitted (sensor 1.31 m, c 1.1 m/s, dz 1.0 m) | 3.83 |
Full run (400 deployments, 8000 transits, 40 points; `b3env_geo_physics.log`):
floor 2.92; true positions + environment fitted 2.92 (c error 0.5 m/s, dz 0.5
m); positions fitted with the true environment 3.55 (sensor error 0.76 m);
**fully classical 4.42 m** (sensor error median 1.43 m, p90 6.1; c 1.1 m/s, dz
1.7 m). So B3-env costs the classical method about 0.9 m over B3 (3.5 m). With 10
points: true positions + environment fitted 3.02; positions fitted 204 m even
with the true environment; fully classical 193 m (10 points of a transit cannot
place the sensors; the learned B3 model also collapsed there, 226 m). Chirp B2
with 40 points, positions hidden: positions fitted with the true environment
1.76, fully classical 2.09 m (sensor error 1.07 m); environment fitted with the
pinned layout 1.37.

Chirp B2 with the same baseline (`b2c_geo_physics.log`, 400 deployments, 10
points; the layout is pinned, so true positions is the fair setting): floor
1.37 m, environment fitted 1.41 m (c error 1.7 m/s, dz 0.5 m). **C on chirp B2 is
1.19 / 1.27 m, so the 13.15 comparison against classical 4.25 m was against a
weak baseline: C beats the physics baseline by 10-15%, not 3.5x.** Fitting the
positions from 10 points of a B2 transit fails (111 m), which does not matter on
B2.

**Decision (18 November, evening).** Options laid out to the user: (a) train on
B3-env as planned; (b) present chirp as the regime where classical geometry is
the right tool and put the learned claim on tone; (c) harder chirp physics
(sound-speed profiles; needs a new propagation model); (d) the missing tone
dataset, random layouts x varying environments, positions known. The user
approved a staged (a) and the dry run for (d).

Staged (a), step 1 (launched 22:38, `scratch/context_diag/queue_b3env_step1.sh`,
log `queue_b3env_step1.log`): the 2.57 M model given the true positions
(`B3E_small_win_r80k`, bound; compare classical 2.92 m) and trained with
sensor-position error sd U(0, 15) m (`B3E_small_win_pe15_r80k`, warm start for
step 2), one seed each, cell `g16000_t20`, 80k recipe (12 epochs x 6667 steps,
warm-up 1 epoch), window calibration context 10-50 points, validation at 40.
2.49 M parameters with the chirp input. Evaluation tags `b3env_step1_*`.
Step 2 (the model estimating positions, warm start, one seed) follows; rule:
within about 0.5 m of fully classical (4.42 m) -> 5 seeds and both sizes; 6 m
or worse -> stop and report as the limit of the learned approach.

Step 1 results (19 November 00:15; one seed each; eval seed 0, held-out split;
best validation at the last epoch for both, 3.50 / 4.59, so still improving):
| Calibration points | 10 | 20 | 40 | 50 | 40, random start |
|---|---|---|---|---|---|
| Bound, true positions (`true`) | 3.97 | 3.63 | **3.39** | 3.36 | 3.40 |
| Trained with position error, at true positions (`pe15`) | 5.19 | 4.62 | 4.47 | 4.53 | 4.47 |
| Classical, true positions, environment fitted | 3.02 | | 2.92 | | |
Position error at 40 points, 5 / 10 / 15 / 20 m: `true` 12.5 / 25.8 / 40.4 /
56.1 (coverage collapses), `pe15` 6.36 / 9.49 / 13.4 / 18.3 (90% coverage 0.93 /
0.91 / 0.88 / 0.86). Controls on the classical baseline's own 400 deployments
(`ctx_controls`, same donors): `true` 3.44 at 40 points (classical 2.92), 4.03 at
10, empty context 7.52, permuted labels 28.3, another deployment 44.2; `pe15`
4.56 / 5.30 / 10.6 / 60.4 / 60.3. Coverage at true positions 0.95-0.96 for 90%
(intervals a little wide).
Reading: the context supplies the environment (empty 7.5 against 3.4), but even
given the true positions the learned model is 0.5 m (16%) behind the classical
fit (3.44 against 2.92 on the same transits; on B3 it matched it, 2.76), and the
position-error-trained localizer at true positions (4.47) already equals fully
classical (4.42). Step 2 adds the model's own position estimate (on B3 3-4 m
median with a heavy tail; `pe15` gives 6.4 m at 5 m error), so it cannot come
within 0.5 m of 4.42: by the agreed rule (a) stops here. Step 2 not launched;
asked the user whether to run it only to put a number on the gap.

> Later: step 2 was run at 160k steps on 19 November (13.18), and the work on
> B3-env continued with the synthetic pilot and the transplant (13.19-13.29).
### 13.17 B1+B2 (formerly option (d)): tone with unseen layouts and unseen environments, positions known (dry run 18 November)

B1 is random layouts x one environment and B2 one pinned layout x sampled
environments; no tone dataset varies both. Recipe (`scratch/gen_tone_env.sh`,
checks `scratch/check_tone_env.py`, default output `data/tone_env`): B1's layout
recipe (aperture_frac 0.5, offset_frac 0.3, array fitted to the deployment's
own transits, distinct Hermite transits at the default speed), B2's environment
prior per deployment, B1/B2's tone (sinusoid, df 50, SNR 10 dB, theta 0.1,
features (50, 2010)), master_seed 200000 and env seeds 250000+p (disjoint from
B1/B2, B3, B3-env). Default size 10 000 deployments x 6 transits, split 8000 /
1000 / 1000 (to be confirmed after the dry run). Dry run: 60 deployments in the
scratchpad (`.../scratchpad/tone_dry`), launched 22:42.

Dry run result (22:42, 60 deployments, 2 lanes x 10 workers): generation 17 s
(about 0.55 s per deployment per lane), processing 1 s, raw 7.0 MB per
deployment. Checks pass: environments inside the prior, source at the surface,
60 distinct layouts, features (50, 2010) float32 finite. Geometry: array span
294 m = B2's pinned array (293 m; B1 236 m, whose arrays are fitted to 3
transits instead of 6); transit-array distance at points 0/10/20/30/40/49
190/193/222/299/362/424 m (B2 141/164/224/311/382/456, B1 207/194/203/253/302/370).
So with 6 transits per deployment this is B2 with the layout freed.
Full size proposed to the user, not launched: memory, not generation time, is
the limit (tone features are about 0.4 MB per transit, about 0.5 MB resident).

Subset results (19 November, 22:50; cell g8000_t6 = 8000 deployments x 6 transits,
80k recipe, window context; evaluation on the 4000 held-out deployments, three
evaluation seeds averaged; all-50-point MAE in m; queue `scratch/context_diag/queue_b1b2.sh`,
logs `b12_g8k_*`):
| Model | first 10 pts | random window | 1 pt | 40 pts | lost 3 / 5 / 7 | 90% cov |
|---|---|---|---|---|---|---|
| 2.57 M (s0 / s1) | 3.38 / 3.47 | 3.50 / 3.56 | 5.21 / 5.26 | 3.05 / 3.09 | 5.2 / 10.4 / 55 | 0.90 |
| gate-closed ablation 1.90 M (s0 / s1) | 6.78 / 6.90 | same | same | same | 10.5 / 20.9 / 92.5 | 0.90 |
| C 6.10 M (s0) | 2.79 | 2.90 | 4.06 | 2.53 | 4.3 / 8.3 / 47 | 0.91 |
| true-environment bound (regressor_env, trained on the FULL 16k training split) | 2.09 (points 11-50: 2.37) | | | | 3.2 / 6.3 / 42 | 0.93 |
| MFP, environment fitted from 10 points (800 deployments) | 16.98 | | | | | |
Room ablation -> bound 4.7 m: 2.57 M takes 72%, C 85% (tone B2: 75% / 84%).
Controls (s0; s1 equal): own context 3.36, empty 14.9, foreign deployment 199
(median point 139: a foreign layout's features make the environment estimate
absurd), permuted labels 17.7, labels shifted 10 m -> predictions move 1.87 m
(0.19 of the shift: the context gives the environment, not the frame).
Cross-evaluation (same checkpoints, first 10 points): on B2 2.57 M 1.94 / 2.00
(B2-trained 2.57 M 1.98 / 2.10), C 1.68 (B2-trained C 1.61 / 1.57), ablation 4.9;
so the B1+B2 model is as good as the B2 specialist on B2. On B1: 16-18 m, ablation
14-15 m: caused entirely by B1's second channel option theta 0.2 (B1 has 0.1 and
0.2; B1+B2 and B2 only 0.1), `b1_theta_split.py` (600 B1 deployments): theta 0.1
2.57 M 2.94, C 2.67, ablation 6.27 vs B1 specialists 2.19 (attention) / 2.14 (gate
closed); theta 0.2 2.57 M 30.3, C 34.8, ablation 24.9 vs specialists 4.4. So on
B1's in-distribution half the generalist is 0.5 m behind the fixed-environment
specialist. The full-cell run (B12_small_win_g16k) died of CUDA OOM at 21:24 (it
started in the same minute as the synthetic pilot, 9 GB); relaunched behind the
pilot by `queue_b1b2_g16k.sh` (starts about 01:30, alone on the GPU).
What theta is (data/acoustic_data_generator.py, generate_params(options=theta)):
one multiplier on all random channel variability: scattered-arrival amplitude
mu_p x theta and number of intra-paths Sp = int(20 theta) (2 at 0.1, 4 at 0.2),
so every non-direct path carries a factor ~mu_p Sp^1.5..2 = 0.007-0.01 at 0.1 vs
0.04-0.08 at 0.2 (6-8x stronger relative to the direct path); roughness
variances sig2s, sig2b x theta (delay jitter x sqrt 2); slow wander of depth and
heights x theta (quirk: hr_bnd and d_bnd are copied from ht_bnd, so the range
wander is bounded at +-theta m, not +-10 theta). Feature marginals do not show
it (B1 theta 0.1 vs 0.2: same power, same spectrum to 2e-4, same
autocorrelation; RMS amplitude vs range identical), so the shift is in the
feature-to-position relation, which training on theta 0.1 alone never had to
cover; the context models do worse than the ablation there (30-35 vs 25 m): the
theta 0.2 calibration points are read as a wrong environment inside the prior.
Generalists robust to theta need theta in the prior (e.g. channel_options
[0.1, 0.2] as in B1: 2x raw, about 180 GB, about 2 h generation + processing).


### 13.18 Is the classical baseline unrealistically favoured? (19 November, evaluation only)

Audit (user question): the fully classical path uses only what the learned model
also gets (calibration labels and the peak ranges); true positions and
environments enter only the reference rows and the error metrics. Its real
advantage is structural: the simulator has no model mismatch (isovelocity water,
flat bottom with one shared receiver height, direct-path peaks, synchronized
clocks, exact calibration labels, Gaussian noise), so least squares on the exact
model is near-optimal; the learned model must learn the same model
approximately. Smaller design-time advantages: the model form, the peak range
and the Huber scale were chosen from held-out (validation) truth.

Check 1, design choices from training data only (`physics_check_train.py`,
logs `b3env_physics_train.log`, `b3_physics_train.log`; 300 training deployments
of `calib_env/cells/g4000_t10` and `calib_10k/cells/g8000_t10`): the same model
wins on both, peak range = (1500 / c) x slant range, bias -0.21 / -0.25 m,
scatter 1.85 m, outliers above 20 m 0.02% / 0.01%; next best (first arrival on
the same model) has scatter 3.55 m. On B3 the environment is fixed (c 1500,
dz 49) so slant and scaled slant coincide. Training-derived Huber scale 1.5 x
1.85 = 2.78 m (3 m used). Sensitivity runs (Huber 2.78 / 2 / 5 m, fully
classical B3-env) and check 2 (calibration-label noise sd 2 and 5 m per axis,
classical and learned) launched 09:52 via `queue_realism_checks.sh` (opt-in
`--label-noise` in `eval_calibration.py`, `geo_classical_env.py`,
`classical_drop_b2.py`; `geo_classical_env.py` also got `--fixed-env` and
`--variants`); noise 0 reproduces the earlier learned numbers exactly.

Results (queue done 10:32; logs `realism_*.log`):
Huber sensitivity, fully classical B3-env (40 points): 2 m 4.74, 2.78 m
(training-derived) 4.44, 3 m 4.42, 5 m 4.42. Insensitive at and above the
training-derived scale, so check 1 changes nothing.
Calibration-label noise (sd per axis 0 / 2 / 5 m; targets exact; models not
trained with label noise; classical not told the noise):
| Setting | Method | 0 m | 2 m | 5 m |
|---|---|---|---|---|
| B3-env, positions given, 40 pts | classical, environment fitted | 2.92 | 3.04 | 3.48 |
| | learned bound (2.57 M) | 3.39 | 3.44 | 3.85 |
| | learned, trained with position error, at true positions | 4.47 | 4.66 | 5.89 |
| B3-env, positions unknown, 40 pts | fully classical | 4.42 | 7.45 | 14.50 |
| | (sensor error median) | 1.43 | 3.34 | 7.73 |
| B3, positions unknown, 40 pts | classical, environment known (`geo_classical_env --fixed-env 1500,49`) | 3.51 | 4.86 | 9.34 |
| | (sensor error median) | 0.74 | 1.23 | 2.66 |
| | learned end to end, warm s0 / s1 | 8.17 / 5.75 | 8.72 / 6.41 | 13.54 / 10.07 |
| | B3 bound (ignores its context) | 2.76 | 2.76 | 2.76 |
| Chirp B2, layout given, 10 pts | classical, environment fitted (same noise draws) | 1.42 | 1.63 | 2.40 |
| | C s0 / s1 | 1.20 / 1.28 | 1.76 / 1.68 | 3.89 / 3.19 |
Learned 90% coverage drops with label noise (B3 warm 0.93 -> 0.89 -> 0.67-0.71).
Reading: (1) with positions unknown, label noise hits classical hardest (sensor
positions inherit the label error: B3-env 4.4 -> 14.5 m at 5 m) but it stays
ahead of the learned end-to-end model on B3 (5 m: 9.3 against 10.1 / 13.5; the
ratio shrinks from 2.0 to 1.3); (2) with positions given, both degrade mildly
and the 0.4-0.5 m classical lead on B3-env holds; (3) on chirp B2 C loses its
edge: equal at 2 m, 1.5x worse than classical at 5 m, so C is the MORE
label-noise sensitive method there (it was never trained with noisy labels).
Neither side was tuned for label noise; a fair version would train the learned
models with label-noise augmentation and give the classical fit the noise level.

Label-noise check on tone B2 (approved 19 November, launched 10:49,
`scratch/context_diag/queue_label_noise_tone.sh`, log `queue_label_noise_tone.log`):
10 calibration points with sd 0 / 2 / 5 m per axis (40 points at 0 / 5 m) for C
prefix s0/s1, C window s0, the 2.57 M model s0/s1, the original PFN s0/s1
(tags `lab_tone_n*_e*`); MFP with the environment refitted from the noisy
calibration points (new opt-in `b2_focal.py --label-noise`, outputs
`b2_focal_lab{2,5}.npz`, logs `lab_tone_focal_fit*.log`, `lab_tone_mfp*.log`).
Noise 0 reproduces the earlier numbers (C 1.61 / 1.56, small 1.98 / 2.10, PFN
1.81 / 1.75). Decision on label-noise augmentation waits for this.
Clarified to the user: option (d) is not B3 on tone; its sensor positions are
known (B1 x B2). Tone cannot do the unknown-positions task (no travel times;
context does not correct positions on tone, 13.12), so that task stays chirp.

Tone B2 label-noise results (11:52; learned: mean of eval seeds 0-2; MFP: eval
seed 0 protocol of `b2_mfp.py`, all points):
| 10 calibration points | 0 m | 2 m | 5 m | 40 points, 0 / 5 m |
|---|---|---|---|---|
| C prefix s0 / s1 | 1.62 / 1.57 | 1.76 / 1.72 | 2.29 / 2.28 | 1.53, 1.48 / 1.88, 1.86 |
| C window s0 | 1.64 | 1.78 | 2.32 | 1.47 / 1.79 |
| 2.57 M s0 / s1 | 1.98 / 2.10 | 2.09 / 2.19 | 2.59 / 2.65 | 1.73, 1.83 / 2.00, 2.07 |
| Original PFN s0 / s1 | 1.81 / 1.75 | 1.90 / 1.84 | 2.27 / 2.21 | 1.78, 1.72 / 2.01, 1.94 |
| MFP, environment refitted from the noisy points | 13.51 | 13.66 | 12.81 | |
| Gate-closed ablation (no context) / true-environment bound | 4.14 / 4.16; 1.13 / 1.17 | same | same | |
90% coverage of C falls 0.92 -> 0.86 -> 0.64 (2.57 M 0.92 -> 0.68; PFN
0.98 -> 0.94 -> 0.83). MFP's environment fit barely changes (median |c error|
11.6 -> 15.2 -> 16.1 m/s; depth 1.4 -> 1.3 -> 1.5 m): its error is dominated by
the fit itself. Reading: on tone the learned models are robust in error (C +0.7
m at 5 m with 10 points, +0.35 m with 40; still 1.8x better than no context and
5.6x better than MFP) but become overconfident; on chirp B2 the same noise
nearly tripled C's error (1.24 -> 3.54). Label-noise augmentation is not needed
for the tone error claim; it would fix the tone coverage and is needed for any
chirp comparison under GPS noise.

> Superseded 20 November (13.22, decision 3): label-noise augmentation goes
> into every final run, tone included.

Classical vs number of calibration points (`queue_ctx_size_classical.sh`, logs
`ctxsize_*.log`):
| Points | 1 | 2 | 5 | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|---|---|
| Chirp B2 classical, layout given | 1.71 | 1.57 | 1.46 | 1.42 | | | 1.37 | |
| Chirp B2 C s0 / s1 (2.57 M) | 1.45 / 1.58 (1.70-1.75) | | | 1.19 / 1.27 (1.31-1.34) | | | (1.24-1.29) | |
| B3 classical, environment known, positions fitted | | | | 175.5 (median transit 21.8) | 19.9 (3.8) | 4.77 | 3.51 | 3.24 |
| B3 learned end to end, warm s0 / s1 | | | | 226 / 138 | 44.0 / 20.4 | | 8.17 / 5.75 | 9.76 / 6.9 |
| B3-env classical, true positions, environment fitted | | | | 3.02 | 2.95 | 2.93 | 2.92 | |
| B3-env learned bound (2.57 M) | | | | 3.97 | 3.63 | | 3.39 | 3.36 |
| B3-env fully classical | | | | 193 | 25.6 (6.1) | 6.28 (4.1) | 4.42 | |
Reading: with positions known, classical is flat from 10 points (B3-env 3.02 ->
2.92) while the learned bound gains 0.6 m; on chirp B2 both gain about 0.3 m
from 1 to 10 points and C stays ahead at 1 point. With positions unknown both
need many points: at 10 everything fails, at 20 classical and the better learned
seed are equal (19.9 against 20.4), and from 30 points classical converges
(4.8, 3.5, 3.2) while the learned model stops at 5.8-8.2 and gets worse at 50.

**19 November, user decisions after the label-noise and context-size checks:**
(1) B1+B2 generated at 20 000 x 6 (split 16 000 / 2 000 / 2 000), launched 12:01:
`scratch/gen_b1b2.sh` (renamed from gen_tone_env.sh; checks `scratch/check_b1b2.py`),
output `data/b1b2/`, log `scratch/gen_b1b2.log`. Processing holds the train pool
in memory (96 000 transits x 0.4 MB, about 40 GB). (2) B3-env step 2 with twice
the budget (160k steps, 24 epochs), launched 12:03: `queue_b3env_step2.sh`, runs
`B3E_small_win_geo_warm_r160k` s0, s1 (3.12 M: 2.49 M + 0.63 M geometry stage,
warm from `B3E_small_win_pe15_r80k` s0, 121 tensors copied), then the bound at
the same budget `B3E_small_win_r160k` s0. Note the cosine schedule ends at lr 0,
so "best at the last epoch" is expected; longer training tests whether the
plateau is real. Label-noise augmentation not run (not needed for tone).

**B1+B2 generated (19 November 13:04).** Generation 12:01-12:40 (38 min, 20 / 20
chunks exit 0), raw 91 GB; processing 19 min (`process_data.py --mode geometry`,
centroid split as B1: train 96 000 transits / 16 000 deployments, val and test
12 000 / 2 000 each; train_data.pkl 38.7 GB, val and test 4.8 GB each). Checks
(`scratch/gen_b1b2/checks.log`): 20 000 environments inside the prior, source at
the surface, 20 000 distinct layouts, X (50, 2010) float32 finite; array span 295
m (p10/p90 238/350; B1 244), transit-array distance at points 0/10/20/30/40/49
199/206/231/293/358/429 m (B1 214/194/211/259/308/374). 475 GB free.
Training plan proposed to the user (not launched).

**B1+B2 training plan approved (19 November) with C for one seed; queue launched
13:20** (`scratch/context_diag/queue_b1b2.sh`, log `queue_b1b2.log`). Cells
`data/b1b2/cells/g8000_t6` (48 000 transits) and `g16000_t6` (96 000), shared
validation 2000 deployments x 2 transits (`make_cells.py --val-traj 2`). Runs
(80k recipe, window context): `B12_small_win_g8k` s0 s1, `B12_nogate_win_g8k` s0
s1, `B12_lean_win_g8k` (C) s0 on the 8k cell (80 epochs, warm-up 4); then
`B12_small_win_g16k` s0 on the full cell alone (40 epochs, warm-up 2).
References: true-environment bound (`regressor_env.py`, new opt-in
`--data-dir/--raw-root/--out-dir`; cache `output/eval_paper/baselines/b1b2_cache`)
and MFP with the environment fitted from 10 calibration points (`b2_focal.py
--data-root`, new opt-in; `b2_mfp.py --data-dir`; 800 deployments). GPU: one slot
while the B3-env 160k bound trains, two afterwards; starts when step 2 finishes
training (about 15:35; step 2 epochs take 8.7 min, validation MAE 20.6-23.0 m at
epoch 8 of 24). Evaluation tags `b12_g8k_*`, `b12_g16k_*` (10 points first and
random start, 1 and 40 points, sensors lost 3/5/7, cross-evaluation on B1 and
B2, controls).

Progress 19 November 15:13: B1+B2 feature cache extracted (13:31); MFP with the
environment fitted from 10 calibration points on B1+B2 (800 deployments, 4800
transits, `b1b2_mfp_focal.log`): **16.98 m** all points (19.40 points 11-50,
median point 3.34 m, 59% within 5 m; B2: 13.51); environment fit median |error|
depth 1.5 m, c 12.3 m/s (B2 1.4 m, 11.6 m/s). B3-env step 2 at epoch 20 / 24:
validation MAE (40 points) s0 12.2 m, s1 16.3 m (B3 warm step 3 ended at 8.9 m
validation, 8.17 test; B3-env fully classical 4.42 m).

**B3-env step 2 results (trained 15:40, evaluated 15:57; 160k steps, 3.12 M,
warm start; eval seed 0; s0 / s1):**
| Calibration points | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|
| Learned end to end (positions estimated) | 186 / 219 | 34.1 / 43.9 | 13.0 / 16.0 | **9.32 / 11.56** | 8.98 / 10.98 |
| Learned sensor error median (geo_eval, 400 deployments) | 86 / 112 | 12.6 / 14.3 | 10.1 / 11.4 | 10.5 / 12.1 | 11.7 / 13.4 |
| Fully classical | 193 | 25.6 | 6.28 | **4.42** | |
| Classical sensor error median | | 5.2 | 2.3 | 1.4 | |
40 points from a random start 9.59 / 12.15 (window training: no late-window
failure); sensors lost 3 / 5 / 7: 11.0 / 14.6 / 47.8 and 13.7 / 18.0 / 53.8; 90%
coverage 0.93-0.94. Controls (400 deployments): own context 8.51 / 11.16, empty
782 / 518, permuted labels 733 / 727, another deployment 678 / 656. geo_diag:
with the true geometry swapped in 5.74 / 6.50 (the localizer adapted to
estimated positions loses 2.4-3.1 m against the 3.39 m bound). Reading: classical
wins at every context size; at 40 points 2.1-2.6x (mean 10.4 against 4.42). The
learned sensor estimate (median 10.5-12.1 m) is 7-8x worse than classical (1.43
m) and does not improve beyond 30 points. By the agreed rule (6 m or worse)
option (a) stops here: B3-env enters the paper as the case where classical
geometry is the right tool.

> Later: the stop rule was overridden on 19 November; the synthetic pilot and
> the transplant followed (13.19-13.29). B3-env's role in the paper is decided
> after the transplant. 160k bound `B3E_small_win_r160k` at epoch 19 / 24,
validation 3.46 (80k: 3.50).
B1+B2: `B12_small_win_g8k` s0 trained 17:17, best validation 3.73 m (epoch 78 /
80); ablation s0 at epoch 67.

### 13.19 Towards a learned model that competes on B3 (19 November): synthetic pilot and hybrid check

Diagnosis given to the user: the localizer is not the gap (given true positions
it equals classical on B3, 2.76, and is 0.5 m behind on B3-env); the learned
sensor estimate is 5-8x less precise than least squares, spread over all
deployments (a precision floor, not mirror flips). Proposed, in order: (1) PFN-style
synthetic pretraining of the geometry stage on unlimited cheap tasks (pure
learning); (2) larger, better-conditioned stage (per-sensor shared network,
canonical frame); (3) training for the regimes where a prior pays (label noise,
20-30 points); (4) learned iterative refinement with range residuals (close in
spirit to the rejected exact solver: user's call). Approved: the pilot for (1)
and a hybrid check, GPU parts after the B1+B2 subset runs.

Pilot (`scratch/context_diag/`): `pilot_geom_pool.py` (positions only of every
TRAINING transit of B3 g8000_t50 and B3-env g16000_t20 = 720 000 geometries, and
90 000 validation transits; `output/eval_paper/context_diag/pilot/geom_pool.npz`,
396 MB); `pilot_tasks.py` (2000 fixed test tasks per set from validation
geometries, first n points, ranges from the slant model with the training-data
noise: peak + N(0, 1.85), first arrival -6.6 + N(0, 3.5), 0.02% outliers;
b3env set: environment from the B2 prior; b3 set: c 1500, dz 49; least squares
`classical_lm.py` = the geo_classical_env calibration); `pilot_geom.py` (tasks
generated on the fly on the GPU, nothing stored; canonical frame from the
calibration points (closed-form principal axis: batched SVD is 10x slower beyond
32 rows); per-sensor transformer over (point, ranges) tokens, attention pooling,
cross-sensor transformer, Gaussian head, auxiliary environment head; 2.04 M;
40k steps x 256 tasks; regimes fresh (about 10^7 draws), fixed 10^6, fixed 10^5).
Least squares on the synthetic test tasks reproduces the real classical numbers:
| Sensor error median / mean / p90 (m) | 20 points | 30 points | 40 points |
|---|---|---|---|
| Synthetic b3env, least squares | 6.30 / 22.9 / 28.5 | 2.67 / 6.19 / 13.2 | 1.72 / 3.27 / 7.78 |
| Synthetic b3 (c 1500, dz 49), least squares | 5.74 / 21.5 / 28.4 | 2.60 / 6.10 / 13.0 | 1.70 / 2.96 / 6.65 |
| Real B3-env, fully classical (geo_classical_env) | 5.17 | 2.27 | 1.43 |
Hybrid check (`hybrid_b3env.py`): our localizers (pe15, 80k and 160k bounds) with
the saved fully classical sensor estimates (`geo_classical_env.py --save`, files
`pilot/b3env_classical_full_n{30,40}.npz`). Queue `queue_pilot_hybrid.sh`
(launched 19:27, waits for the B1+B2 subset runs, then hybrid, then the three
pilot regimes, about 1-1.7 h each).

Hybrid check result (21:22, 8000 transits, 400 B3-env deployments, first n
calibration points of a donor transit; localization MAE in m):
| Localizer | true positions n=30 / 40 | classical sensor estimates n=30 / 40 |
|---|---|---|
| pe15 (trained with position error) | 4.55 / 4.56 | 7.48 / 5.70 |
| bound 80k | 3.51 / 3.44 | 7.24 / 5.00 |
| bound 160k | 3.20 / 3.16 | 7.09 / 4.74 |
| classical (environment fitted) | 2.93 / 2.92 | 6.28 / 4.42 (fully classical) |
Classical sensor estimates: median 2.27 / 1.43 m, p90 10.8 / 6.1 m. Reading:
the hybrid does not beat the fully classical pipeline (4.74 vs 4.42 at n=40);
the learned localizer loses as much from the classical sensor errors as the
classical one (+1.58 vs +1.50 m at n=40, +3.9 vs +3.4 at n=30), so it is not more
robust to them (it never saw that error pattern). pe15 is the worst here.
B3-env 160k bound (positions known, environment from context), evaluation
logs `b3env_bound160_*`: MAE 3.61 / 3.30 / 3.13 / 3.11 at n = 10 / 20 / 40 / 50
(24 000 transits); empty context 7.43, permuted labels 44.4, foreign 47.2.
Classical with true positions, environment fitted: 3.02 / 2.95 / 2.92 at
n = 10 / 20 / 40. So with positions known the learned model is 0.24 m behind at
n=40 (0.5 m at 80k: doubling the steps halved the gap) and 0.6 m behind at n=10.

Pilot regime 1, fresh tasks (done 22:42, 4752 s, about 10^7 task draws; sensor
error in m, median / mean / p90, on the 2000 fixed synthetic test tasks):
| step | b3env n=20 | n=30 | n=40 | b3 n=40 |
|---|---|---|---|---|
| 10k | 25.0 / 86.9 / 260 | 18.9 / 38.6 / 62.8 | 19.6 / 26.4 / 43.3 | 19.4 |
| 20k | 15.4 / 59.8 / 148 | 10.2 / 21.9 / 33.4 | 9.69 / 14.4 / 25.9 | 8.36 |
| 30k | 10.2 / 44.0 / 92.5 | 6.98 / 16.9 / 23.4 | 6.89 / 10.4 / 19.4 | 6.34 |
| 40k | 8.47 / 32.4 / 61.3 | 5.62 / 12.1 / 20.0 | 5.48 / 8.73 / 16.7 | 4.84 |
| least squares | 6.30 / 22.9 / 28.5 | 2.67 / 6.19 / 13.2 | 1.72 / 3.27 / 7.78 | 1.70 |
Still improving at the end (training error falling while the learning rate went
to zero); 3.2x behind least squares at 40 points, 1.3x at 20; does not gain from
30 to 40 points while least squares does (a precision floor again, as in the real
geometry stage, 10.5 m on B3-env).

Decision (user, 19 November, evening): focus on theta 0.1 only from now on (B1
evaluations and comparisons restricted to its theta 0.1 half; no theta-robust
regeneration of B1+B2).

Pilot, all three regimes (done 20 November 00:24; 40k steps x 256 tasks each,
2.04 M model; learned sensor error median on the 2000 fixed test tasks; logs
`scratch/context_diag/pilot_geom_pool{0,1000000,100000}.log`):
| Regime (distinct tasks) | b3env n=20 | n=30 | n=40 | b3 n=40 | mean b3env n=40 |
|---|---|---|---|---|---|
| fresh (about 10^7) | 8.47 | 5.62 | 5.48 | 4.84 | 8.73 |
| fixed 10^6 | 8.62 | 5.86 | 5.80 | 4.95 | 8.94 |
| fixed 10^5 (each task seen about 100 times, noise fixed too) | 8.65 | 5.76 | 5.81 | 4.99 | 9.04 |
| least squares | 6.30 | 2.67 | 1.72 | 1.70 | 3.27 |
Reading: the number of distinct training tasks is NOT the limit (10^5 = 10^6 =
fresh within 0.3 m, no overfitting at 10^5; real B3-env has 16k deployments x
20 transits, in the same regime). All three were still improving when the
learning rate reached zero, and none gains from 30 to 40 points while least
squares goes 2.67 -> 1.72: a precision floor of the single-pass estimator
(about 5 m, 3x least squares at 40 points; 1.4x at 20 points), not a data limit.
The real-data geometry stage (10.5 m on B3-env) is 2x worse than the synthetic
pilot, so part of its gap is training (warm start, mixed objective), the rest is
this floor.

> Superseded 23 November (13.29): the "precision floor" was training length.
> At 160k steps the refined pilot matches least squares on the median at 40
> points and beats it on the mean and p90.

B1+B2 full cell (B12_small_win_g16k s0, 16 000 deployments x 6, 40 epochs x 2000
steps = the same 80k steps as the subset; done 20 November 01:26, logs
`b12_g16k_*`): first 10 points 3.40 m (subset 3.38 / 3.47), random window 3.52,
1 point 5.12, 40 points 3.05, lost 3 / 5 / 7 5.2 / 10.4 / 55, 90% coverage 0.90;
on B2 1.97; on B1 theta 0.1 3.02 (subset 2.94 / 3.05); controls as the subset
(empty 15.5, foreign 188, permuted 14.9, shift 0.185). Validation curves at
matched steps (20k / 40k / 60k / 80k): subset 14.4 / 7.5 / 4.7 / 3.78, full 11.9 /
6.9 / 5.0 / 3.75; training MAE (with augmentation) 7.5 vs 7.6. So doubling the
deployments at a fixed 80k steps changes nothing: at this budget the model is
step-limited, not data-limited (still descending at the end); the lever would
be more steps (B3-env bound: 80k -> 160k gave -0.28 m), not more data.

### 13.20 Training length and the label-noise pilot (20 November)

Learning-rate schedule: the trainer warms up linearly over training.warmup_epochs
and then follows a cosine to exactly zero at the last planned epoch, stepped once
per epoch, no floor (train_np_geometry.py 946-960); the pilot does the same per
step. So every run has its best epoch at or near the end, and a finished run
cannot be extended (a longer run is a new schedule). Share of the final
validation error gained in the last 10% of epochs (all runs since 15 November):
gate-closed ablations 0.5-2% (converged); tone context models (B2, B1+B2, B1)
3-6%; chirp B2 context 2-3%; trained with position error 7.5-8.5%; B3 / B3-env
5-30% (noisy).

> Superseded 21 November (13.28): the last-10% share is not a convergence test
> under a cosine schedule to zero. The same-size gate-closed ablation on chirp
> B2 went from 4.2 m at 80k to 3.13 m at 160k, so ablations must be re-measured
> at the final recipe (open issue 1).

The end-of-schedule drop is largely annealing: B3-env bound 160k at
its halfway point (= the 80k run's steps) was at 7.9 m vs the 80k final 3.50; it
passed it only once its own rate decayed. Direct evidence: B3-env bound 80k ->
160k 3.50 -> 3.17 val, 3.44 -> 3.16 test (-8%). Oddity left unchecked: in
B3E_small_win_r160k the last two epochs got worse at an essentially zero rate
(val 3.17 -> 4.51 -> 4.17, train 6.24 -> 7.16 -> 7.40); best.pt is epoch 22.

Approved and queued 20 November (`scratch/context_diag/queue_ln_tasks.sh` on the
CPU, then `queue_ln_b2long.sh` on the GPU, one job at a time):
- noisy synthetic test sets: `pilot_tasks.py --label-noise 2|5` (new opt-in:
  calibration positions + N(0, sd) per axis saved as P_obs, least squares on
  P_obs; geometries, environments and ranges identical to the noise-free sets,
  checked at the end of the queue), files `pilot/test_tasks_{b3env,b3}_ln{2,5}.npz`;
- label-noise pilot: `pilot_geom.py --pool 0 --label-noise 2|5` (new opt-in: the
  estimator sees noisy positions in training and on the matching noisy test set;
  also `--test-noise`, `--eval-only`), logs `pilot_geom_fresh_ln{2,5}.log`; plus
  the noise-free estimator est_fresh.pt on the noisy sets
  (`pilot_geom_fresh_on_noisy.log`); smoke tests passed (eval-only reproduces 5.48
  / 4.84 m);
- 160k-step test on tone B2: PD_B_lean_win_d192_l6_f2_r160k s0 (2.57 M, window
  training, 80k recipe with training.epochs=400, same 10 warm-up epochs),
  evaluated side by side with the 80k s0 (tags `b2_small_r160k_*`). Decision rule
  proposed: adopt 160k for the final runs (models and ablations alike) if it
  gains >= 0.1 m at 10 points.

Reporting decision (user, 20 November): for B3 and B3-env the main number is at
20 or 30 calibration points, not 40 (40 = 80% of a calibration pass); the curve
over 20 / 30 / 40 / 50 points is the main figure, 40 is kept as a secondary
result. No averaging over context sizes (the 10-point failures, ~190 m for both
methods, would dominate it).

### 13.21 Fallback protocols: same-transit self-calibration and the drift test (queued 20 November)

User decision: the calibration pass (another transit of the deployment) stays the
main protocol; a fallback for when no calibration pass exists is wanted; queue the
same-transit evaluation and the drift test after the 160k B2 test.

New opt-in options (defaults unchanged; checked):
- `eval_calibration.py --score-after-ctx` (metric after_ctx = MAE over the targets
  after the n calibration points; with the existing --self-donor = same-transit
  protocol) and `--ctx-data-dir` (same donor choice, read from another processed
  copy; asserts identical path and layout). Identity check: --ctx-data-dir = the
  dataset itself reproduces 1.98 m exactly; tone B2 2.57 M s0 same-transit n=10:
  after-ctx 2.18 m.
- `classical_drop_b2.py --self-donor --ctx-data-dir`; `geo_classical_env.py
  --self-donor` (localize now returns the per-point errors; report scores the
  points after n; default output identical).
- `extrap_baseline.py`: path extrapolation from the n fixes (hold / constant
  velocity over the last 5 / quadratic), same transits as --self-donor. Tone B2,
  eval seed 0: n=1 hold 235 m; n=10 cv5 141 m; n=30 cv5 67 m.
- generator (`data/random_position_generator.py`): opt-in
  `random_task.environment.drift_c` [m/s] and `drift_h0` [m] (no '+' prefix:
  generate.py merges a dotlist): sound speed and depth shifted by the given sizes
  with a random sign per deployment (balanced, uncorrelated over 4000 seeds),
  source at the surface, receiver height and bottom speed unchanged; drift
  recorded in the manifest. Layouts and paths do not depend on the environment
  (checked identical); the noise realisation is NOT reproducible across runs
  (a regenerated deployment differs as much as two recordings), hence a d0
  control copy (fresh recording, no drift). Chirp B2 settings reconstructed (no
  script on disk): B2's GEN + signal_type=chirp absolute_delay=true
  matched_filter=true B=300 df=0.5 signal_n=2048; reproduction check: 98.5% of
  the peak taps identical, same file size.

Queues: `scratch/context_diag/queue_fallback_cpu.sh` (launched 11:07: same-transit
classical B3-env full / B3 environment known at n 20 30, chirp B2 classical at n 1
10 30, extrapolation baselines; drift copies data/drift/{pathD,pathD_chirp}_{d0,
d3h1,d10h3} = 0, 3 m/s + 1 m, 10 m/s + 3 m, processed with B2's frozen split,
checked, raw deleted; chirp classical under drift n 10 40) and
`queue_fallback_gpu.sh` (launched 11:07, waits for the B2 test: same-transit
models tone B2 / chirp B2 / B1+B2 at n 1 10 30, B3 / B3-env at n 20 30; drift
models C and 2.57 M on tone and chirp B2, original + 3 copies, n 10 40). Logs
`st_*`, `drift_*`.

Label-noise pilot results (20 November 11:34; 40k steps, fresh tasks; sensor error
median / mean / p90 in m on the 2000 fixed synthetic tasks; LS = least squares on
the same noisy positions; "clean-trained" = est_fresh.pt scored on the noisy tasks):
| b3env set | n=20 | n=30 | n=40 |
|---|---|---|---|
| 2 m: trained with 2 m | 10.05 / 41.6 / 85.4 | 6.19 / 14.2 / 21.9 | 5.87 / 8.88 / 17.2 |
| 2 m: clean-trained | 9.74 / 38.0 / 67.2 | 6.31 / 12.9 / 21.4 | 5.98 / 9.25 / 17.5 |
| 2 m: LS | 9.84 / 41.7 / 48.5 | 4.78 / 12.2 / 22.7 | 3.11 / 6.43 / 15.7 |
| 5 m: trained with 5 m | **13.18 / 60.3** / 158.6 | **7.44 / 18.4 / 25.0** | **6.66 / 10.3 / 19.0** |
| 5 m: clean-trained | 14.21 / 59.0 / 107.4 | 8.88 / 19.4 / 29.8 | 7.93 / 12.1 / 21.8 |
| 5 m: LS | 16.90 / 70.8 / 119.1 | 9.69 / 23.8 / 38.6 | 6.95 / 12.9 / 27.3 |
b3 set (B3's environment) at 5 m: trained 11.33 / 6.10 / 5.60 median at n=20/30/40
vs LS 19.81 / 10.41 / 7.13 (p90 144 / 21.0 / 14.9 vs 138 / 38.9 / 29.8); at 2 m:
8.38 / 5.17 / 4.96 vs LS 10.16 / 4.54 / 3.03. Cost of noise training on clean tasks:
5 m-trained 6.19 / 5.89 vs 5.62 / 5.48 (n=30 / 40, b3env).
Reading: at 5 m of GPS noise the learned estimator beats least squares on every
statistic at 30 and 40 points (b3env median -23% / -4%, p90 -35% / -30%; b3 -41% /
-21%), and on median and mean at 20; at 2 m least squares still wins at 30-40 and
they tie at 20. Mechanism: the learned estimator stays near its own ~5.5 m floor
under noise while least squares degrades (1.72 -> 3.11 -> 6.95 at n=40); training
with the noise adds 10-16%. Caveat: this least squares treats the noisy positions
as exact; a fair classical baseline must model the label noise
(errors-in-variables: calibration positions as unknowns with a N(observed, sd^2)
prior), not run yet. Synthetic tasks, calibration stage only (no localizer).

### 13.22 Evaluation hygiene, intervals, and the errors-in-variables baseline (20 November)

User decisions (20 November): (1) the val+test pooling was justified for the AOR
(Applied Ocean Research) paper (§3.3 + App. A: small bias); re-measure it on the
new models per benchmark (split check, queued). (2) Add uncertainty intervals.
(3) The learned models in the label-noise comparisons were never trained with
label noise: label-noise augmentation goes into the FINAL training runs, once
everything else is fixed. (4) Implement the errors-in-variables (EIV) classical
baseline.

Why intervals by deployment bootstrap and not a Friedman test as the main tool:
the Friedman test fits the design (every method scored on the same deployments
and calibration points: deployments = blocks, methods = treatments), but (a) with
800-4000 deployments as blocks it rejects for almost any difference, so its
p-value carries little information, and (b) it is rank-based: with heavy-tailed
errors a method slightly better on most deployments but catastrophically worse on
a few ranks first while having the worse mean (the 20-point label-noise pilot
shows exactly this pattern: lower median, higher p90). Plan: mean over
deployments (the independent unit: each deployment's error averaged over its
transits, eval seeds and training seeds) with a 95% bootstrap interval
(resampling deployments); paired differences between methods with bootstrap
intervals (all methods see the same transits and donors, so pairing is exact);
median and p90 alongside; Wilcoxon signed-rank on paired per-deployment
differences with Holm correction for pairwise claims; Friedman only as an
omnibus test when one table compares several methods; training-seed spread
reported separately (2-3 seeds are too few to resample).

Code (opt-in, defaults unchanged): `eval_calibration.py --save-per-transit`
(per_transit.npz: model, training seed, eval seed, deployment, pool val/test,
theta, trajectory, transit MAE / late40 / after_ctx; load_pool now records the
pool); `scratch/context_diag/split_check.py` (pooled / val-only / test-only means
with deployment-bootstrap 95% intervals and the val - test difference). Test,
tone B2 2.57 M (2 seeds, eval seed 0): pooled 2.04 [1.96, 2.12], val 2.03 [1.92,
2.16], test 2.04 [1.95, 2.16], val - test -0.01 [-0.17, +0.15]. Queue
`queue_split_check.sh` (after queue_fallback_gpu.sh): tone B2, chirp B2, B1+B2, B1
(theta 0.1) at 10 points, B3 / B3-env at 20 and 30; plus the learned B3 / B3-env
models with label noise 2 / 5 m at 20 / 30 points (tags ln_b3*, counterpart of
the EIV runs). Summary in `split_check.log`.

GPS noise realism (approximate figures, not yet checked against sources): our
label noise is the sd PER AXIS; 2 m per axis = 95% horizontal radius ~4.9 m, 5 m
per axis ~12 m. Standard single-frequency GNSS on a surface vessel ~2-5 m (95%),
SBAS ~1-2 m, RTK cm; antenna-to-transducer offset and attitude add tens of cm,
fix-to-ping timing ~1-2.5 m per 0.5 s at 2-5 m/s. So 1-2 m per axis is typical for
a hull or pole-mounted source; 5 m per axis is pessimistic (towed source without
tracking, poor timing).

EIV baseline (`classical_lm.py`: calib_lm_eiv / calibrate_eiv): the n calibration
positions become unknowns with a Gaussian prior around the GPS readings (sd known):
cost = sum Huber(range residual) + 1/2 (1.85 / sd)^2 sum |Q - P_obs|^2 (range-noise
sd 1.85 m), robust LM from the plain least-squares solution, optional fixed
environment; 82 unknowns at 30 points, ~4 s per 200 tasks. First check (200
synthetic b3env tasks, n=30): 5 m: LS median 11.2 -> EIV 6.1 m, calibration
positions 6.0 -> 2.6 m; 2 m: 6.0 -> 3.8. `eiv_pilot.py` (all synthetic tasks,
vs LS and the learned estimators, paired) and `geo_classical_env.py` variants
true_env_eiv / full_eiv (real B3 / B3-env with --label-noise, end to end;
`queue_eiv_real.sh`, logs eiv_b3*_ln{2,5}.log) launched 12:00.

EIV on the synthetic label-noise tasks (`eiv_pilot.log`, 12:10; sensor error
median / mean / p90 in m; learned = trained with that noise; "EIV better" = paired
share of sensors where EIV is closer than the learned estimate):
| | n=20 | n=30 | n=40 |
|---|---|---|---|
| b3env 2 m: LS / EIV / learned | 9.84 / **8.87** / 10.05 (mean 41.7 / 41.8 / 41.6; p90 48 / 50 / 85) | 4.78 / **3.62** / 6.19 (p90 22.7 / 18.3 / 21.9), EIV better 67% | 3.11 / **2.51** / 5.87, 76% |
| b3env 5 m | 16.90 / 13.00 / 13.18 (mean 70.8 / 69.1 / **60.3**; p90 119 / 122 / 159), 50% | 9.69 / **5.66** / 7.44 (mean 23.8 / 19.2 / **18.4**; p90 38.6 / 27.0 / **25.0**), 58% | 6.95 / **3.82** / 6.66, 69% |
| b3 2 m | 10.16 / 8.42 / **8.38**, 51% | 4.54 / **3.55** / 5.17 (p90 25.6 / 19.0 / **17.8**), 61% | 3.03 / **2.42** / 4.96, 72% |
| b3 5 m | 19.81 / 13.47 / **11.33** (mean 77 / 74 / **60**), 44% | 10.41 / **5.52** / 6.10 (mean 22.0 / 16.3 / **14.9**; p90 38.9 / 28.3 / **21.0**), 52% | 7.13 / **3.74** / 5.60, 63% |
Reading: once the classical method models the GPS error, the learned estimator's
5 m advantage over plain LS largely disappears. At 20-30 points and 5 m it is a
tie (EIV better median, learned better mean and p90: fewer catastrophic
calibrations), at 40 points EIV wins clearly; at 2 m EIV wins at 30-40 and they
tie at 20. The learned estimator's precision floor (~5-6 m) is still the limit;
its strength is the tail. Possible combination (not run): EIV started from the
learned estimate (the learned prior avoids bad local minima, EIV supplies the
precision).

### 13.23 The case for the learned models, and the improvement plan (20 November)

User's aim: an honest, strong argument for developing and using the learned
(PFN-family) models, without weakening baselines. Evidence to carry into the
report / paper (user approved these four points; numbers to be refreshed with the
final runs and intervals):
1. Enabling where classical methods barely work (tone signal: no travel times,
   no tractable physics to invert; cheap low-power narrowband pingers): B2 C 1.6 m
   vs MFP 13.5 m; B1+B2 C 2.8 m / 2.57 M 3.4 m vs MFP 17 m (factor 5-8); the
   B1+B2 model generalizes across unseen layouts AND environments and equals the
   B2 specialists on B2 (C 1.68 vs 1.61 / 1.57).
2. Matching a near-optimal, expert-built pipeline where the physics is trivially
   simple (chirp: peak range = s * slant range, two environment numbers): chirp B2
   C 1.19 / 1.27 vs physics classical 1.41 (10-15% better, exact labels); B3 /
   B3-env at 20-30 points with 5 m GPS noise a tie with errors-in-variables least
   squares, with better tails (fewer failed calibrations).
3. One architecture for every signal, versus a classical pipeline engineered per
   signal: the B3 classical baseline needed three versions (30 m -> 21 m -> 3.5 m);
   the learned model needs only a simulator.
4. Calibrated predictive uncertainty out of the box (90% intervals cover 0.90-0.92
   with exact labels; label-noise training should keep it under noisy labels).

> Caveat (24 November review, open issue 7): point 3 no longer holds for B3
> (warm start, synthetic-pretrained estimator, transplant: the learned side
> went through as many versions as the classical one). Point 4 holds in
> distribution only: coverage collapses under tone depth drift (0.15 / 0.01)
> and untrained position error (0.13), and ensembles are over-wide (0.97);
> label-noise training keeps it under GPS noise (chirp 0.94 / 0.87, 13.28).

Improvement plan (user: like 1-3; 4 only as a possible last-minute add-on, never
the main contribution of the paper):
1. Deep ensembles of the trained seeds (evaluation only, ~30 min GPU).
2. Final recipe: label-noise augmentation (decided) and longer training (160k test).
3. Coarse-to-fine second pass against the precision floor (synthetic pilot, ~1 h).
4. (optional, last) learned prior + physics refinement (EIV started from the learned
   estimate) as a combined method.
Strategic experiment proposed: model mismatch, where the classical closed-form
model is wrong (drift running now; sloping seabed = per-sensor water depth,
feasible in the generator, about half a day + data + training; sound-speed
profile needs a ray tracer such as Bellhop). Decision deferred by the user until
all running experiments are in (160k B2, same-transit, drift, EIV real data,
split check).

### 13.24 Results of the 20 November queues (all finished by 14:17)

160k-step test, tone B2, 2.57 M s0 (logs `b2_small_r160k_*`; 80k s0 in brackets):
10 points first 1.48 (1.98), random window 1.51 (2.06), 1 point 2.25 (3.25), 40
points 1.33 (1.73), lost 3 / 5 / 7 2.30 / 4.78 / 38.1 (3.05 / 6.40 / 45.3), 90%
coverage 0.93 (0.92); controls clean (empty 8.15, permuted 13.3, foreign 181,
shift 0.32). Validation curve: ep 200 2.99, ep 300 1.93, ep 400 1.50. -0.50 m
(-25%), four times the seed spread: the 160k rule (>= 0.1 m) is met by far; the
2.57 M at 160k beats C at 80k (1.59) and the PFN (1.78) on tone B2. One seed.

> Caveat: budget confound. C and the PFN were never trained at 160k, so this
> is not a size result (open issue 4).

Same-transit fallback (logs `st_*`; MAE on the points AFTER the n own fixes,
training seeds separated by /):
| | n=1 | n=10 | n=30 |
|---|---|---|---|
| tone B2: C / 2.57 M / ablation | 2.29,2.26 / 3.22,3.54 / 4.7 | 1.81,1.76 / 2.18,2.29 / 5.3 | 2.49,2.41 / 2.76,2.85 / 7.4 |
| chirp B2: C / 2.57 M / ablation / classical (layout given) | 1.45,1.59 / 1.76,1.71 / 4.2 / 1.72 | 1.28,1.35 / 1.42,1.39 / 4.6 / 1.52 | 1.48,1.54 / 1.61,1.54 / 5.5 / 1.73 |
| B1+B2: 2.57 M / C / ablation | 5.20,5.24 / 4.09 / 6.9 | 3.68,3.79 / 3.05 / 7.4 | 4.58,4.67 / 3.80 / 9.6 |
| path extrapolation (best of hold / constant velocity / quadratic) | 235 | 141 | 67 |
B3 (n=20 / 30): learned warm 17.1,9.7 / 7.1,5.5 vs classical (environment known)
8.71 / 4.15; B3-env: 14.6,18.0 / 7.3,8.6 vs fully classical 10.3 / 4.5;
extrapolation 117 / 82. Reading: the fallback works wherever positions are known
(context still halves the error vs the ablation on the same later points; chirp
B2 learned beats the classical fit at every n); on B3-type tasks classical stays
ahead, as with the calibration pass.

Drift test (logs `drift_*`; calibration pass recorded under a drifted environment,
targets in the original one; d0 = fresh recording without drift, a control: 1.5897
vs 1.5913 original, features differ by 43%, so re-recording changes nothing):
| | original | d3h1 (+-3 m/s, +-1 m) | d10h3 (+-10 m/s, +-3 m) |
|---|---|---|---|
| tone B2 n=10: C / 2.57 M (C 90% cov) | 1.59 / 2.04 (0.92) | 4.08 / 4.27 (0.15) | 11.0 / 11.3 (0.01) |
| tone B2 n=40: C / 2.57 M | 1.50 / 1.78 | 4.15 / 4.42 | 11.3 / 12.0 |
| chirp B2 n=10: C / 2.57 M / classical (C cov) | 1.24 / 1.33 / 1.42 (0.93) | 1.42 / 1.49 / 1.63 (0.86) | 2.54 / 2.50 / 2.90 (0.41) |
| chirp B2 n=40: C / 2.57 M / classical | 1.20 / 1.26 / 1.39 | 1.41 / 1.45 / 1.61 | 2.59 / 2.59 / 2.89 |
Ablations read no context: unaffected (tone 4.1-4.7, chirp 4.2). Reading: on
chirp the learned models degrade gracefully and stay ~13% ahead of classical at
every drift; on TONE a stale calibration is harmful: +-1 m of tide / 3 m/s erases
the context's benefit (C = ablation) and +-3 m / 10 m/s makes C 2.7x worse than
no context, with collapsed coverage (the tone features encode multipath delays,
which depend sharply on depth). Remedies: drift augmentation in training (context
environment = target environment + small random drift), recalibration or the
same-transit fallback; c vs depth not yet separated (two more tone copies).

Errors-in-variables on real data, end to end (logs `eiv_b3*`, learned `ln_*`,
`split_b3*`; mean MAE, transit median in brackets; learned NEVER trained with
label noise; learned and classical on different transit samples):
| | 0 m | 2 m | 5 m |
|---|---|---|---|
| B3 n=20: LS / EIV | 19.9 | 42.0 (5.39) / 41.0 (4.96) | 80.0 (10.7) / 75.7 (7.90) |
| B3 n=20: learned s0, s1 | 44.0 (5.67), 20.4 (4.42) | 51.3 (7.05), **32.0** (5.61) | 83.4 (12.7), **68.6** (10.8) |
| B3 n=30: LS / EIV | 4.77 | 9.40 (3.94) / 8.77 (3.62) | 20.6 (6.16) / 17.3 (4.75) |
| B3 n=30: learned | 12.4 (3.98), 6.8 (3.57) | 14.4 (4.71), 8.9 (4.19) | 25.8 (7.59), 19.1 (6.98) |
| B3-env n=20: LS / EIV | 25.6 | 47.5 (10.9) / 45.9 (8.84) | 91.1 (21.4) / 86.0 (14.4) |
| B3-env n=20: learned | 34.1 (8.80), 43.8 (10.0) | **43.5** (10.0), 53.6 (11.1) | **79.2** (16.2), 85.8 (17.0) |
| B3-env n=30: LS / EIV | 6.28 | 12.4 (6.23) / 10.3 (5.14) | 25.6 (11.7) / 19.8 (7.24) |
| B3-env n=30: learned | 13.0 (6.43), 16.0 (7.16) | 14.7 (7.15), 19.3 (7.80) | 26.4 (10.7), 31.8 (11.0) |
Reading: EIV leads on the median everywhere; at 20 points with GPS noise the best
learned seed has a lower mean than EIV (fewer catastrophic transits), at 30 points
EIV leads. Learned models untrained for noise: final runs with label-noise
augmentation (decided) are the fair comparison; redo on identical transits.

Split check (`split_check.log`, deployment-bootstrap 95% intervals): tone B2 and
chirp B2 val = test for every model (differences -0.04..+0.02, intervals contain
0). On the random-layout benchmarks val is HARDER than test for every model,
ablations included: B1+B2 +0.62..+1.12 m, B1 (theta 0.1) +0.40, B3 n=20 +5.7, n=30
+1.8, B3-env +0.6..+0.7 (intervals contain 0). Cause: assign_geometry_split
(process_data.py) gives val the most central half of the interp deployments and
the most PERIPHERAL half of the extrap ones (farthest first), test the rest: val
holds the most extreme extrapolation. So selection on val cannot be optimistic
(it is the harder half), model rankings and gaps are the same in both halves
(B1 attention - ablation +0.05 in both), and the pooled number is the
conservative, representative one: keep pooling, and say in the paper that val
holds the outermost extrapolation.

### 13.25 Seed ensembles and the tone drift split (queued 20 November 15:30)

User approved both. Code: `eval_calibration.py --ensemble` (opt-in): for every
label given with several checkpoints, `<label>_ens` = deep ensemble, Gaussian
mixture of the seeds (mean of means; variance = mean of var + mean^2 minus mean^2,
adds the between-seed spread) and `<label>_ensm` = same mean, the seeds'
variances averaged (errors identical, intervals differ); members must share the
target normalisation (asserted). Test (tone B2, eval seed 0): C 1.61 / 1.56 ->
ensemble 1.45; 2.57 M 1.98 / 2.10 -> 1.81; mixture intervals over-wide (90%
covers 0.97-0.97, single seeds 0.92), hence the _ensm variant.
Queues: `queue_drift_split_cpu.sh` (CPU, 15:30: tone B2 copies with only the
sound speed drifted, c3 / c10 = +-3 / +-10 m/s, or only the depth, h1 / h3 =
+-1 / +-3 m; copy() of queue_fallback_cpu.sh, two lanes) and
`queue_ens_driftsplit.sh` (GPU, 15:32: ensembles at the headline settings of tone
B2 (also 1 point, 5 lost), chirp B2 (same), B1+B2, B1, B3 and B3-env at 20 / 30
points, with per-transit output; then C and 2.57 M on tone B2 with the c-only and
depth-only calibration passes, n 10 / 40; tags ens_*, drift_b2_{c3,c10,h1,h3}_*).

### 13.26 Disk cleanup: development-set raw arrays deleted (20 November)

Free space was 319 GB (91%). User decisions: B3 / B3-env raw kept for later (may
enrich the learned models' inputs); B2 tone, B1+B2 and every other dataset kept;
development-set raw deleted as long as every AOR (Applied Ocean Research) result
stays reproducible from the processed data.
Checks before deleting: the AOR paper uses the development set only through
processed data and saved results (front-end ablation, shared/distinct pair); both
processed variants are complete (hermite_shared/processed and
hermite_distinct/processed_common: 160 / 20 / 20 deployments = splits/dev.json,
train 51.5 GB, val / test 6.4 GB each); only old scratch diagnostics read raw
files, all from position_set_00.
Deleted (data/random_task/hermite_{shared,distinct}): filtered_data.npy and
channel_h_*.npy of position sets 03-199, both thetas: 2 x 788 files, 507 GB
(lists in scratch/data_cleanup/2026-11-20_devset_raw_deleted_*.txt). Kept: the
processed data, position sets 00-02 complete, trajectories / sensor positions /
trajs of every deployment, manifests, separability_report. Each variant is now
64 GB. After the cleanup: 803 GB free (77%).
Reproducibility check after deleting: eval_suite.py tier 1 on the AOR S-RecCNP
trained on the distinct variant (AB_dist_spatial_rcnp, 3 seeds) gives 14.02 +-
1.61 m, interp 12.87, extrap 15.18 = paper_elsevier/tables/tab_ab.tex exactly.
Drift copies' training-split pickles deleted too (user approved, 16:10): 10 files
(tone 7.7 GB each, chirp 0.2 GB), all ten copies checked OK first; only val / test
are ever evaluated (eval_calibration load_pool reads val + test); list in
scratch/data_cleanup/2026-11-20_drift_train_deleted.txt. data/drift is now 13 GB;
854 GB free (76%).

Results 13.25 (20 November, 16:23).
Seed ensembles (`ens_*`, MAE all 50 points; single seeds averaged -> ensemble;
90% coverage single / mixture / mean-variance):
| | C | 2.57 M | PFN | ablation |
|---|---|---|---|---|
| tone B2, 10 pts | 1.59 -> **1.45** (0.92 / 0.97 / 0.96) | 2.04 -> 1.81 | 1.78 -> 1.65 | 4.66 -> 4.39 |
| tone B2, 1 pt | 2.28 -> 2.02 (0.84 / 0.94 / 0.91) | 3.40 -> 2.94 (0.85 / 0.96 / 0.92) | 1.91 -> 1.76 | |
| tone B2, 5 lost | 5.01 -> 4.67 | 6.62 -> 6.08 | 7.88 -> 7.49 | 15.9 -> 15.2 |
| chirp B2, 10 / 1 pts / 5 lost | 1.24 -> 1.21 / 1.51 -> 1.47 / 2.19 -> 2.10 | 1.33 -> 1.30 / 1.73 -> 1.69 / 2.34 -> 2.25 | | 4.21 -> 4.18 |
| B1+B2, 10 pts | (one seed) | 3.42 -> 3.10 (0.90 / 0.96 / 0.95) | | 6.84 -> 6.48 |
| B1, 10 pts (both thetas) | attention 3.13 -> 3.02 | | | 3.10 -> 2.99 |
| B3 20 / 30 pts | warm 32.2 -> 30.8 / 9.57 -> 8.86 | | | |
| B3-env 20 / 30 pts | warm 39.0 -> 37.6 / 14.5 -> 13.5 | | | |
Ensembles gain 7-11% on tone (B2, B1+B2) and B3-type, 2-4% on chirp B2 and B1
(models near their floor); the ablations gain too (5-6%), so the context gap
stays. Intervals: both ensemble variants are over-wide on tone (0.96-0.97 at
10 points) because the mean improves while the variances do not shrink; they
fix the under-coverage with 1 point (0.84 -> 0.91-0.94); chirp 0.94. A
recalibration of the variance scale on validation would be the fix if needed.

Tone drift split (`drift_b2_{c3,c10,h1,h3}_*`; C / 2.57 M, C coverage):
| n=10 | original | c +-3 | depth +-1 | both (d3h1) | c +-10 | depth +-3 | both (d10h3) |
|---|---|---|---|---|---|---|---|
| C | 1.59 (0.92) | 1.69 (0.88) | 4.11 (0.15) | 4.08 | 2.41 (0.60) | 11.1 (0.01) | 11.0 |
| 2.57 M | 2.04 | 2.13 | 4.29 | 4.27 | 2.85 | 11.3 | 11.3 |
(n=40 the same pattern: 1.50 / 1.63 / 4.18 / 4.15 / 2.47 / 11.4 / 11.3.) The
tone failure under drift is entirely the DEPTH (tide): +-1 m alone = the combined
drift; sound speed is tolerated (+-3 m/s +6%, +-10 m/s 2.41 m, still far better
than the ablation 4.1-4.7). Physical reason: the tone record is the multipath
interference pattern at 10-20 kHz (wavelengths 7.5-15 cm), set by the reflected
paths' delays, which move with the depth; the context pins the depth very
precisely (hence 1.6 m), so a stale depth scrambles the decoding. Practical
remedies: (a) train with depth drift between calibration and target (the
target's own acoustics carry depth information: the ablation uses it); (b) feed
a measured depth change (pressure sensor / tide table) to the model; (c)
recalibrate or use the same-transit fallback. (a) needs training data with
drifted calibration passes (drifted copies of the TRAINING split, and a trainer
option to draw the context from a copy).

### 13.27 Coarse-to-fine synthetic pilot (launched 20 November 16:40)

User approved, as the only purely learned lever on the ~5 m precision floor of the
learned sensor estimate (the root of the B3 / B3-env gap). `pilot_geom.py --refine
K` (opt-in; default unchanged): after the first estimate G1, a second network of
the same architecture (2.04 M, shared over the K passes, input 6 features per
(calibration point, sensor): offset from the current sensor estimate in the
canonical frame [km], horizontal distance [km], peak and first-arrival ranges
[km], range minus distance [10 m]) predicts a correction [10 m] and a log-sd; the
input estimate is detached; every pass is supervised (sum of Gaussian NLLs). No
range formula anywhere in the model. Smoke test 200 steps fine, 0.16 s per step.
Queue `queue_pilot_refine.sh`: --refine 1 then --refine 2, fresh tasks, 40k x 256
(same as est_fresh: single pass 8.47 / 5.62 / 5.48 m at n = 20 / 30 / 40 on b3env,
LS 6.30 / 2.67 / 1.72); logs `pilot_geom_fresh_ref{1,2}.log` (first-pass and
final errors printed every 10k steps).

**One pass, result (20 November 18:13, 5957 s).** Sensor-position error at 40k
steps, median / mean / p90 [m]:

| set | n | first pass | after refinement | least squares |
|---|---|---|---|---|
| b3env | 20 | 8.47 / 32.4 / 61.3 | 7.76 / 31.7 / 60.4 | 6.30 / 22.9 / 28.5 |
| b3env | 30 | 5.62 / 12.1 / 20.0 | 4.75 / 11.0 / 17.5 | 2.67 / 6.19 / 13.2 |
| b3env | 40 | 5.48 / 8.73 / 16.7 | 4.39 / 7.27 / 13.6 | 1.72 / 3.27 / 7.78 |
| b3 | 20 | 6.97 / 29.2 / 64.0 | 6.73 / 28.8 / 62.9 | 5.74 / 21.5 / 28.4 |
| b3 | 30 | 4.65 / 10.6 / 17.6 | 4.12 / 9.94 / 15.9 | 2.60 / 6.10 / 13.0 |
| b3 | 40 | 4.84 / 7.46 / 13.7 | 3.88 / 6.37 / 11.5 | 1.70 / 2.96 / 6.65 |

- The first pass reproduces est_fresh to two decimals (its input to the refinement
  is detached and only its own gradients are clipped), so the comparison is clean:
  the whole difference is the refinement.
- Gain: median -15 to -20% at 30-40 points, -3 to -8% at 20 points; the tail at
  20 points (mean, p90) is untouched (large first-pass errors are not corrected).
- The floor drops by about 1 m but is not broken: least squares stays 1.8x better
  at 30 points and 2.6x at 40 (was 2.1x and 3.2x). [Superseded 23 November: at
  160k steps the floor is gone, 13.29.]
- Both passes were still improving at the end (30k -> 40k: 5.64 -> 4.75 m at
  b3env n = 30), so longer training would help both.
- Minor: the refinement network's gradients are not clipped (only the first
  network's); kept as is for --refine 2 so the two runs differ only in K.

**Two passes.** The first attempt ran out of GPU memory at start-up (15.2 GB). The
training step now backpropagates each pass separately (each pass's input is
detached and R, o, the target carry no gradient, so the gradients are identical);
peak 12.9 GB, 0.24 s per step. Relaunched alone 20 November 18:16
(`queue_pilot_refine2.sh`, log `pilot_geom_fresh_ref2.log`, first OOM log kept as
`pilot_geom_fresh_ref2_oom.log`); expected end about 21:00.

**Two passes, result (20 November 20:45, 8924 s = 1.5x the one-pass run).** Median
sensor-position error [m] at 40k steps (mean / p90 in the log, same pattern):

| set | n | single pass | 1 refinement | 2 refinements | least squares |
|---|---|---|---|---|---|
| b3env | 20 | 8.47 | 7.76 | 7.56 | 6.30 |
| b3env | 30 | 5.62 | 4.75 | 4.64 | 2.67 |
| b3env | 40 | 5.48 | 4.39 | 4.15 | 1.72 |
| b3 | 20 | 6.97 | 6.73 | 6.92 | 5.74 |
| b3 | 30 | 4.65 | 4.12 | 4.05 | 2.60 |
| b3 | 40 | 4.84 | 3.88 | 3.71 | 1.70 |

- The second pass adds 2-5% (b3 n = 20 slightly worse); diminishing returns, the
  iteration settles near 4 m. Total gain over the single pass -13 to -24% at
  30-40 points, small at 20; tails (mean, p90 at 20 points) unchanged.
- Least squares stays 1.7x better at 30 points and 2.4x at 40 on clean labels:
  the learned floor is lowered, not broken.
- Where it could matter: with 5 m GPS label noise the learned estimate tied
  errors-in-variables at 20-30 points (13.22); a 13-17% gain there could put it
  ahead. Untested (would need --refine 1 together with --label-noise 5).

**Label-noise refinement pilot (approved 20 November, launched 20:58).** The open
question from the two-pass result: does one refinement pass tip the 5 m GPS-noise
tie with errors-in-variables at 20-30 points? `queue_pilot_ln5_ref1.sh`:
`pilot_geom.py --refine 1 --label-noise 5` (= est_fresh_ln5 plus one pass),
log `pilot_geom_fresh_ln5_ref1.log`, about 1.7 h; then `ref_vs_eiv.py` (same
synthetic tasks: LS, EIV from eiv_pilot.npz, learned single pass, learned +
refinement, paired share of sensors where EIV is closer; log `ref_vs_eiv.log`).
Bar to beat at 5 m (median / mean / p90): b3env n=30 EIV 5.66 / 19.2 / 27.0 vs
single pass 7.44 / 18.4 / 25.0; b3 n=30 EIV 5.52 / 16.3 / 28.3 vs 6.10 / 14.9 /
21.0; at 20 points the medians tie (b3env 13.0 vs 13.2, b3 13.5 vs 11.3).

**Label-noise refinement pilot, result (20 November 22:37, `ref_vs_eiv.log`).**
Sensor error on the 5 m GPS-noise synthetic tasks, median / mean / p90 [m]:

| set | n | EIV | learned, single pass | learned + refinement | EIV closer (paired) |
|---|---|---|---|---|---|
| b3env | 20 | 13.00 / 69.1 / 122 | 13.18 / 60.3 / 159 | 12.85 / 60.1 / 159 | 49% |
| b3env | 30 | **5.66** / 19.2 / 27.0 | 7.44 / 18.4 / 25.0 | 7.01 / **18.1** / **24.2** | 56% |
| b3env | 40 | **3.82** / **8.22** / **16.3** | 6.66 / 10.3 / 19.0 | 6.10 / 9.67 / 17.8 | 66% |
| b3 | 20 | 13.47 / 74.4 / 141 | 11.33 / 59.6 / 144 | **11.05** / **59.4** / 144 | 43% |
| b3 | 30 | **5.52** / 16.3 / 28.3 | 6.10 / 14.9 / 21.0 | 5.89 / **14.6** / **20.5** | 51% |
| b3 | 40 | **3.74** / **7.71** / 16.5 | 5.60 / 8.42 / 14.9 | 5.16 / 8.04 / **14.2** | 61% |

- Under 5 m label noise the refinement gains only 2-8% (clean labels: 13-24%):
  the GPS noise, not the estimator's precision, is now the limit.
- It does not tip the tie. 20 points: learned ahead or level (b3 median 11.1 vs
  13.5, mean 59 vs 74; EIV closer on 43-49% of sensors). 30 points: still a tie
  (EIV median, learned mean and p90; EIV closer on 51-56%). 40 points: EIV wins.
- Clean labels in the same run (b3env 5.68 / 5.09 at 30 / 40 vs 4.75 / 4.39 for
  the clean-trained refinement): training with noise costs ~1 m on exact labels.
- Recommendation: do not port the refinement to the real model for the B3 /
  B3-env finals (2-3 h of code, 1.5x training time, 2 M parameters for 2-8%).

### 13.28 Final runs: chirp B2 first (approved 20 November 21:30)

User decisions (20 November): (1) calibration-label noise in the real trainer,
sd drawn per deployment from U(0, 5) m; (2) chirp B2 final runs queued right after
the label-noise refinement pilot; (3) the 2.57 M model (d192 l6 f2) for every final
run; (4) depth-drift augmentation for the tone finals decided after the pilot.

Trainer option (opt-in, default 0 = unchanged): `data.calib_label_noise_m`
(`config/data/_base.yaml`; `perturb_context_labels` in
`scripts/train/train_np_geometry.py`, applied in the training collate only, after
the translation / rotation augmentation): N(0, sd^2) per axis on the horizontal
context positions, padding untouched, targets exact, validation unchanged (so
best.pt is still chosen on exact labels). CPU unit test on fake batches: context
x, mask and targets bit-identical to the noise-free collate, z untouched, mean
per-sample noise variance 8.23 m^2 (expected 25/3 = 8.33).

Queue `queue_final_chirp_b2.sh` (launched 21:36, waits for the pilot): 2-epoch
smoke test of the option, then `PD_B_lean_win_d192_l6_f2_chirp_r160k_ln5` (2.57 M)
and `PD_B_nogate_win_d192_l6_f2_chirp_r160k_ln5` (same-size gate-closed
ablation), 3 seeds each, training.epochs=400 (160k steps) + calib_label_noise_m=5,
two lanes; then evaluation tags `fin_b2c_*` against the 80k references (2.57 M
without noise 1.34 / 1.31, C 1.19 / 1.27; physics classical 1.41; classical with
GPS noise 2 / 5 m 1.63 / 2.40): n = 10 (ensembles, per-transit intervals in
`fin_b2c_intervals.log`), n = 1 / 40, label noise 2 / 5 m, random-start window,
sensors lost 3/5/7, drift copies d0 / d3h1 / d10h3, context controls. Expected
end of training about 07:15 on 21 November, evaluation about 45 min.

**Chirp B2 final runs, results (21 November 06:10; logs `fin_b2c_*.log`).** MAE [m]
over the 800 held-out deployments (val + test), mean of the training seeds (sd),
eval seeds 0-2; "new" = 2.57 M (2.49 M with chirp features), 160k steps, label
noise U(0, 5) m, 3 seeds; references 80k without noise: small80 (same size, 2
seeds), C80 (6.1 M, 2 seeds); classical = physics LM with the pinned layout
(13.16 / 13.18 / 13.24, same protocol).

| setting | new | new, 3-seed ensemble | small80 | C80 | gate closed (new recipe) | classical |
|---|---|---|---|---|---|---|
| 10 points (headline) | 1.19 (0.12) | **1.11** | 1.33 | 1.24 | 3.13 (0.49) | 1.41 |
| 1 point | 1.66 | 1.56 | 1.73 | **1.51** | - | - |
| 40 points | 1.13 | **1.05** | 1.26 | 1.20 | - | - |
| GPS noise 2 m, 10 pts | 1.31 | **1.23** | 1.53 | 1.71 | - | 1.63 |
| GPS noise 5 m, 10 pts | 1.67 | **1.61** | 2.64 | 3.54 | - | 2.40 |
| random-start window | **1.18** | - | 1.32 | 2.38 | - | - |
| 3 / 5 / 7 sensors lost | **1.56 / 2.16** / 11.3 | - | 1.71 / 2.34 / 14.4 | 1.60 / 2.19 / 12.3 | 3.74 / 4.54 / 13.9 | 1.77 / 2.32 / **5.56** |
| drift d0 / d3h1 / d10h3 | **1.19 / 1.36 / 2.35** | - | 1.33 / 1.49 / 2.50 | 1.24 / 1.42 / 2.54 | - | 1.42 / 1.63 / 2.90 |

- Intervals (`fin_b2c_intervals.log`, deployment bootstrap 95%): new 1.19
  [1.18, 1.20], ensemble 1.11 [1.10, 1.12], C80 1.24 [1.23, 1.25], small80 1.33
  [1.32, 1.34], gate closed 3.14 [3.04, 3.23]; val = test for every model.
- Seeds: 1.33 / 1.10 / 1.15 (s0 is the weak one); gate closed 2.82 / 3.70 / 2.88
  (still seed-unstable; 80k: 4.17-4.23).
- Label-noise training costs nothing on exact labels (1.19 vs 1.33 for the 80k
  model; 160k + noise is -11%) and turns the GPS-noise result around: at 5 m,
  1.67 m vs classical 2.40 (old C 3.54, worse than classical). Caveat: the
  classical numbers under GPS noise are plain least squares, not EIV.
  [Caveat 24 November: "costs nothing" is confounded with 160k; no chirp 160k
  run without noise exists (open issue 4). The EIV comparison is below.]
- 90% coverage: 0.95 exact labels (ensemble 0.975, over-wide), 0.97 at 1 point,
  0.94 / 0.87 with 2 / 5 m GPS noise (C80 0.72 / 0.31), 0.52 under d10h3 drift.
- Controls (`fin_b2c_controls.log`): empty context 4.3-5.0, other deployment
  8.5-8.9, permuted labels 5.5-6.3 (small80 9.9-10.6), 10 m label shift moves
  the prediction by 0.28 of the shift (small80 0.36-0.39): noise training made
  the model less credulous of bad calibration labels while it still uses them.

**Chirp B2 against errors-in-variables (21 November, user-approved).**
`classical_lm.calib_lm_eiv` got opt-in `fix_G` (sensor positions known: only s, dz
and the calibration positions Q are fitted) and `W` (sensor weights);
`classical_drop_b2.py --eiv --save-per-transit` (same transits, donors and noise
draws as eval_calibration.py, verified: the 14 400 transits match exactly);
`paired_cmp.py` (per-deployment differences, bootstrap 95% interval, Wilcoxon
over deployments, Holm). Log `paired_b2c_eiv.log`. MAE [m], 10 points:

| GPS noise | LS | EIV | new | new ensemble | C80 |
|---|---|---|---|---|---|
| 0 | 1.42 | (= LS) | 1.19 (-0.23 [-0.25, -0.22], closer on 95%) | 1.11 (-0.31, 98%) | 1.24 (-0.19, 92%) |
| 2 m | 1.63 | 1.55 | 1.31 (-0.24 [-0.26, -0.23] vs EIV, 89%) | 1.23 (-0.32, 93%) | 1.71 (+0.16) |
| 5 m | 2.40 | 1.72 | 1.67 (-0.05 [-0.07, -0.03], 61%) | 1.61 (-0.12 [-0.14, -0.10], 66%) | 3.54 (+1.81) |

All Holm-adjusted p < 1e-7. EIV removes most of the 5 m advantage the learned
model had over plain LS (2.40 -> 1.72); the label-noise-trained model still wins
by 3% (single seeds) / 7% (ensemble), and by 15-21% at 2 m and 16-22% with exact
labels. The 80k models without noise training lose to both classical variants
under GPS noise.

### 13.29 B3 / B3-env final runs (approved 21 November, launched 10:23)

User: final recipe without the refinement pass. `queue_final_b3.sh`, two lanes:
- B3-env: `B3E_small_win_geo_warm_r160k_ln5` s0-4 (2.57 M + geometry stage =
  3.12 M, warm from B3E_small_win_pe15_r80k s0, g16000_t20, 24 x 6667 = 160k
  steps, label noise U(0, 5) m); ~3.6 h each, lane ends ~04:30 on 22 November.
- B3: the missing 2.57 M warm-start source `B3_small_win_pe15_r80k` s0 (window,
  48 x 1667 = 80k, pos error 15 m, ~1.6 h), then `B3_small_win_geo_warm_r160k_ln5`
  s0-4 (96 x 1667 = 160k, label noise); lane ends ~06:40 on 22 November.
- Evaluation (eval seed 0) `fin_b3e_*`, `fin_b3_*`: 20 / 30 points (ensembles,
  per-transit), GPS noise 2 / 5 m at 20 / 30, 40 / 50 points, sensors lost 3 / 5
  at 30, geometry-stage sensor error (geo_eval), controls, intervals; references
  the earlier warm models (B3: C 80k s0-1, B3-env: 2.57 M 160k s0-1). End ~08:00.
- Still to do for B3: classical / EIV per-transit on the SAME transits (the
  geo_classical_env.py runs used their own deployment subset and noise draws).

**B3 / B3-env classical and EIV on the same transits (approved 21 November,
launched 10:40).** `geo_classical_env.py --eval-protocol --save-per-transit`
(opt-in; default unchanged): the transits, donors and GPS-noise draws of
eval_calibration.py (load_pool + pairs, eval seed 0, cap_traj 6, chunks of 64,
noise rng [es, 7777, k]); B3-env 24 000 transits / 4000 deployments, B3 12 000 /
2000, the same counts as the learned evaluation. Ranging floor (true positions and
environment) 2.86 m B3-env, 2.82 m B3. Variants: B3 positions fitted with the
known fixed environment (true_env) + EIV; B3-env fully classical (full) + EIV; n
20 / 30; exact labels and 2 / 5 m. Queue `queue_b3_classical_eiv.sh`, logs
`eivp_*.log`, files `output/eval_paper/context_diag/classical_b3_eiv/`.
`paired_cmp.py` got `--n` (selects the calibration size in the classical file).
Pairing first against the earlier warm models (`split_b3*_n*` and `ln_b3*_n*_ln*`
per-transit files of 20 November), then against the final runs.

Results (done 13:09; matched-transit classical agrees with the earlier unmatched
runs: B3 n=30 LS 4.67 vs 4.77, B3-env 6.56 vs 6.28). Mean MAE [m], transit
median / p90 in brackets; learned = earlier warm models (B3: C 80k s0-1; B3-env:
2.57 M 160k s0-1), NOT trained with label noise, MAE averaged over the 2 seeds per
transit (no ensemble):
| | exact labels | GPS 2 m | GPS 5 m |
|---|---|---|---|
| B3 n=20 learned | 32.2 (5.31 / 81.9) | 41.6 (6.65 / 100) | 76.0 (12.7 / 230) |
| B3 n=20 LS / EIV | 18.2 (3.75 / 12.1) | 40.7 (5.36) / 39.8 (4.90) | 78.6 (10.7) / 74.3 (7.92) |
| B3 n=30 learned | 9.57 (3.91 / 11.1) | 11.6 (4.57 / 13.6) | 22.4 (7.50 / 25.4) |
| B3 n=30 LS / EIV | 4.67 (3.10 / 6.19) | 9.23 (3.92) / 8.58 (3.62 / 7.63) | 22.2 (6.20) / 18.8 (4.74 / 12.4) |
| B3-env n=20 learned | 39.0 (9.78 / 99.2) | 48.5 (11.1 / 126) | 82.5 (18.1 / 268) |
| B3-env n=20 LS / EIV | 25.4 (6.05 / 29.8) | 49.2 (10.9) / 48.0 (8.85) | 90.9 (20.8) / 86.1 (14.0) |
| B3-env n=30 learned | 14.5 (7.03 / 19.4) | 17.0 (7.75 / 21.7) | 29.1 (11.3 / 36.2) |
| B3-env n=30 LS / EIV | 6.56 (3.98 / 9.83) | 13.2 (6.13) / 11.2 (5.00 / 15.1) | 27.4 (11.6) / 21.3 (7.04 / 23.0) |
Paired (deployment bootstrap, Wilcoxon, Holm), learned - classical:
- exact labels: classical better everywhere (+4.9 / +14.0 m B3 n30 / n20, +7.9 /
  +13.5 B3-env; learned closer on 15-25% of transits).
- vs EIV: EIV better or level everywhere; at n=30 EIV +3.0..+7.8 m, learned closer
  on 19-27%; at n=20 the means tie (B3 +1.8 [+0.1, +3.6] / +1.7 [-0.9, +4.2];
  B3-env +0.6 [-0.8, +1.9] / -3.6 [-5.5, -1.8], p 0.22) but EIV closer on 59-70%.
- vs LS under noise: level or learned ahead only at n=20 (B3-env 5 m -8.5
  [-10.3, -6.6], learned closer on 55%); at n=30 LS ahead or level.
Reading: B3 / B3-env are a classical win against these models: the gap at exact
labels is large, the learned tails at n=20 are much heavier (p90 82-99 m vs
12-30), and EIV's median lead is large under noise. The finals (160k + label
noise, 5 seeds + ensemble) are the deciding comparison (Sunday); a reversal at
exact labels is not expected. The 20-point setting is tail-dominated for every
method (GPS 5 m p90 > 230 m): the sensors are poorly identified from 20 points
in many deployments.

**B3 / B3-env finals: results (queue done 22 November 06:20; paired comparisons
`post_final_b3.sh` -> `post_final_b3.log`).** new = 5 seeds averaged per transit,
new_ens = their mixture; old = the earlier warm models; classical = matched
transits above. Mean MAE (transit median / p90):
| | exact labels | GPS 2 m | GPS 5 m |
|---|---|---|---|
| B3 n=30 new_ens | 8.58 (3.32 / 8.20) | 9.69 (3.83 / 9.74) | 14.7 (5.36 / 15.8) |
| B3 n=30 LS / EIV | 4.67 (3.10 / 6.19) | 9.23 / 8.58 (3.62 / 7.63) | 22.2 / 18.8 (4.74 / 12.4) |
| B3 n=20 new_ens | 34.5 (4.58 / 95.4) | 38.1 (5.59 / 105) | 54.6 (9.30 / 157) |
| B3 n=20 LS / EIV | 18.2 (3.75 / 12.1) | 40.7 / 39.8 (4.90 / 39.6) | 78.6 / 74.3 (7.92 / 238) |
| B3-env n=30 new_ens | 14.4 (6.41 / 18.8) | 15.2 (6.82 / 19.7) | 19.9 (8.62 / 25.3) |
| B3-env n=30 LS / EIV | 6.56 (3.98 / 9.83) | 13.2 / 11.2 (5.00 / 15.1) | 27.4 / 21.3 (7.04 / 23.0) |
| B3-env n=20 new_ens | 47.2 (9.77 / 152) | 50.1 (10.6 / 159) | 65.1 (14.2 / 201) |
| B3-env n=20 LS / EIV | 25.4 (6.05 / 29.8) | 49.2 / 48.0 (8.85 / 80.2) | 90.9 / 86.1 (14.0 / 284) |
Paired, new_ens - EIV: 5 m n=30 B3 -4.08 [-5.30, -2.95], B3-env -1.39 [-2.12,
-0.69] (learned closer on 41 / 39% of transits); 5 m n=20 B3 -19.7, B3-env -21.0
(closer on 48 / 52%); 2 m n=30 +1.11 / +3.99; 2 m n=20 B3 -1.72 [-3.47, -0.08],
B3-env +2.11. vs LS at 5 m: -7.5 m both at n=30 (closer on 64-65%). Exact labels:
classical ahead everywhere (+3.9 / +7.9 m at n=30, +16 / +22 at n=20).
Reading: under 5 m GPS noise the learned model has the lower mean through far
fewer catastrophic transits (beyond p90), but EIV is more accurate on the typical
transit (median and p90 better); at 2 m EIV leads; with exact labels classical
wins by about 2x. B3 supports "fewer failures under realistic GPS noise, with
calibrated intervals", not "more accurate than classical".
New vs old (label-noise training): 5 m n=30 B3 15.6 vs 22.4, B3-env 21.7 vs
29.1; 90% coverage at 5 m 0.88 vs 0.64 / 0.74 (ens 0.93 / 0.95); exact labels B3
level at 30 (9.37 vs 9.57) and better at 40 / 50 (5.46 / 5.08 vs 6.96 / 8.31),
B3-env worse at 20 / 30 (49.4 / 16.1 vs 39.0 / 14.5), level at 40 / 50 (10.5 /
9.8 vs 10.4 / 10.0). Seeds: B3 bimodal (7.7-8.0 vs 11.5-12.0 at n=30), B3-env
tight (14.7-16.7).
Calibration curve, new_ens 20 / 30 / 40 / 50 points: B3 34.5 / 8.58 / 4.79 /
4.28; B3-env 47.2 / 14.4 / 8.82 / 7.75 (classical at 40 / 50 not yet on matched
transits; earlier unmatched B3 fully classical ~3.5 m at 40).
Geometry stage (geo_eval, median sensor error, 5 seeds): B3 3.2-4.7 / 2.0-2.6 /
2.2-2.8 / 2.6-3.6 m at 20 / 30 / 40 / 50 (classical 1.42 / 0.93 at 20 / 30);
B3-env 14.1-14.8 / 9.9-10.7 / 10.0-11.0 / 11.2-12.3 (classical 4.96 / 2.14).
ODD: the median sensor error rises from 30 to 50 points on both benchmarks
(localization still improves, the localizer reads the context directly);
unexplained, cheap diagnostic candidate. 90% coverage of sensor positions 0.90-0.98.
Sensors lost at n=30 (3 / 5): B3 11.3 / 14.8 (old 11.5 / 15.5), B3-env 18.5 /
23.2 (old 17.0 / 22.0); no matched classical. Controls: empty / permuted /
foreign context 500-1100 m (the geometry comes entirely from the context).
Val - test B3 n=30 +0.70 [-0.57, +2.02] (old +1.82 [+0.63, +3.01]).

**Geometry-stage rise from 30 to 50 points: diagnostic (22 November,
`geo_window_diag.py`, logs `geo_window_diag_{b3,b3e}.log`, finals s0 / s1 on B3,
s0 / s2 on B3-env, 400 deployments, evaluation only).** The rise is old: every
geometry model shows it from 40 to 50 (pilot 6.1 -> 7.6, step-3 3.1 -> 4.0), so
not the label-noise training, and window training (a 50-point window is always
the whole transit) did not remove it, so not the prefix-training cause of 13.13
either. Sensor error split into translation (common offset of the array) and
shape (error after removing it); median, s0:
| window | centroid to array | B3 sensor / transl. / shape | B3-env sensor / transl. / shape |
|---|---|---|---|
| [0,30) | 442 / 451 m | 2.64 / 1.80 / 2.33 | 9.88 / 8.19 / 4.82 |
| [0,40) | 488 / 493 | 2.81 / 2.00 / 2.25 | 10.02 / 8.30 / 4.63 |
| [0,45) | 518 / 525 | 3.12 / 2.26 / 2.38 | 10.49 / 8.87 / 4.83 |
| [0,50) | 553 / 558 | 3.51 / 2.65 / 2.58 | 11.16 / 9.62 / 5.10 |
| [5,50) | 592 / 599 | 3.29 / 2.40 / 2.49 | 11.26 / 9.66 / 5.08 |
| [10,40) | 561 / 568 | 3.09 / 2.21 / 2.64 | 11.45 / 9.96 / 5.30 |
| [10,50) | 634 / 641 | 3.16 / 2.33 / 2.45 | 11.72 / 10.23 / 5.10 |
| [20,50) | 719 / 727 | 3.82 / 2.78 / 3.06 | 13.64 / 12.25 / 5.88 |
Reading: (1) on B3-env the error follows the distance of the calibration points
from the array, whatever their number (30 points at 568 m = 50 points at 558 m),
and it is mostly translation (the array's overall position; plausibly the
unknown sound speed, whose range error grows with distance); (2) on B3 a size
effect on top: both 45-point windows beat the full 50, whichever 5 are dropped;
(3) the predicted sd stays flat as the error grows, so coverage falls 0.97 ->
0.91. So the learned stage does not discount far, less informative points (a
proper estimator gains from them: more leverage on c). Not the frame origin
alone ([5,50) has a farther centroid than [0,50) but is better on B3). Second
seed identical. Localization still improves to 50 points (the localizer reads
the context directly), so this limits the sensor estimates, not the headline.
Fix candidates (training, not run): per-point reliability weights in the stage,
a refinement pass (13.27: -15% sensor error), or calibration windows chosen
near the array.

**Matched classical at 40 / 50 points (22 November, `queue_b3_classical_n4050.sh`,
logs `eivp_{b3,b3e}_ln0_n{40,50}.log`, learned re-run with per-transit output
`fin_*_n{40,50}_pt` (same numbers as fin_*_n40/n50), paired `post_classical_n4050.log`).**
Matched calibration curve, exact labels, mean MAE (transit median / p90), 20 /
30 / 40 / 50 points (ranging floor B3 2.82, B3-env 2.86):
- B3 classical (positions fitted, true env): 18.2 / 4.67 / 3.49 (2.91 / 5.44) /
  3.21 (2.81 / 5.14); sensor error median 1.42 / 0.93 / 0.74 / 0.65 m.
- B3 learned new_ens: 34.5 / 8.58 / 4.79 (3.10 / 6.27) / 4.28 (3.08 / 6.04).
- B3-env classical (fully classical): 25.4 / 6.56 / 4.29 (3.41 / 6.83) / 3.69
  (3.15 / 5.87); sensor error median 4.96 / 2.14 / 1.39 / 1.06 m.
- B3-env learned new_ens: 47.2 / 14.4 / 8.82 (5.66 / 13.6) / 7.75 (5.45 / 12.3).
Paired new_ens - classical: B3 +1.30 [+1.03, +1.59] at 40, +1.07 [+0.88, +1.30]
at 50 (learned closer on 46 / 41%); B3-env +4.52 [+4.28, +4.78], +4.06 [+3.85,
+4.28] (13 / 9%). Reading: classical wins at every size; on B3 the gap narrows to
1.3x at 40-50 points (medians 3.1 vs 2.8-2.9), on B3-env it stays about 2x. The
classical sensor estimates keep improving with points while the learned stage's
get worse (B3-env 1.06 vs about 11 m at 50 points): the geometry stage is the
B3-env bottleneck (diagnostic above).

**Does the B3-env geometry stage infer the sound speed? (22 November,
`geo_env_diag.py`, log `geo_env_diag_b3e.log`, CPU, 400 deployments, finals s0 /
s2 and the earlier 160k model.)** Peak ranges = s x slant distance, s = 1500 / c;
a stage that ignores c misplaces each sensor radially by about (s - 1) x its
distance from the context centroid. Regression of the learned radial error on
that quantity: slope 0.74-0.80 for every model and window ([0,40), [0,50); 1 =
ignores c, 0 = corrects it), the earlier model without label noise included.
Translation error by quintile of |c - 1500| (edges 7 / 15 / 21 / 29 m/s; c
1470-1540): s0 [0,40) 6.1 / 6.8 / 7.7 / 10.8 / 12.8 m; also worse in the deepest
dz quintile (11.2 vs 7.5). Removing the c part leaves a radial error median of
about 4 m (from about 6). Reading: the stage corrects only about a quarter of the
sound-speed scaling (effective c error about 0.77 x |c - 1500|, median about
14 m/s, vs 1.0 m/s for the classical fit at 40 points); this is the main
B3-env-specific part of the geometry gap; the rest (about 4 m) is the precision
floor shared with B3. Targeted fix (training): an explicit environment head (s,
dz) in the geometry stage supervised by the simulator, its estimate used to
rescale the ranges the stage reads.

**Fairness of the improvements, and the soft environment head (22 November,
user decision).** Every proposed addition keeps the comparison fair: same
test-time inputs as the classical pipeline (calibration points with GPS labels and
ranges, target ranges; nothing true about the deployment), the same physical
knowledge (the classical solver gets it as equations, the network as simulated
training data). The comparison already leans to the classical side: EIV is told
the true GPS sd of each condition (`geo_classical_env.py` 245 / 252), the solver
gets the exact forward model, the range-noise sd (1.85 m) and bounds on c / dz
(`classical_lm.py` 12). Two additions change what the model is, not fairness:
hard rescaling of the ranges by the predicted s (hard-codes the one-scale
environment of this simulator, false with a real sound-speed profile) and the
least-squares polish (a hybrid, its own labelled row). **User decision: soft
environment head, no hard rescaling.** Proposed rule: decide on each remaining
change on validation numbers only; report pooled validation + test as before.

**Environment head implemented (22 November, opt-in, nothing launched).**
`spatial.geo_env_weight` (default 0 = no head, old checkpoints unchanged):
GeometryStage gets a float32 Gaussian head on the mean of the present sensors'
representations after the cross-sensor layer, output (s = 1500 / c, dz)
standardized with `geo_env_mean` / `geo_env_std` (B2 prior: 0.9967 / 0.0134, 72 /
26 m, as the pilot's head); the simulator's values enter only an auxiliary
Gaussian NLL (weight geo_env_weight), nothing in the model reads the estimate;
`estimate_environment()` reads it out. Trainer: `data.env_manifests` (glob of the
raw manifests; all 20 000 B3-env geometry ids covered) -> (s, dz) table by
geometry id, passed as `env`; both settings required together; per-epoch log line
with the head's mean |c error|. `geo_env_diag.py` reports the head's |c| / |dz|
error for such models. Checks (CPU, scratchpad): with the head off the new code
gives bit-identical outputs on the final B3-env s0 checkpoint (predictions,
positions, sds); a 2-epoch trainer smoke run with the finals' overrides + warm
start works (3.14 M parameters, +0.017 M) and the evaluation loader rebuilds the
head; overfitting one batch takes the head's c error from 20 to 7 m/s in 150
steps. Pilot evidence for the head: the synthetic pilot has one and its b3env
sensor error is close to b3's (refined, 40 points, step 70k: 2.58 vs 2.43 m, least
squares 1.72 / 1.70), against about 7 m between the real B3-env and B3 stages.
Proposed run: B3E_small_win_geo_warm_r160k_ln5_env = the finals' recipe +
`model.spatial.geo_env_weight=1.0 data.env_manifests=...`, seed 0 first (about
3.6 h, after the pilot), go / no-go on validation against the final s0 (stage
sensor error, sound-speed slope, head c error, localization at 20 / 30 / 40),
then seeds 1-4 and the paired final evaluation.

**Synthetic pilot, 160k steps (fresh tasks, refine 1; launched 22 November 19:55,
done 23 November 02:33, 6.6 h; `pilot_geom_fresh_ref1_160k.log`, checkpoint
`pilot/est_fresh_ref1_160k.pt`).** Sensor error median (mean / p90) on the fixed
validation-geometry test tasks, refined vs least squares (40k-step reference
refined in brackets):
- b3env n=20: 4.51 (17.5 / 25.2) vs 6.30 (22.9 / 28.5) [7.76]; n=30: 2.38 (5.40 /
  9.18) vs 2.67 (6.19 / 13.2) [4.75]; n=40: 1.72 (2.92 / 5.92) vs 1.72 (3.27 /
  7.78) [4.39].
- b3 n=20: 4.65 (15.8 / 25.5) vs 5.74 (21.5 / 28.4); n=30: 2.50 (5.40 / 8.63) vs
  2.60 (6.10 / 13.0); n=40: 1.65 (2.77 / 5.65) vs 1.70 (2.96 / 6.65) [3.88].
- First pass alone at 40: 3.12 (b3env) / 3.09 (b3), about 1.8x least squares.
Curve (b3env n=40 refined): 6.21 (40k), 5.24, 3.17, 2.58, 2.26 (80k), 1.95
(100k), 1.88, 1.74 (140k), 1.73, 1.72 (160k): flattening at the end.
Reading: the earlier "precision floor" (3x least squares at 40k) was training
length, not a limit of learning: pure learning (no solver) matches least squares
on the median at 40 points and beats it on mean and p90 at every size (fewer
failed calibrations), with the unknown environment handled (b3env = b3).
Caveats: synthetic ranges from the slant-range model, no GPS noise, ranges given
directly. Decision rule (within 1.5x of least squares at 40) met: the transplant
into the real model is warranted. Next check (CPU, evaluation only, running):
`pilot_transfer.py`, the pilot estimator with no training on the REAL validation
windows (first / peak ranges = X[..., :10] / X[..., 10:20] x 1000 m) against the
real stage and least squares on the same windows.

**Pilot transfer to the real data, no training (23 November, `pilot_transfer.py`,
logs `pilot_transfer_{b3e,b3}.log`; validation, 200 deployments, each donor window
once, identical windows for all four).** Sensor error median (mean / p90), at
20 / 30 / 40 / 50 points:
- B3-env pilot refined 5.28 (25.0 / 36.4) / 2.90 (13.0 / 13.7) / 2.16 (11.1 / 10.7)
  / 1.89 (11.0 / 11.3); real stage (final s0) 15.3 / 10.2 / 10.35 (15.0 / 26.2) /
  11.5; least squares 5.75 (18.8 / 24.0) / 2.47 (5.11 / 11.2) / 1.50 (2.93 / 6.36) /
  1.11 (1.92 / 4.36).
- B3 pilot refined 4.56 / 2.69 / 2.00 (9.66 / 8.91) / 1.68 (9.26 / 8.21); real
  stage 5.35 / 2.86 / 2.99 (7.62 / 11.3) / 3.76; least squares 4.58 / 2.12 / 1.39
  (2.47 / 5.44) / 1.07.
Reading: on the median the transferred pilot is 5x better than the real B3-env
stage and within 1.4-1.7x of least squares; its tail is not (mean 11 vs 2.9 m).
Cause (`tail_diag.py`, scratchpad; B3-env, 40 points): 6.7% of sensors fail (> 20
m); a sensor whose window holds any first-arrival record more than 20 m off the
slant model fails 91.9% of the time, without one 3.0%. Real first-arrival
outlier rate 0.11% of records (peak 0.019%, as the pilot's 0.02%); the pilot's
generator has no first-arrival outliers. A simulator-mismatch in the synthetic
tasks, not a learning limit.

**Environment head, seed 0 (B3E_small_win_geo_warm_r160k_ln5_env, trained 02:33 -
04:28 alone on the GPU; validation only, against the final s0).** Geometry stage
sensor error median at 20 / 30 / 40 / 50: 14.8 / 9.59 / 9.57 / 10.6 vs 15.3 / 10.3 /
10.3 / 11.4 m (`env_s0_geo.log`). Sound-speed slope 0.69 vs 0.74 ([0,40)); the
head's own c error median 8.4 m/s, dz 11.3 m (classical c error about 1 m/s).
Localization, 2000 validation deployments, paired: n=20 -0.66 [-1.59, +0.23]
(n.s.), n=30 15.88 vs 16.60 (-0.72 [-1.19, -0.26]), n=40 10.26 vs 10.83 (-0.57
[-0.89, -0.25]); env better on 53% of transits. Reading: a small, significant
gain, but the slope barely moves: the decision rule (slope drops clearly AND
localization improves) is only half met. The current stage, not the missing
environment label, is the limit (the pilot handles the environment, b3env = b3).

**User decision (23 November): the learned localizer keeps its context attention.**
A localizer without context would be the plain regressor, outside the NP / PFN
framework of the thesis, so the proposed context-free variant (pilot environment
estimate as an extra input instead of the context attention) is dropped. The
transplant replaces only the 0.63 M geometry stage; the 2.49 M localizer
(sensor-set layers 1.78 M, context attention 0.59 M, input maps and head 0.12 M)
stays as it is. Pilot environment head on the real B3-env validation windows
(160k checkpoint, 40 points): c error median 4.0 m/s (p90 18), dz 10.8 m (p90 39)
vs classical 1.0 m/s / 1.5 m. If the transfer holds, a size sweep of the pilot
estimator follows (user decision).

**Pilot fine-tuned with the real training outliers (23 November, step 1 approved;
`first_outlier_check.py` -> `pilot/outliers_{b3env,b3}_train.npz`, `pilot_geom.py
--outliers --init`, 30k steps, lr 1e-4, 10:10 - 11:25; checkpoint
`pilot/est_fresh_ref1_160k_ft30k_out.pt`; logs `pilot_geom_fresh_ref1_160k_ft30k_out.log`,
`pilot_transfer_{b3e,b3}_ft.log`).** Real-record outliers measured on TRAINING
deployments only: first arrivals 0.10% of records are missing-detection codes
(-249.6 / -244.6 m), more frequent at short horizontal range (0.13-0.15% below 400 m,
0.02-0.03% above 1.5 km), not clustered; peaks 0.02% (0.004% codes, the rest late
by up to +2.7 km). The generator now draws both from those, at the measured rates
(generated 0.104% vs measured 0.106%). Synthetic test tasks unchanged (b3env n=40
1.68 vs least squares 1.72). Real validation windows, no training on real data,
sensor error median (mean / p90), refined pilot vs least squares (same windows,
from `pilot_transfer_{b3e,b3}.log`):
- B3-env 20 / 30 / 40 / 50: 4.67 (18.4 / 24.0) vs 5.75 (18.8 / 24.0); 2.44 (5.41 /
  8.59) vs 2.47 (5.11 / 11.2); 1.71 (3.33 / 5.90) vs 1.50 (2.93 / 6.36); 1.38 (2.73
  / 4.68) vs 1.11 (1.92 / 4.36). Before the fine-tune at 40: 2.16 (11.1 / 10.7);
  current stage 10.35 (15.0 / 26.2).
- B3: 4.22 vs 4.58; 2.25 (5.23 / 7.69) vs 2.12 (4.90 / 10.0); 1.53 (3.08 / 5.25) vs
  1.39 (2.47 / 5.44); 1.24 (2.44 / 4.26) vs 1.07 (1.78 / 3.84); current stage at 40
  2.99 (7.62 / 11.3).
Reading: the tail is gone (B3-env mean at 40: 11.1 -> 3.33). The pilot ties or
beats least squares at 20-30 points (median and p90), trails by 1.1-1.25x at 40-50,
and is 6x better than the current stage on B3-env (2x on B3), with no real data
in its training. Environment head (fine-tuned, 40 points): c error median 2.9 m/s
(p90 12), dz 6.5 m (p90 32), vs classical 1.0 / 1.5 (not used by the localizer).
Transfer judged satisfactory -> next: size sweep of the pilot estimator (user
decision), then the transplant.

**Pilot estimator size sweep (23-24 November; `queue_pilot_size_sweep.sh`, 11:57 - 00:59; each variant = the
reference recipe: 160k clean fresh steps + 30k outlier fine-tune, seed 0; logs `pilot_geom_fresh_ref1_160k_<v>[_ft30k_out].log`,
`pilot_transfer_{b3e,b3}_<v>.log`).** Parameters = estimator + refinement network. Sensor error median / mean [m]
at 40 points (30 points in brackets); real = validation windows, no real data in training, same windows as the
reference; least squares (real) B3-env 1.50 / 2.93, B3 1.39 / 2.47:
| variant | params | synthetic b3env | real B3-env | real B3 |
|---|---|---|---|---|
| d192 4+2 (reference) | 4.09 M | 1.68 / 2.91 | 1.71 / 3.33 (2.44 / 5.41) | 1.53 / 3.08 (2.25 / 5.23) |
| d120 4+2 | 1.61 M | 1.66 / 3.02 | 1.73 / 4.14 (2.50 / 6.11) | 1.61 / 4.00 (2.41 / 6.16) |
| d96 4+2 | 1.03 M | 1.67 / 3.07 | 1.71 / 3.82 (2.43 / 5.56) | 1.59 / 3.64 (2.42 / 5.98) |
| d120 2+1 | 0.91 M | 1.98 / 3.61 | 1.96 / 4.15 (2.72 / 6.62) | 1.87 / 4.16 (2.67 / 7.03) |
Selection rule (fixed in advance: smallest variant within 10% of the reference on median AND mean at 40 points,
both benchmarks): NO variant passes. Every variant fails on the mean (d96 +15% / +18%, d120 +24% / +30%); the
medians of both 4+2 variants are within 5%. On synthetic tasks both 4+2 variants match the reference (<= 5%),
so the gap is the real-data tail, not capacity on the clean task. Not monotone in size (d96 beats d120 on the
real mean), so the tail is probably partly seed noise (one seed each, unmeasured). 2+1 layers is worse
everywhere (+15-22% median): depth matters. Default by the rule: the reference (4.09 M).

**User decision (24 November): option B.** Transplant BOTH the reference estimator (d192 4+2, 4.09 M) and d96 4+2
(1.03 M), seed 0 each, in the two GPU lanes; decide on validation localization against the final s0 (the
reference stays the default by the pre-fixed rule; d96 is the challenger).

**Transplant implemented (24 November, opt-in; default unchanged).** `model.spatial.geo_type=pilot` in `ctxreg`
(`PilotGeometry`, `PilotNet` = pilot_geom.Est with padding masks and the same parameter names, `_canon` = the
pilot's canonical frame with a mask): reads only delay features 0 / 1 (first-arrival / peak ranges, km) and the
calibration positions in meters; first network, then `geo_pilot_refine` (1) passes of the refinement network
(input estimate detached, as the pilot); float32 always; the canonical per-axis sds become the diagonal of the
rotated covariance; auxiliary loss = the pilot's NLL of every pass in the canonical frame (weight geo_weight, mean
over present sensors and axes); no environment head. Sizes `geo_pilot_d / _layers / _xlayers`; weights from
`geo_pilot_init` (pilot checkpoint, loaded by the trainer after training.init_from, sizes checked strictly).
`geo_detach` (default false): the localizer reads the estimates detached (geometry trained by its own loss only).
Trainer: per-epoch line "geometry: mean sensor-position error train / val" in geometry mode (run_epoch returns a
7th value); in pilot mode a hard stop if the model's label statistics (from init_from) differ from the data's
(the estimator converts normalized labels to meters with the model's: a smoke run on a 400-deployment subset had
y_std 403 vs the checkpoint's 394.5, a 2% scale error, about 10 m on the sensors; the full cell matches the pe15
source, as the finals' log shows). Checks (scratchpad `transplant/`): default path bit-identical to the pre-edit
code on the final B3-env s0 (predictions, variances, loss, sensor estimates; masked context points and lost
sensors); in-model estimator = pilot_transfer.py on the real val windows within 1-9 mm (n=40 1.71 / 3.33 m, same
statistics); 15 padded garbage points change the estimates by <= 1 mm; empty context finite; mirrored scenes give
the same error (1.70 / 3.44 vs 1.71 / 3.33: the trainer's reflection augmentation is harmless; training
geometries balanced in handedness); eval-loader round trip rebuilds PilotGeometry with identical weights;
geo_detach cuts the localizer's gradient into the geometry exactly. Gradient norms (always clipped at 1 in both
models): stage model total 39 (geometry 28, localizer 30), pilot model 163 (147, 67). Parameters: d192 model 6.58 M,
d96 model 3.53 M (final: 3.12 M). Pilot alone on random-start val windows (the trainer's validation mode), median /
mean: n=10 17.1 / 75.8, 20 5.61 / 13.9, 30 3.02 / 5.68, 40 1.83 / 3.38, 50 1.38 / 2.73 m; current stage 123 / 220,
16.1 / 48.7, 11.7 / 21.7, 11.0 / 16.6, 11.5 / 16.6. Smoke without warm start (random localizer, subset): val
geometry mean 7.3 -> 8.4 m after epochs 1-2 (from 3.4): the end-to-end gradient degraded the estimator there.
Diagnostic launched 09:08 / 09:11 (`diag_b3e_pilot_grad.sh`, `_e2e.sh`; runs DIAG_b3e_pilot_{e2e,detach}): the
finals' exact recipe + pilot d192, end to end vs geo_detach, 3 of 24 epochs each, side by side; reference final s0
val MAE ep1-3 64.2 / 45.7 / 43.7 (532 s per epoch in two lanes).
Diagnostic result (stopped after epoch 3, 10:01; validation, 40-point random-start windows, mean sensor error /
localization MAE [m]): end to end ep1-3 6.56 / 18.9, 6.03 / 15.1, 6.50 / 14.6; geo_detach 6.22 / 24.4, 5.39 / 13.8,
5.61 / 16.2; final s0 (current stage) MAE 64.2 / 45.7 / 43.7 (ep4 34.1, ep24 11.36). Pilot alone on the same kind
of windows 3.38. Reading: (1) both far ahead of the current stage at equal epochs (14.6-16.2 vs 43.7 at ep3);
(2) the geometry settles near 6 m in both (no runaway), so most of the rise from 3.4 m is the estimator's own
fine-tune (GPS label noise U(0, 5) m in training, scored on exact labels; sensor dropout; lr 3e-4), not the
localizer's gradient; detaching keeps it 0.3-0.9 m lower at every epoch; (3) localization: no winner after 3
epochs (lead swaps, epoch-to-epoch noise ~2 m). Epoch time with two runs side by side 1016-1064 s (finals 532 s):
a 24-epoch d192 run takes about 7 h in two lanes.
**User decision (24 November): detached, both sizes.** Launched 10:07 (`queue_b3e_pilot_det.sh`, log
`queue_b3e_pilot_det.log`): B3E_small_win_pilot192_warm_r160k_ln5_det (6.58 M) and
B3E_small_win_pilot96_warm_r160k_ln5_det (3.53 M), seed 0, the finals' recipe + geo_type=pilot + geo_detach=true,
side by side; then eval_calibration val+test per transit at 20 / 30 / 40 and 30 with 5 m GPS noise (tags pdet_*),
geo_eval (val), and the paired VALIDATION summary `pdet_summary.log`. Rule fixed beforehand: adopted if better than
the final s0 at 30 and 40 points; d96 unless d192 is significantly better (interval excluding 0) at 30 or 40.

### 13.30 Validation fix and MFP audit (24 November, user-approved)

**Validation draws fixed (open issue 6).** `make_collate` (scripts/train/train_np_geometry.py) got `reset_rng()`:
a shared counter (`multiprocessing.RawValue`) that every (forked, persistent) worker checks, restarting its
generator from `seed` after a reset; the epoch loop resets the validation collate before every validation. Test
(lr = 0, 3 epochs, frozen model, B3-env subset): before, validation MAE 671.46 / 672.06 / 670.80 (4 workers) and
671.73 / 669.70 / 669.73 (no workers); after, 671.46 x 3 and 671.73 x 3 (epoch 1 unchanged); the training stream
is bit-identical to the old code in both modes (train MAE 686.14 / 684.01 / 692.01 and 691.14 / 686.55 / 680.53).
A first version with non-persistent validation workers also fixed validation but shifted the training shuffle
from epoch 3 (an extra draw from torch's main generator per epoch); replaced. Runs launched before the fix (the
transplant pair) keep the old behaviour; every final run picked its best epoch in the last 4-10% of training, so
earlier best.pt choices are unaffected in practice.

**MFP audit (open issue 2), launched 11:59** (`queue_mfp_audit.sh`, log `queue_mfp_audit.log`; CPU fits, then MFP on
the GPU): `b2_focal.py` got opt-in `--n-starts`, `--nctx`, `--fix` (parameters at their TRUE values, diagnostics
only; one free parameter = an even grid) and `--every`; the defaults reproduce b2_focal.npz exactly (3 deployments:
fits and replica tables identical). Subset: every 4th held-out deployment (200 of 800). Variants: base (existing
fits on the subset), n40 (40 calibration points), truedepth (h0, hr0 true; c, c2/c, k fitted), onlyc (everything
true except c, 71-point grid), search10 (400 random draws + Nelder-Mead 200 evaluations from the 4 best, about
1200 evaluations per fit), n40s10 (both). Cost: about 50 s per deployment at 10 points, 110 s at 40, with the
default search. Side finding: the fitted h0 and hr0 errors move together (e.g. -2.21 / -2.18 m), so the tone may
constrain mainly their difference (receiver depth), a real ambiguity rather than a weak search.

**Final-configuration code (24 November, user-approved items 2 and 3 of the configuration review; opt-in,
defaults unchanged).**
- `data.thetas` (list; `config/data/_base.yaml`, trainer after loading): keeps only those channel options in
  training and validation. B1 with `[0.1]`: train 48 000 -> 24 000, val 6000 -> 3000 transits, so 160k steps =
  320 epochs (warm-up 8 = 4000 steps). Evaluation unchanged (eval_calibration records theta per transit).
- True-environment bound inside `ctxreg`: `spatial.env_input` (keys of h0, hr0, c, c2f, k; requires
  ctx_gate=false and no geometry mode) appends the deployment's true environment, mapped to [-1, 1] over the
  B2 prior (`ENV_INPUT_PRIOR`, as regressor_env.py), to every sensor token (SetBody `extra`); `env_in` (B, E)
  is required for such a model and refused otherwise. `env_input_table(glob, keys)` (src/models/ctxreg.py)
  builds the table from the manifests (NaN where missing). Trainer: `data.env_input_manifests` (both settings
  required together, coverage of every train / val id checked). Evaluator: `eval_calibration.py
  --env-manifests` (required for bound models; coverage asserted). Parameters 1.90 M (the ablation's, plus 5
  input columns). Manifests: B2 `data/pathD/hermite_distinct/_manifest_*.pkl` (4000 ids), B1+B2
  `data/b1b2/hermite_distinct/_manifest_*.pkl` (20 000 ids), all covered, values within [-1, 1].
- Checks: outputs of the chirp B2 final s0, its ablation s0 and the B3-env final s0 on fixed batches (with
  lost sensors) bit-identical before and after (`scratchpad/transplant/ref_outputs.py`); 2-epoch smoke runs:
  bound on a tone B2 subset (SMOKE_bound_b2), B1 theta 0.1 (SMOKE_b1_theta01); env_input with the context
  branch refused; the evaluator refuses a bound model without --env-manifests and scores it with them
  (1600 transits, per-transit file written).

**MFP audit, results (24 November 15:03; 200 held-out B2 deployments = every 4th, 1200 transits, all 50
points; MFP with the environment fitted from calibration points of another transit, as before).** MAE [m]
(median point; fit errors median h0 / hr0 / c):
| variant | MFP MAE | fit errors |
|---|---|---|
| base (existing fits: 40 random + Nelder-Mead 2 x 50, ~140 evaluations) | 13.71 (2.17) | 1.4 m / 1.2 m / 11.6 m/s |
| 40 calibration points, same search | 5.80 (1.90) | 1.41 / 1.28 / 10.6 |
| stronger search (400 random + Nelder-Mead 4 x 200, ~1200 evaluations), 10 points | **1.41** (0.46) | 1.15 / 1.13 / **0.99** |
| stronger search, 40 points | **1.27** (0.43) | 0.85 / 0.82 / 0.53 |
| diagnostic: true h0, hr0 (c, c2/c, k fitted) | 1.19 (0.43) | 0 / 0 / 0.42 |
| diagnostic: everything true except c (grid) | 1.16 (0.42) | 0 / 0 / 0.40 |
| (full set, true environment, section 3.1) | 1.11 | |
Learned tone B2 models on the same 200 deployments (`ens_b2_n10` per transit, 80k recipe, no label noise,
10 points): C 1.62 (3-seed ensemble 1.48), original PFN 1.79 (1.66), 2.57 M 80k 2.08 (1.85), gate closed 4.63;
full-set 2.57 M at 160k (s0) 1.48. Subset base 13.71 = full set 13.51, so the subset is representative.
Reading: **the 13.5 m MFP baseline was weak because of its search, not its information**: the sound speed was
fitted badly (11.6 m/s median error); with ~1200 evaluations per fit it is found to 1 m/s and MFP from 10
calibration points reaches 1.41 m, level with or better than every learned tone model (best learned 1.48 m,
ensembles; single seeds 1.48-1.62). The depth errors barely matter (h0 and hr0 errors move together; the
diagnostics with true depth gain only 0.2 m). **Claim "tone: decisive, 5-8x over MFP" is withdrawn**; on tone B2
an exact-physics inversion with enough search is at least as accurate as the learned models. Learned
advantages left to quantify: inference cost (the stronger fit takes about 7 min of CPU per deployment, ~1200
forward-model runs per fit, against milliseconds), robustness, uncertainty; and model mismatch (MFP needs
the exact forward model; the simulator has none), which makes the deferred mismatch experiment central.
Not yet run: the stronger search on all 800 B2 deployments and on B1+B2 (16.98 m with the weak search).

**User decisions (24 November, after the MFP audit).** (1) Stronger-search MFP on the full B2 and B1+B2 sets plus
the GPS-noise test (2 / 5 m) with it: `queue_mfp_strong.sh` launched 24 November (logs `mfps_fit_*`,
`mfps_mfp_*`, files `output/eval_paper/mfp/cache/mfps_*.npz`; about 2 h per run, 6 runs). (2) The
model-mismatch experiment is left for the end, only if another strong result is needed. (3) Correct every
wrong claim in the tutor document, stating that MFP reaches parity only with the exact forward model and a
search about 9x larger than the original (about 1200 forward-model runs per fit, minutes of CPU per deployment).

**Transplant result (24 November; queue done 16:31; `pdet_summary.log`, `pdet_n*.log`, `pdet_geo.log`).** B3-env,
seed 0, detached estimator, paired with the final s0 on the same transits. Validation (2000 deployments, 12 000
transits), mean MAE [m] (median / p90):
| | final s0 (stage) | d192 (6.58 M) | d96 (3.53 M) | d96 - d192 |
|---|---|---|---|---|
| 40 points | 10.83 (6.77 / 16.1) | 4.40 (3.34 / 6.45) | 4.43 (3.38 / 6.44) | +0.03 [-0.11, +0.17] |
| 30 points | 16.60 (7.41 / 23.0) | 6.52 (3.75 / 7.94) | 6.65 (3.71 / 7.80) | +0.13 [-0.24, +0.54] |
| 20 points | 50.82 (11.3 / 160) | 24.99 (5.26 / 27.2) | 24.65 (5.17 / 27.5) | -0.34 [-1.17, +0.39] |
| 30 points, GPS 5 m | 22.76 (9.46 / 29.6) | 13.24 (6.69 / 15.7) | 13.60 (6.62 / 15.9) | +0.36 [-0.07, +0.80] |
Both beat the final s0 on 87-94% of transits (75% under GPS noise); intervals of the differences to the final s0
all exclude 0 by far. **Rule (fixed beforehand): adopted; d96 (1.03 M estimator, 3.53 M model) since d192 is not
significantly better anywhere.** Pooled val + test (eval seed 0, the paper's protocol): d96 23.95 / 6.55 / 4.28
at 20 / 30 / 40 points, 13.01 at 30 with 5 m GPS noise, against the matched fully classical 25.4 / 6.56 / 4.29 and
EIV 21.3 (13.29): parity with exact labels at 30-40 points, ahead at 20 and clearly ahead under GPS noise, with one
seed (paired test against classical to be run on the finals). 90% coverage 0.95 (0.88 at 5 m GPS noise). Geometry
(geo_eval, 200 val deployments), median / mean sensor error at 20 / 30 / 40 / 50 points: d96 4.00 / 24.5, 1.74 /
4.38, 1.14 / 2.28, 0.95 / 1.66 (90% coverage 0.93-0.94); final s0 15.3, 10.3, 10.3, 11.4; least squares on real
windows (pilot_transfer) 5.75, 2.47, 1.50, 1.11; fully classical (matched, 13.29) 4.96, 2.14, 1.39, 1.06. The
sensor estimate now improves with more points (the old stage got worse from 30 to 50). Training: d96 5.8 h, d192
6.3 h side by side; final validation MAE 4.28 / 4.24 (final s0 11.36).

**Launched 24 November 16:41 (user: "launch both GPU lanes and the CPU changes").**
- GPU lane 1, `queue_final_tone.sh` (log `queue_final_tone.log`): tone B2 (PD_B_{lean,nogate,bound}_win_d192_l6_f2_r160k_ln5:
  3 / 3 / 2 seeds), then B1+B2 (B12_{lean,nogate,bound}_win_d192_l6_f2_r160k_ln5, cell g16000_t6), then B1 theta 0.1
  (CL_B_{lean,nogate}_win_d192_l6_f2_r160k_ln5_th01); each benchmark's evaluation right after it (tags fin_b2_*,
  fin_b12_*, fin_b1_*: n 10 / 1 / 40, GPS 2 / 5 m, random window, sensors lost 3 / 5 / 7, tone drift copies d0 /
  d3h1 / d10h3 / c3 / c10 / h1 / h3 (B2), same-transit fallback n 1 / 10 / 30, cross-evaluation of B1+B2 on B2 and
  B1, context controls, intervals; bound models evaluated with --env-manifests).
- GPU lane 2, `queue_final_b3_pilot.sh` (log `queue_final_b3_pilot.log`): B3_small_win_pilot96_warm_r160k_ln5_det s0
  first (interim check pfin_b3_s0_check*: 30 / 40 points against the old B3 final s0), then
  B3E_small_win_pilot96_warm_r160k_ln5_det s1-4, then B3 s1-4; evaluation pfin_{b3e,b3}_* (20 / 30 / 40 / 50 points,
  GPS 2 / 5 m at 20 / 30, sensors lost 3 / 5 at 30, geometry, controls, intervals; new = 5 new seeds, old = the
  stage finals) and the paired comparison against the matched classical / EIV -> `pfin_paired.log`.
- CPU: `geo_classical_env.py --drop k` (opt-in with --eval-protocol: eval_calibration's lost sensors, zero weight
  in calibration, linear start and localization; exact labels only; default output identical to the old code on
  a 20-deployment check) -> `queue_b3_classical_drop.sh` (B3 true_env and B3-env full, n 30, drop 3 / 5; files
  classical_b3_eiv/{b3,b3e}_ln0_drop{3,5}.npz; about 1.5 h). `floor_check_b2c.py` (new, chirp B2 ranging floor
  with true geometry and environment: peak only / peak + first arrival standardized by training residuals / + a
  Gaussian prior on the source position; same transits as the learned finals) -> `floor_check_b2c.log`.
  `b1_mfp.py` got opt-in `--only-theta` and `--all-points` (defaults identical to the committed version on a
  6-deployment check); `queue_b1_theta01_rescore.sh`: AOR B1 models (CL_B_pfn, CL_B_cnpF, CL_A_rcnp, 3 seeds) through
  eval_calibration with per-transit output and the theta 0.1 summary (`aor_b1_theta01.log`), and MFP with the true
  environment on theta 0.1, all 50 points (`mfp_b1_theta01_all.log`).
- Still running from earlier: `queue_mfp_strong.sh` (CPU, about 12 h).

**Short CPU jobs, results (24 November 17:01-18:18).**
- Matched classical with sensors lost, 30 calibration points, exact labels (eval_calibration's lost sensors; files
  classical_b3_eiv/{b3,b3e}_ln0_drop{3,5}.npz), mean MAE [m] (median transit) at 0 / 3 / 5 lost: B3 positions fitted
  with the known environment 4.67 / 5.90 (3.88) / 7.80 (4.89), sensor error median 0.93 m; B3-env fully classical
  6.56 / 8.11 (5.03) / 10.87 (6.52), sensor error median 2.14 / 2.47 / 2.86 m. Ranging floor with 3 lost 3.62 (B3),
  3.67 (B3-env). The old learned finals (stage) had 11.3 / 14.8 (B3) and 18.5 / 23.2 (B3-env); the estimator finals
  are paired against these files when lane 2 ends (`paired_cmp.py --drop k`).
- Chirp B2 floor check (`floor_check_b2c.log`; 4800 transits, eval seed 0; true positions and environment): peak only
  1.389 m, peak + first arrival 1.395, + Gaussian position prior 1.397; learned finals on the same transits 1.194
  (3 seeds averaged) / 1.112 (ensemble). Training residuals: peak -0.11 +- 1.85 m, first arrival -6.50 +- 3.59 m;
  prior sd ~195 m (too broad to matter). So neither the second range nor a position prior explains why the learned
  model beats the floor by 14-20%: the candidates left are the other two delay features (log peak amplitude,
  delay spread) and a non-Gaussian learned prior. Test: target-feature permutation at evaluation (cheap), then a
  range-only retrain if needed (open issue 5).
- B1 on the theta 0.1 half (`aor_b1_theta01.log`, `mfp_b1_theta01_all.log`): AOR models, 10 calibration points,
  pooled val + test: PFN 18.57 [18.16, 19.02] (both thetas 19.70), S-AttnCNP 27.42 (28.39), S-RecCNP 44.97 (45.21).
  MFP with the (fixed, known) true environment, theta 0.1, all 50 points, 2000 deployments: **1.77 m** (median point
  0.60 m; earlier 3.80 m was both thetas, points 11-50). The earlier learned B1 models on the theta 0.1 half: 2.06 /
  2.01 m (attention / gate closed, 80k, trained on both thetas): on B1, where the environment is fixed and known,
  exact-physics MFP is ahead of the learned models; the theta 0.1 finals (160k) are pending.
- Feature-shuffle test (`feature_perm_b2c.py`, log `feature_perm_b2c.log`; chirp B2 finals, 4800 transits, eval seed
  0; one target feature shuffled across the 50 points of its transit, the context intact), MAE [m] intact -> shuffled:
  | | intact | first arrival | peak range | log amplitude | delay spread | amplitude + spread | both ranges |
  |---|---|---|---|---|---|---|---|
  | new s0 / s1 / s2 | 1.33 / 1.10 / 1.15 | 16.4 / 12.2 / 17.1 | 144 / 149 / 144 | 1.37 / 1.12 / 1.18 | 1.39 / 1.14 / 1.19 | 1.43 / 1.14 / 1.22 | 159 |
  | gate closed s0 | 2.82 | 35.6 | 144 | 2.85 | 2.96 | 2.94 | 159 |
  Reading: amplitude and spread carry almost nothing (+2-8%; with both shuffled two of three seeds still beat the
  1.39 m floor, 1.14 / 1.22), so they do NOT explain the advantage over the floor; the model reads position from
  the two ranges (the first-arrival shuffle costs 10-15x although the classical gains nothing from that range: the
  model uses it jointly with the peak, or depends on their consistency; a shuffle importance overstates correlated
  features). Remaining candidates: range-dependent or per-deployment biases that the model calibrates and the
  classical model (one global bias and scale) does not. Cheap test: the floor with a range-dependent bias curve and
  a per-deployment bias from the calibration points.
- Floor with range-bias curves (`floor_check_b2c.py`, added variants): the peak bias is flat over the range bins
  (-0.22 .. +0.05 m, scale 1.83-1.86 m); per-deployment bias from 10 calibration points: sd 0.26 m (peak, mostly
  estimation noise), 1.82 m (first arrival). Floors: peak + curve 1.381, both + curve 1.396, + per-deployment bias
  1.410 / 1.422 m: no gain. Residual structure (training, 1.5 M records): corr(peak, first-arrival residual) -0.10;
  common mode across sensors 0.4% of the variance; lag-1 autocorrelation along a transit -0.003; but peak residual
  sd 1.45 m with excess kurtosis -0.95 (near uniform). **Both range features lie exactly on a 4.99 m grid** (1500 /
  (601 taps x 0.5 Hz) = c / B: tap indices, no sub-sample interpolation in data/process_data.py), so the peak error
  is a uniform quantization error (5 / sqrt(12) = 1.44 m).
- Floor with the matching noise model (`floor_check_uniform.py`, log `floor_check_uniform.log`; true positions and
  environment; 800 transits of eval seed 0): least squares 1.384, posterior mean under a soft box likelihood (half
  a cell + 0.3 m, tau 0.3 m) 1.199, most-likely grid point 1.176 m; learned on the same transits 1.192 (3 seeds
  averaged), 1.108 (ensemble). **Explained: the learned chirp models exploit the bounded (quantized) range error;
  a classical estimator given the right error model matches the single seeds** (the ensemble stays ~6% ahead).
  Consequences: the chirp B2 "15-20% better than the physics LS pipeline" and the B3 / B3-env parity are against
  Gaussian least squares, which is the wrong noise model for these features; the strong classical baseline for
  every chirp benchmark is calibration + box-likelihood localization (and possibly box-likelihood calibration).
  [Superseded 24 November (13.31): the user excluded the box likelihood from the baselines.]
  The quantization is a processing artifact (no peak interpolation); a real system would interpolate the
  matched-filter peak. Not run yet: the quantization-aware classical on chirp B2 (environment fitted) and B3 /
  B3-env (decision for the user).

### 13.31 Quantization-aware classical baselines (approved 24 November 21:00, running)

Follow-up of 13.30 (the chirp range features are tap indices on a 4.99 m grid). Code (all opt-in, the default
output of every script unchanged):
- `scratch/context_diag/quant_lik.py`: the noise model and the grid posteriors. Peak range R = cell x round((r +
  delta(r) + nu) / cell), r = s x slant range, delta(r) = a + b log(r / 300 m), nu ~ N(0, sigma^2), outliers eps
  uniform over +-50 m; so p(e) = (1 - eps) [Phi((e - delta + h) / sd) - Phi((e - delta - h) / sd)] / 2h + eps / 100,
  sd^2 = sigma^2 + extra^2 (extra = added range uncertainty from estimated positions). Fitted by maximum likelihood
  on TRAINING residuals against the true geometry and environment (`quant_lik.py fit`, 3 M ranges each;
  `output/eval_paper/context_diag/quant/prm_{b2c,b3,b3e}.json`): a -0.13 / -0.20 / -0.13 m, b -0.23 / -0.09 /
  -0.13, sigma 0.11 / 0.07 / 0.09 m, eps 0.10% / 0.20% / 0.18% (chirp B2 / B3 / B3-env); mean log likelihood
  -1.66 against -1.81 for the Gaussian of the same sd (perfect box: -1.61). Training residuals: 96.5% inside the
  half cell, 99.8% within 0.3 m of it, 0.03% beyond 7.5 m. Fast path: a tabulated log likelihood (`Table`, error
  < 2e-4) for a set of extra sd values; grid posteriors in worker processes (`QL_PROCS`).
  `box_localize`: posterior mean of a point on a +-8 m grid at 0.5 m around a start, then +-4 m at 0.2 m around the
  coarse mean (uniform prior, optional Gaussian prior); `box_env`: posterior mean of (c, dz) on a c +-12 m/s x dz
  +-16 m grid, then c +-2.5 x dz +-5 m around it. 1.5 ms per point per core.
- `classical_drop_b2.py --box prm.json [--raw <manifests>] [--eiv]`: variants box_loc (least-squares environment +
  box localization), box (box environment + box localization); with GPS noise eiv_box_loc and eiv_box (rounds of:
  calibration positions | environment under the box likelihood and the N(reading, sd^2) prior, then environment |
  positions with the positions' posterior sd added to the range uncertainty). `--max-pairs` (debug).
- `geo_classical_env.py --box prm.json`: <variant>_box for every variant run, started from the least-squares
  calibration: `--box-iters` (2) rounds of (each sensor's position = its box posterior mean given the calibration
  points; the environment's box posterior given the sensors, when fitted; with GPS noise the calibration
  positions' posterior first, their sd added to the range uncertainty of the sensor and environment steps); targets
  by box localization with the sensors' posterior sd added; a box ranging-floor reference line.

Checks before the full runs:
- Floor (true positions and environment, the 800 transits of 13.30): fitted model 1.135 m (no delta: 1.153; the
  ad-hoc box of 13.30 1.199; least squares 1.384); learned 1.192 (seeds) / 1.108 (ensemble).
- Chirp B2, eval seed 0, all 4800 transits, exact labels, 10 points (`quant_b2c_test.log`): least squares 1.43
  (c error median 1.71 m/s, dz 0.52 m); box_loc 1.24; **box 1.16 (c error 0.67 m/s, dz 0.27 m)**; learned on the
  same eval seed 1.194 (3 seeds averaged) / 1.112 (ensemble). The classical with the right noise model is ahead of
  the single seeds; the ensemble keeps ~4%.
- Chirp B2, 600 transits, GPS 5 m: LS 2.31, EIV 1.72, eiv_box_loc 1.59, **eiv_box 1.56**; the plain box (readings
  taken as exact) 2.97 (over-confident: never use it under GPS noise). Learned on all 4800: 1.67 / 1.61.
- B3-env, 20 deployments (800 transits, own-donor mode), 30 points, exact labels: floor LS 2.81 -> box 2.40; true
  positions + environment fitted 2.82 -> 2.41; positions fitted with the true environment 4.02 -> 3.26 (sensor error
  median 0.98 -> 0.58 m); fully classical 5.47 -> 4.92 (sensor error 2.22 -> 1.84 m, c error 1.9 -> 1.8 m/s: the
  joint scale / geometry fit stays the bottleneck; 5 rounds instead of 2: 4.90). GPS 2 m: true environment EIV 6.28
  -> box EIV 6.06; fully classical EIV 9.81 -> 9.61 (small: position noise dominates).

Launched 24 November 22:06: `scratch/context_diag/queue_quant_classical.sh` (log `queue_quant_classical.log`, per-run
logs `quant_*.log`, per-transit files `output/eval_paper/context_diag/quant/*.npz`), four CPU lanes at nice 10:
chirp B2 (3 eval seeds; drops 0/3/5/7, GPS 5 / 2 m with EIV, 1 and 40 points, drift d3h1 / d10h3), B3 (n 20-50;
GPS 5 / 2 at 20 / 30; 3 / 5 lost at 30), B3-env two lanes (30 and 40 points with the true-positions reference, GPS 5
/ 2 at 30, 3 / 5 lost at 30, 20 and 50 points). Each run also recomputes the least-squares variants (reproduction
check against the earlier files). Then: paired comparisons (`paired_cmp.py --variants box eiv_box ...`) against the
learned per-transit files (fin_b2c_*, and the B3 / B3-env estimator finals when lane 2 ends).

B3 lane-2 interim (24 November 21:43, `pfin_b3_s0_check*.log`, d96 estimator detached, seed 0, check subset): 6.00
m at 30 points, 3.59 at 40 (the old stage finals' s0: 11.97 / 6.32; classical LS 4.67 / 3.49 on the full set).

**Decision (user, 24 November ~22:30): box likelihood excluded.** Reason: it models a processing artifact that no
real system would build (a real system would interpolate the matched-filter peak), so it gives the classical side
an unrealistic advantage. The chirp baselines remain the robust least squares and EIV of the "Strongest classical
baselines" list; rule: any best-baseline number that depended on the box likelihood reverts to its earlier value.
None did: every number in the Current state section and in the tutor document predates it. `queue_quant_classical.sh`
was stopped at ~22:35 before any run finished (no per-transit files written; partial logs `quant_*.log` kept).
The `--box` code in classical_drop_b2.py, geo_classical_env.py and quant_lik.py stays opt-in and unused (default
output unchanged); delete on request. The noise-model numbers above remain as the explanation of open issue 5.


### 13.32 Model-mismatch test: design (proposed 24 November, awaiting the user's go)

Question: in a world neither side was told about, who degrades more, the learned model (trained on the simulator's
prior) or the classical methods (the simulator's own forward model)? Both calibrate on a pass recorded in the
mismatched world, so the test also asks who uses that pass better. Evaluation only: no retraining, no retuning.

Benchmarks: tone B2 (against strong-search MFP) and chirp B2 (against robust LS); pinned layout, the 800 held-out
deployments. Test copies are regenerated with the original seeds, so paths, layouts and nominal environments are
identical to the originals (checked as for the drift copies) and every change in error is caused by the factor.
One factor at a time, two severities, everything else as in the benchmark:

| Factor | At sea | Generator change | Mild / strong | Code |
|---|---|---|---|---|
| F1 rougher channel | sea state, scattering | theta (small-scale surface / bottom variation, intra-paths, fluctuations) | 0.2 / 0.4 (benchmarks 0.1) | none |
| F2 source below the surface | towed or hull-mounted transducer | source depth zs (source height = local depth - zs) | 2 / 5 m (benchmarks 0) | small, opt-in |
| F3 sloping bottom | bathymetry | depth per source-sensor pair = plane seabed at the pair's midpoint, random direction per deployment | 0.5% / 2% grade (about +-2 / +-9 m over the 900 m field) | moderate, opt-in |
| F4 lower SNR | noisier site | snr | 5 / 0 dB (benchmarks 10) | none |
| F5 environment outside the prior | site deeper / warmer than designed for | env ranges | depth 120-150 m / sound speed 1540-1560 m/s (prior 30-120, 1470-1540) | none |

Expected non-effects, reported as checks: F2 on chirp (absorbed by the fitted vertical offset on both sides); F5
sound speed on chirp LS (its scale box covers 1450-1560 m/s). Not included: a sound-speed profile (the image-method
generator is isovelocity; needs a ray tracer such as Bellhop), bottom density (optional, small code), per-sensor
receiver heights (overlaps F3 on chirp), B3 / B3-env.

Methods: learned final models (3 seeds + ensemble) and the gate-closed ablation (does the context absorb the
mismatch?); tone: strong-search MFP (focalization on the 10 calibration points, prior box = the training prior) on
200 deployments per condition (`--every 4`), and MFP with the nominal true environment (forward-model error alone);
chirp: robust LS with the environment fitted, and LS with the nominal true environment. Protocol: 10 calibration
points of another transit, exact labels, eval seed 0. Metrics: MAE all points, median point, transit p90, 90%
coverage (learned); degradation (mismatch - nominal) per method on identical transits; paired learned - classical per
deployment (bootstrap interval, Wilcoxon, Holm). Rules fixed beforehand: all ten conditions per signal reported
whatever they show; severities as above; no tuning of either side on mismatched data; MFP's search box and LS's
settings unchanged.

Cost: generator options (opt-in, defaults checked bit-identical) and a held-out-only generation option (the val /
test sets are scattered over the 4000 ids): about half a day; data 20 copies x 800 deployments, about 1-2 h CPU;
learned evaluation under 2 h GPU (tone after its B2 finals, ~26 November); chirp LS minutes; tone MFP about 1 h
per condition at 40 processes, ~10 h after queue_mfp_strong.sh ends (~25 November afternoon).

**Approved and launched 24 November 22:53** (`scratch/context_diag/queue_mismatch.sh`, log `queue_mismatch.log`, per-step
logs `mismatch_logs/`, outputs `output/eval_paper/context_diag/mismatch/`, data `data/mismatch/<pathD|pathD_chirp>_<tag>`,
processed val + test only, raw position sets removed after the check; summary `mismatch_summary.py`). User decision on
reporting: what goes in the paper is decided after the results (the "all conditions reported" rule above is
withdrawn; if conditions are left out, say which were run). Implementation (all opt-in, defaults unchanged):
- `data/random_position_generator.py`: environment keys `zs` (source depth below the surface; the source height is
  lowered by zs) and `slope` (plane seabed grade, random direction per deployment), both drawn after every other key
  (an absent key consumes no draw, so other environments are unchanged); `random_task.only_sets_file` (a JSON list
  or a splits.json: its val + test sets only).
- `data/acoustic_data_generator.py` `obtain_h`: with `bottom_slope`, each source-sensor pair is a flat waveguide of
  the depth at its horizontal midpoint; the source keeps its depth below the surface, the receiver its height above
  the bottom at the sensor (zero offsets, exact, without the option).
- `data/process_data.py --pools val,test`; `scripts/eval/mfp/b2_mfp.py --save-per-transit`.
- Checks on 6 held-out chirp deployments: paths, layouts and environments identical to the nominal copy; peak range
  against the nominal model: source 5 m deep median -1.64 m (sd 1.67), grade 2% +0.30 (sd 1.68); against the true
  geometry both back to -0.11 +- 1.47 m, as nominal.
- Finding: the generator is not run-to-run deterministic with `channel.nop` > 1 (joblib workers draw their own
  small-scale and noise realizations; paths, layouts and environments are seeded and identical). With `channel.nop=1`
  it is bit-reproducible, so every copy is generated with nop=1 and differs from the nominal copy n0 only by its
  factor (SNR 5 dB vs 10 dB: feature correlation 0.979). The originals (generated before 18 November, nop 4) cannot
  be reproduced bit for bit; n0 is the reference, and the check prints its agreement with the original.

**Chirp results (25 November 04:23; `mismatch_summary.py --signals chirp`).** All 22 copies generated and checked
(paths, layouts, environments identical to n0 and to the originals except the factor; tone copies ~6 min, chirp ~20
min each). MAE [m], 800 deployments, eval seed 0, 10 calibration points; change against n0 on the same deployments
in brackets; classical = robust LS with the environment fitted; floor = LS with the true positions and the NOMINAL
environment (source at the surface, flat bottom):

| Condition | Learned (3 seeds) | Ensemble | Gate closed | 90% cov. | LS | Floor (nominal env) | Learned - LS, paired |
|---|---|---|---|---|---|---|---|
| n0 nominal | 1.19 | 1.11 | 3.13 | 0.95 | 1.42 | 1.39 | -0.23 (99% of deployments) |
| f1a theta 0.2 | 1.31 (+0.11) | 1.22 | 3.20 | 0.94 | 1.42 (0.00) | 1.39 | -0.12 (86%) |
| f1b theta 0.4 | 2.39 (+1.20) | 2.27 | 3.85 | 0.88 | 1.53 (+0.11) | 1.49 | **+0.86** (6%) |
| f2a source 2 m deep | 1.19 (0.00) | 1.11 | 3.12 | 0.95 | 1.41 | 1.59 | -0.22 (99%) |
| f2b source 5 m deep | 1.19 (0.00) | 1.11 | 3.11 | 0.95 | 1.41 | 2.25 | -0.22 (99%) |
| f3a grade 0.5% | 1.23 (+0.04) | 1.15 | 3.17 | 0.94 | 1.46 (+0.03) | 1.42 | -0.23 (99%) |
| f3b grade 2% | 1.68 (+0.49) | 1.62 | 3.55 | 0.77 | 1.93 (+0.50) | 1.83 | -0.24 (97%) |
| f4a SNR 5 dB | 2.94 (+1.75) | 2.50 | 4.37 | 0.60 | 1.42 (0.00) | 1.39 | **+1.52** (1%) |
| f4b SNR 0 dB | 14.90 (+13.7) | 14.62 | 7.55 | 0.16 | 1.43 (0.00) | 1.39 | **+13.5** (0%) |
| f5a depth 120-150 m | 1.99 (+0.80) | 1.86 | 7.88 | 0.81 | 1.55 (+0.13) | 1.50 | **+0.44** (33%) |
| f5b c 1540-1560 m/s | 1.88 (+0.69) | 1.83 | 6.58 | 0.69 | 1.47 (+0.05) | 1.44 | **+0.41** (24%) |

(All paired differences Holm p < 1e-20; ensemble rows in the summary log.) Reading:
- Geometric mismatches both sides absorb or share: source depth (absorbed by the fitted vertical offset on both
  sides; only the nominal-environment floor degrades, 1.39 -> 2.25 m) and seabed slope (both +0.5 m at 2%): the
  learned model keeps its full margin.
- Signal-statistics shifts break the learned model, not LS: SNR 5 / 0 dB. Diagnosis (`mismatch_spread_swap.py`):
  lower SNR moves ONLY the delay-spread feature (mean 0.19 -> 0.31 -> 0.50, 2.5 / 6.5 training sd; ranges and
  amplitude unchanged); with the nominal delay spread swapped back on the same transits the learned model gets 1.20 /
  1.21 m (n0 1.19). The feature carries almost no information in distribution (+2-5% when shuffled, 13.30) but drives
  the network off its training range. LS uses only the peak ranges, which the matched filter keeps intact at 0 dB.
  The gate-closed ablation degrades less (7.55 m at 0 dB): the context path amplifies the shift.
- Strong roughness (theta 0.4): 7% of peak ranges move by one cell or more (6.2% by exactly one 4.99 m cell, 0.6% by
  > 10 m); swapping the auxiliary features back does not help (2.64 m): the learned model is tuned to the clean
  quantized range error, Huber LS tolerates cell jumps. theta 0.2 (half the step): learned still ahead.
- Environment outside the training prior (depth 120-150 m, c 1540-1560 m/s): learned +0.7-0.8 m, LS +0.05-0.13 (its
  search box covers them): the learned model does not extrapolate; the ablation collapses (6.6-7.9 m).
- Coverage falls whenever the learned model degrades (0.60 / 0.16 at SNR 5 / 0 dB, 0.69-0.81 outside the prior).
Remedies that would need retraining (not run): SNR randomization in training or dropping the delay-spread feature;
a wider environment prior; roughness randomization.

**Why the learned chirp model fails at 0 dB (25 November, `mismatch_spread_dose.py`).** The delay spread is the
energy-weighted RMS delay over the whole 601-tap record (`process_data.delay_features`), so the noise floor, spread over
all taps, inflates it: 0.19 km at 10 dB, 0.31 at 5 dB, 0.50 at 0 dB; the peak ranges survive (pulse-compression gain).
Every benchmark was generated at 10 dB, so in training the spread stays within 0.15-0.22 km (p5-p95) and carries a weak
range cue (corr with source-sensor range -0.28: 0.21 km near, 0.17 km beyond 400 m). Dose response on the nominal copy
(3 seeds; constant added to the spread; MAE m, mean radial bias of the estimates from the array centroid in brackets):

| Added | targets only | context only | both |
|---|---|---|---|
| 0 | 1.19 (-0.01) | | |
| +0.05 | 1.24 (+0.08) | 1.39 (-0.17) | 1.39 (-0.07) |
| +0.10 | 1.39 (+0.28) | 2.00 (+0.72) | 2.14 (+1.08) |
| +0.20 | 2.45 (+0.95) | 5.74 (+5.28) | 7.26 (+6.80) |
| +0.31 (= the 0 dB shift) | 5.28 (+1.87) | 10.80 (+10.63) | 14.87 (+14.41) |

On the 0 dB copy, the nominal spread restored in: nothing 14.90 (+14.41), targets 10.87 (+10.70), context 5.27 (+1.57),
both 1.21 (+0.02). So the spread shift alone reproduces the whole failure, and most of it goes through the calibration
context: the error is almost entirely an outward radial bias, consistent with the model reading the shifted calibration
pass as a different environment (a wrong range scale) and displacing every target; the gate-closed ablation, with no
context path, degrades less (7.55 m). Fixes (retraining, not run): SNR randomization in training, or dropping the
feature (worth 2-5% in distribution); evaluation-only option (not run): clip the input to its training range.

**Decision (user, 25 November): the SNR factor (F4) is set aside.** The generator's SNR is fixed at 10 dB by design for
every benchmark and no data will be regenerated for it; F4 is left out of the mismatch analysis (`mismatch_summary.py`
skips f4a / f4b by default, `--skip` to change). Note for the paper's limitations: training never varies the acoustic
SNR (the "U(0, 5)" in the recipe is metres of GPS error on the calibration labels), so the learned chirp model is
fragile to SNR changes through the delay-spread feature (diagnosis above). The F4 copies and the queued tone F4 runs are
kept (the queue is not edited mid-run).

**Front-end Fourier cells queued (25 November 09:25, agreed with the user):** `scratch/acoustic/run_frontend_fourier.sh`
(log `run_frontend_fourier.log`) starts when `queue_mismatch.sh` ends: B1 no-context regressor, settings of `raw`
(3.01 m), two cells in parallel: `fourier_cent` (Fourier code, centroid frame, rotations: the code alone, against 3.01)
and `raw_abs` (raw coordinates, absolute frame, translations: the frame alone, against `tone_npos` 3.92, tone
features). Rule fixed beforehand: the Fourier code helps only if `fourier_cent` beats 3.01 m by more than 0.1 m. The
October feature cache is gone; re-extracted first (~10 GB, scratchpad). About 3 h of GPU beside the finals.
*Moved forward 25 Nov 11:26 (user):* `fourier_cent` starts now beside the two finals (the cell that could change the
models); `raw_abs` (attribution only) keeps the original gate, so only one extra GPU job runs at a time. A positive
`fourier_cent` would only justify a ctxreg test (ctxreg has no Fourier option yet), not a retraining by itself.
*Result (25 Nov 13:23, `train_raw_fourier_cent.log`): the Fourier code does NOT help by the fixed rule.* All held-out
MAE 2.98 m vs `raw` 3.01 / 3.01 (2 seeds): -0.03 m, below the 0.1 m threshold. Interpolation 2.26 vs 2.35,
extrapolation 3.70 vs 3.68, 90th percentile 6.7 vs 6.6-6.7, within 5 m 0.861 vs 0.860; median point 1.07 vs 1.21 (the
only clear difference, a secondary metric). Wrong positions unchanged (2 / 5 m: 4.62 / 8.93 vs 4.56 / 8.81). Lost
sensors without dropout training are much better (3 / 5 / 7 lost: 5.77 / 13.8 / 69.3 vs 14.1 / 28.5 / 89.7 for
`raw_s1`, one seed each, untrained-for robustness), but the finals train with sensor dropout 0.3, so this says nothing
about them without a dropout-trained pair. Decision: raw centroid-relative tokens kept; no ctxreg test, finals
unchanged. `raw_abs` still runs after the mismatch queue (attribution only).
*`raw_abs` result (25 Nov 20:52, `train_raw_raw_abs.log`):* 3.57 m (interp 2.78, extrap 4.37, median point 1.61).
Complete 2 x 2 inside the new set encoder (B1 no-context regressor; the Fourier + absolute cell is `tone_npos` with
tone features, which cost ~0.04 m: tone 3.05 vs raw 3.01 in the centroid frame):

| New encoder | centroid frame + rotations | absolute frame + translations |
|---|---|---|
| raw coordinates | 3.01 (`raw`) | 3.57 (`raw_abs`) |
| Fourier code | 2.98 (`fourier_cent`) | 3.92 (`tone_npos`) |

Frame + augmentation is the factor (-0.56 m with raw, -0.94 with Fourier; almost all of it in extrapolation:
4.37 -> 3.68, 5.44 -> 3.70); the code matters only in the absolute frame (Fourier +0.35 there) and not at all in the
centroid frame. With the encoder rows (AOR encoder 23.16 / 13.28; new encoder with the five AOR choices 12.75 / 7.78;
new encoder 3.92 / 3.01) the attribution is: encoder architecture first, frame + augmentation second, position code
nothing once centroid-relative. Lost sensors (no dropout training) for `raw_abs`: 5.59 / 12.3 / 57.1 at 3 / 5 / 7, as
good as `fourier_cent`, so `raw_s1`'s poor 14.1 / 28.5 is that run's untrained-for behaviour, not a Fourier effect.

**25 November, ~09:55: chirp same-transit fallback with the finals and an early look at the tone B2 finals**
(`queue_chirp_st_and_tone_peek.sh`).
- Chirp B2 same-transit fallback (`fin_b2c_st_n{1,10,30}`, 3 seeds x 3 eval seeds; MAE on the points after the n own
  fixes): learned 1.67 / 1.27 / 1.44 m at n = 1 / 10 / 30, gate closed 3.17 / 3.55 / 4.40; classical (layout given,
  13.24) 1.72 / 1.52 / 1.73. 90% coverage 0.94-0.97.
- Tone B2 finals, 3 model seeds (the queue's own suite runs after the bound), 10 points, eval seed 0 (`peek_b2_ln*`):
  exact labels 1.54 (3 seeds averaged) / 1.37 (ensemble), GPS 2 m 1.63 / 1.48, 5 m 2.00 / 1.88; 90% coverage 0.96 /
  0.94 / 0.82. Strong-search MFP on the same 800 deployments: 1.43 / 3.19 / 5.74. So with exact labels single seeds
  are 8% behind MFP and the ensemble 4% ahead; under GPS noise the learned model is 2x (2 m) and 3x (5 m) better. (The
  earlier single 160k run without label noise had 1.48 m; the label-noise cost is not isolated, open issue 4.)

**25 November 19:10: tone half of the mismatch test** (`mismatch_summary.py --signals tone`; learned = the 3 tone B2
finals, eval seed 0, 10 points, all 50 points, 800 deployments; MFP strong search on 200 deployments, every 4th; paired
tests on those 200). SNR conditions f4a/f4b ran (MFP 1.88 / 2.90) but are left out, as decided for chirp.

| Condition | Learned (3 seeds) | Ensemble | Gate closed | 90% cov | MFP fitted | MFP nominal true env | Paired learned - MFP (deployments learned better) |
|---|---|---|---|---|---|---|---|
| n0 nominal | 1.54 | 1.37 | 3.82 | 0.96 | 1.47 | 1.12 | +0.10 [-0.13, +0.28] (19%); ensemble -0.07 (36%) |
| f1a theta 0.2 | 22.8 | 22.3 | 17.6 | 0.74 | 3.41 | 3.08 | +19.9 (0%) |
| f1b theta 0.4 | 230 | 228 | 231 | 0.44 | 31.6 | 33.5 | +196 (0%) |
| f2a source 2 m | 1.66 | 1.50 | 4.05 | 0.96 | 1.46 | 11.4 | +0.22 (18%) |
| f2b source 5 m | 2.82 | 2.47 | 4.59 | 0.94 | 4.19 | 32.4 | -1.70 [-4.04, -0.15] (28%); ensemble p 0.79 |
| f3a grade 0.5% | 5.38 | 5.33 | 6.61 | 0.23 | 5.86 | 5.38 | -0.57 (64%) |
| f3b grade 2% | 21.0 | 21.0 | 21.0 | 0.02 | 23.0 | 22.7 | -2.46 (70%) |
| f5a depth 120-150 m | 44.0 | 43.7 | 17.1 | 0.36 | 191.6 | - | -149 (92%), MFP box artifact |
| f5b c 1540-1560 | 1.67 | 1.51 | 5.69 | 0.93 | 4.31 | - | -2.64 (82%), MFP box artifact |

Reading:
- Nominal: tie in the mean, but per deployment MFP is better on 81% (seed mean) / 64% (ensemble); the means level
  only because MFP fails worse on a few deployments.
- theta: the tone models trained on theta 0.1 alone break at 0.2 (15x, MFP 2.3x) and are useless at 0.4 (MFP also
  breaks, 31.6). Not a pipeline bug: n0 reproduces the finals (1.54), theta is not a model input (donor grouping
  only), and the tone marginals are identical (log amplitude mean / sd / p1-p99, point-to-point amplitude and phase
  changes, amplitude-range correlation: n0 vs f1a equal to 0.01). The same mechanism as 13.17 (B1+B2 generalist on
  B1's theta 0.2 half: 30 m, specialists trained on 0.1 + 0.2: 4.4 m): theta scales the scattered-path amplitude and
  the intra-path count, which changes the feature-to-position relation, not the marginals; the context makes it
  worse (gate closed 17.6 vs 22.8: theta 0.2 calibration is read as a wrong environment inside the prior). Chirp
  delay features barely move at 0.2 (1.31). Remedy known: theta in the training prior.
- Source depth: fitting absorbs 2 m for MFP (1.46) and the learned model (1.66); at 5 m both degrade, MFP more in
  the mean (heavy tail), learned better on only 28% of deployments.
- Slope: both collapse together (0.5%: 5.4 vs 5.9; 2%: 21 vs 23); learned slightly better per deployment but its
  coverage collapses (0.23 / 0.02: confidently wrong). The tone field is far more slope-sensitive than chirp (1.23 /
  1.68).
- Outside the prior: the MFP search box is the B2 prior (b2_focal.py LO/HI: h0 <= 120, c <= 1540), so f5 MFP cannot
  reach the truth (191.6 / 4.31): a box artifact, not reportable as a learned win. A practitioner would centre the
  box on the measured depth (echo sounder) and sound speed (CTD); a widened-box MFP for f5a / f5b is proposed, not
  run. The learned model extrapolates in c (1.67, +0.13) but not in depth (44.0; gate closed 17.1).
- *Widened-box MFP launched 25 Nov 21:06 (user-approved)*: `scratch/context_diag/queue_mfp_wide.sh`, `b2_focal.py --box`
  (new opt-in option; default = B2's prior, unchanged): f5a h0 30-150 m, f5b c 1470-1560 m/s (the union of the prior
  and the condition's range), otherwise the queue_mismatch settings; outputs `mfp_focal_f5{a,b}_wide.npz`, summary
  `mismatch_summary.py --mfp-alt f5a=f5a_wide f5b=f5b_wide` -> `mismatch_summary_tone_wide.log`. About 2 h of CPU.
- *Widened-box MFP result (25 Nov 23:03, `mismatch_summary_tone_wide.log`):* f5a (h0 searched 30-150) **0.63 m**
  (median |h0 error| 0.89 m; deeper water is easier for MFP than nominal 1.47), f5b (c searched 1470-1560) **1.48 m**
  (= nominal). Paired learned - MFP: f5a +42.2 m [+35.1, +49.7], learned better on 0% of 200 deployments; f5b +0.19 m
  [-0.12, +0.37] (ensemble +0.04), level in the mean, MFP better on 88% (ensemble 79%) of deployments. So the clipped-
  box "learned wins" on f5 vanish: outside the prior the learned tone model ties in sound speed (it extrapolates, +0.13)
  and fails in depth, while MFP recovers fully once its box covers the truth (an operator's measured depth / sound
  speed). Tone mismatch overall: MFP >> learned under roughness (theta 0.2 / 0.4) and out-of-prior depth; level at
  nominal, source 2 m and out-of-prior sound speed; learned ahead in the mean only at source 5 m (heavy MFP tail,
  learned better on 28% of deployments) and under slope (both collapse; learned coverage 0.23 / 0.02).

**25 November 23:19: final queues split (user-approved).** The two serial queues were stopped between runs' bookkeeping
(the running trainings, B1+B2 s1 and B3 s1, continue; the new scripts wait for their PIDs) and replaced by
`queue_final_b3_rest.sh` (B3-env suite + paired NOW, in parallel with B3 s2-4 training, then the B3 suite + paired;
paired output split into `pfin_paired_{b3e,b3}.log`, concatenated into `pfin_paired.log` at the end) and
`queue_final_tone_rest.sh` (lane T: B1+B2 s2, ablation x3, bound x2, suite; lane B1: the B1 finals, started when
the B3 lane ends, about a day earlier than in the serial queue). Commands copied unchanged (diffed against the
originals); logs appended to `queue_final_b3_pilot.log` / `queue_final_tone.log` with the same markers.

**26 November 03:51: B3-env finals done** (5 seeds of the transplanted d96 estimator; `pfin_b3e_*`, paired in
`scratch/context_diag/pfin_paired_b3e.log`, lost-sensor pairs (run afterwards on the CPU, classical files already existed,
same lost sensors) in `pfin_paired_b3e_drop.log`). Mean MAE, 5-seed mean (sd) / 5-seed ensemble vs classical (LS / EIV);
the paired diff is learned - classical (deployment bootstrap), plus the share of deployments where learned is better:

| condition | learned | ensemble | old stage | classical LS | EIV | paired (single) | deployments |
|---|---|---|---|---|---|---|---|
| n20 exact | 23.57 (0.24) | 22.74 | 49.4 | 25.43 | - | -1.86 [-2.92, -0.86] | 63% |
| n30 exact | 6.50 (0.19) | 6.10 | 16.1 | 6.56 | - | -0.06 [-0.37, +0.27] | 62% |
| n40 exact | 4.39 (0.21) | 4.07 | 10.5 | 4.29 | - | +0.10 [-0.05, +0.27] | 51% |
| n50 exact | 3.93 (0.23) | 3.60 | 9.8 | 3.69 | - | +0.24 [+0.15, +0.34] | 36% |
| n30 GPS 2 m | 8.77 (0.14) | 8.44 | 16.8 | 13.19 | 11.22 | -2.45 [-2.95, -1.98] vs EIV | - |
| n30 GPS 5 m | 13.04 (0.12) | 12.70 | 21.7 | 27.41 | 21.28 | -8.25 [-9.19, -7.36] vs EIV | - |
| n20 GPS 5 m | 50.05 (0.33) | 49.20 | 67.9 | 90.93 | 86.12 | -36.1 vs EIV | - |
| n30, 3 lost | 7.93 (0.20) | 7.48 | 18.5 | 8.11 | - | -0.18 [-0.57, +0.22] | (53% transits) |
| n30, 5 lost | 11.06 (0.40) | 10.44 | 23.2 | 10.87 | - | +0.19 [-0.23, +0.68] | (53% transits) |

Reading: it matches the s0 transplant (6.55 / 4.28 / 13.0). With exact labels the learned model and least squares are
level in the mean at 30-40 points, and classical is slightly ahead at 50 (+0.24). On the typical deployment the learned
model is ahead at 20-30 points: 62% of deployments at n30, transit median 3.75 vs 3.98, p90 7.6 vs 9.8. So its mean is
held up by a heavier extreme tail. The ensemble is ahead in the mean at 30-40 (-0.46 / -0.22) and level at 50. Under GPS noise
the learned model is clearly ahead of the EIV. With lost sensors it is level with classical. Seed sd is about 0.2 m. The old stage is 2-2.5x worse everywhere.
The Wilcoxon p is two-sided and tiny everywhere (4000 deployments), so read the direction from the bootstrap interval and the
deployment share, not from p. Controls (400 deployments): calibration 30 points 6.0 m all50; empty / permuted-y / foreign
context 540-750 m, so the context is used. Geometry (sensor-position error, n30 / 40 / 50): median 1.6 / 1.06 / 0.87 m,
90% interval coverage 0.93-0.95 (slightly over-covering), consistent across seeds.

**26 November 09:40: 320k-step budget check queued (user-approved; context model only).** Why: every final run
flattens at the end because the cosine schedule reaches zero, so the curves cannot show convergence. Every
doubling tested so far has helped: tone B2 2.57 M 80k -> 160k gave 1.98 -> 1.48 m, the chirp B2 ablation went 4.2 -> 3.13,
the B3-env bound 3.44 -> 3.16. The gate-closed ablations gain only 0.6-1.5% in their last 10% of epochs, against 3-5% for
the context models, so any remaining undertraining mostly hurts the context models.
`scratch/context_diag/queue_check320.sh` (log `queue_check320.log`) waits for both final queues' DONE markers (it does
not start, exit 1, if they end without them). Then two lanes side by side: lane A B3-env lr 3e-4, then tone B2 lr 3e-4; lane B
the same at lr 6e-4 (never tried above 3e-4 on this recipe). Seed 0, the final recipes with the epochs doubled (tone B2
800, B3-env 48), warm-up unchanged in steps, the same B3-env warm start and frozen pilot estimator. Runs
`PD_B_lean_win_d192_l6_f2_r320k{,_lr6e4}_ln5`, `B3E_small_win_pilot96_warm_r320k{,_lr6e4}_ln5_det`. Composed
configs diffed against the 160k finals' saved configs: only the name, the epochs and the lr differ; there are also 3 null keys added to
the schema after B3-env s0. About 17-18 h of training, then evaluation only against the 160k s0 in the same run: tone B2 `chk320_b2_*`
n10 / n1 / n40 / GPS 5 m / 5 lost; B3-env `chk320_b3e_*` n20-50 and n30 GPS 5 m, plus paired vs LS / EIV
(`chk320_paired_b3e.log`). Reading rule (proposed): the result goes in the paper as a training-budget check. Retraining the
finals is worth discussing only if the gain at the main condition (tone n10, B3-env n30) is >= 10% and well
outside the seed spread (test sd: tone B2 about 0.03 m, B3-env about 0.2 m).

**26 November 11:40: B1 finals two at a time (user-approved).** `queue_final_tone_rest.sh`'s lane B1 (still waiting,
nothing started) and its parent were stopped; lane T (B1+B2, PID 894298) continues. It writes to the same log
(O_APPEND checked). `queue_final_tone_rest_b1.sh` (B1 commands copied by line range, diffed identical): two streams
take the six B1 trainings (lean s0-2, then ablation s0-2) from one shared list (flock counter
`scratch/context_diag/b1_pool.cnt`). Stream A starts when the B3 lane ends (the original condition), stream B when lane T ends,
so there are never more than two GPU jobs. Then the B1 suite, unchanged. It prints `=== FINAL TONE DONE` (queue_check320.sh's
trigger) only when B1 and lane T are both done, and exits without it if lane T dies without its marker. Expected: B1 finals about
08:00 on 27 Nov (was the afternoon), then the 320k checks, results about 04:00-05:00 on 28 Nov.

**26 November 17:07: full-set tone learned-vs-MFP paired test (user-approved).** `scratch/context_diag/queue_mfp_full_paired.sh`
re-scores the existing strong-search MFP fits on all 800 deployments (`mfps_{b2,b1b2}{,_ln2,_ln5}.npz`, queue_mfp_strong.sh; no new fits)
with `b2_mfp.py --save-per-transit` (the scoring runs on the GPU, about 15 min each beside the trainings; each log also shows the earlier score as a check).
Then `mfp_full_paired.py` pairs them with the finals' per_transit (fin_b2_n10 / _ln2 / _ln5; B1+B2 once its finals
are in). Pairing is per deployment: both sides use 10 calibration points of another transit, but not the same donor
or noise draw. Learned = 3 seeds averaged and the ensemble, eval seeds 0-2, with an eval-seed-0 check. Bootstrap interval,
Wilcoxon + Holm, deployment win share, median / p90. Logs `mfp_full_paired_{b2,b12}.log`.
- *Tone B2 result (18:01, `mfp_full_paired_b2.log`; rescored MFP = earlier scores exactly: 1.43 / 3.19 / 5.74).* Per deployment, 800 deployments,
  learned (3 seeds averaged / ensemble) vs MFP:

  | labels | learned | ensemble | MFP | diff (3 seeds averaged) | deployments learned better | diff (ensemble) | median per dep. L / ens / MFP | p90 L / ens / MFP |
  |---|---|---|---|---|---|---|---|---|
  | exact | 1.54 | 1.38 | 1.43 | +0.11 [+0.03, +0.17] | 25% | -0.05 [-0.13, +0.02] (40%) | 1.30 / 1.15 / 1.11 | 2.04 / 1.89 / 2.30 |
  | GPS 2 m | 1.63 | 1.49 | 3.19 | -1.56 [-1.73, -1.39] | 84% | -1.70 (90%) | 1.40 / 1.27 / 2.41 | 2.13 / 1.99 / 5.71 |
  | GPS 5 m | 2.01 | 1.89 | 5.74 | -3.73 [-4.07, -3.44] | 93% | -3.85 (94%) | 1.81 / 1.70 / 4.39 | 2.52 / 2.39 / 10.33 |

  Eval seed 0 alone gives the same numbers within 0.01. Reading: with exact labels MFP is ahead of the 3-seed average (+0.11 m, better on
  75% of deployments, median 1.11 vs 1.30). The ensemble is level in the mean. The learned model has the lighter tail (p90 2.04 vs 2.30).
  This matches the 200-deployment mismatch n0 row (+0.10, 19%). With GPS-noisy calibration positions the learned model is 2x / 3x better
  and wins on 84-94% of deployments. Caveat: this MFP treats the noisy calibration positions as exact (no errors-in-variables fit, unlike the
  chirp EIV baseline), so a reviewer may ask for an EIV-style MFP.

**26 November 18:53: B3 finals done** (5 seeds of the d96 transplant; `pfin_b3_*`, paired `pfin_paired_b3.log`;
lost-sensor pairs run afterwards on the CPU, `pfin_paired_b3_drop.log`). Classical = least squares with the known
environment (`true_env`) / EIV. The paired diff is learned - classical per deployment (bootstrap); "deployments" = share of
deployments where learned is better (computed separately from the per_transit files):

| condition | learned (sd) | ensemble | old stage | LS | EIV | paired (5-seed average) | deployments | ensemble diff |
|---|---|---|---|---|---|---|---|---|
| n20 exact | 27.55 (0.59) | 26.76 | 36.0 | 18.18 | - | +9.37 [+7.96, +10.79] | 48% | +8.59 |
| n30 exact | 5.86 (0.15) | 5.61 | 9.37 | 4.67 | - | +1.18 [+0.62, +1.75] | 76% | +0.93 |
| n40 exact | 3.48 (0.09) | 3.32 | 5.46 | 3.49 | - | -0.01 [-0.21, +0.21] | 81% | -0.17 |
| n50 exact | 3.05 (0.08) | 2.90 | 5.08 | 3.21 | - | -0.16 [-0.23, -0.05] | 80% | -0.31 |
| n30 GPS 2 m | 7.55 (0.13) | 7.32 | 10.45 | 9.23 | 8.58 | -1.03 [-1.77, -0.32] vs EIV | - | -1.26 |
| n30 GPS 5 m | 11.83 (0.17) | 11.56 | 15.55 | 22.19 | 18.80 | -6.97 [-8.29, -5.65] vs EIV | - | -7.25 |
| n20 GPS 5 m | 51.94 (0.64) | 50.97 | 56.4 | 78.58 | 74.31 | -22.4 vs EIV | - | -23.3 |
| n30, 3 lost | 7.12 (0.21) | 6.82 | 11.26 | 5.90 | - | +1.22 [+0.63, +1.82] | (71% transits) | +0.92 |
| n30, 5 lost | 9.96 (0.37) | 9.48 | 14.75 | 7.80 | - | +2.16 [+1.45, +2.88] | (65% transits) | +1.68 |

Reading: on B3 the learned model is better on the typical deployment at 30-50 points: 76-81% of deployments, transit
median 2.75 vs 3.10 m at n30, p90 5.6 vs 6.2. But it has about 3x more failed calibrations: deployments with a mean above 20 m are
4.8% vs 1.4% at n30, 35% vs 16% at n20. So the mean favours LS at 20-30 points: at n30 the worst 1% of deployments carry
+0.89 of the +1.18 m gap, and the gap is +0.30 without them. It is level at 40 and the learned model is ahead at 50 (-0.16). With lost sensors the
pattern is the same: classical ahead in the mean, learned closer on most transits. Under GPS noise the learned model is ahead of EIV
(-1.0 / -7.0 m at n30). The old stage is 1.5-1.7x worse everywhere. Seed sd 0.1-0.6 m. Geometry: sensor-position error median
0.47 / 0.35 / 0.30 m at n30 / 40 / 50 (mean 3.6 / 1.4 / 0.9, the tail again), 90% coverage 0.93-0.95. Controls: empty / permuted /
foreign context 520-740 m, so the context is used. B3 vs B3-env: both have the heavier learned tail. On B3-env, where LS must also fit the environment, the
learned model's typical-deployment advantage offsets that tail (level in the mean at n30). On B3, where LS is given the
exact environment, it does not.

**B3 failure diagnostic (26 Nov 20:40, user-approved, CPU, evaluation only).** What are the learned model's failed
calibrations on B3? Same transits and donors as the finals (eval seed 0, exact labels). Scripts:
`scratch/context_diag/b3_fail_geo.py` (the learned geometry stage's sensor estimates on those transits, 5 seeds) and
`b3_fail_diag.py` (log `faildiag.log`, per-n arrays in `output/eval_paper/context_diag/fail_diag/`). The LS sensor estimates
come from a re-run of `geo_classical_env.py` with `--save`; it now also saves `true_env_n<n>_G` (one added line), and its
MAE equals `classical_b3_eiv` exactly. Failure = transit MAE > 20 m. Range noise at the true layout: median 1.25 m.

| | n20 | n30 | n40 |
|---|---|---|---|
| failed transits, learned (5 seeds) / LS | 12.0% / 6.6% | 1.7% / 0.8% | 0.3% / 0.2% |
| failing transits that fail in all 5 seeds | 74% | 58% | 48% |
| learned failures with a failed geometry (a sensor > 10 m off) | 100% (median 10 of 10 sensors) | 98% (10 of 10) | 95% (9) |
| failed sensors sitting at their mirror image across the calibration line: learned / LS | 8% / 42% | 11% / 23% | 14% / 15% |
| failure rate, straightest 20% of calibration tracks: learned / LS | 53% / 24% | 7.8% / 2.7% | 1.5% / 0.8% |
| failure rate, the other 80%: learned / LS | 0.7-3.5% / 1.1-3.4% | 0.1-0.2% / 0.1-0.6% | 0.0-0.1% / 0.0-0.2% |
| mean gap learned - LS, all / transits where neither fails | +9.37 / -0.48 | +1.18 / -0.42 | -0.01 / -0.33 |
| AUC of the calibration residual for failure: learned / LS | 0.97 / 0.45 | 0.96 / 0.44 | 0.92 / 0.37 |
| what-if fallback, test pool: learned / LS / learned with LS fallback | 25.70 / 18.06 / 16.68 | 5.53 / 4.66 / 3.75 | 3.50 / 3.44 / 3.05 |
| share falling back / failed transits with the fallback | 14.3% / 5.1% | 3.1% / 0.3% | 3.1% / 0.1% |

Reading:
- The failures are deterministic: the same transits fail in most seeds.
- They are the nearly straight calibration tracks. Calibration-track straightness (minor / major sd of the calibration
  points) separates them almost perfectly (AUC 0.95 inverted); so does the number of sensors in a mirror ambiguity (AUC 0.90).
  LS also fails more there, but about half as often. Distance to the array and target extrapolation barely matter (AUC 0.53-0.58).
- The learned geometry stage then fails wholesale: all sensors are off, not a mirror flip of one sensor, unlike LS.
- Because of that, its failures are visible at deployment time. Calibration residual = largest per-sensor median
  |measured peak range - slant range from the estimated sensors| over the calibration points, with the known
  environment: failed 54 m vs good 1.54 m at n30. LS failures are not visible this way (they fit the ranges).
- What-if: when the learned residual exceeds tau (chosen on val, reported on test, about 7.8 m at n30), fall back to the LS
  calibration. Learned with that fallback is 3.75 m vs LS 4.66 at n30, better on 85% of test deployments, with 3% of
  transits falling back. This is a classical + learned hybrid: whether it enters the paper is the user's decision. The
  residual uses the known environment (fair on B3, where LS has it too); B3-env would need the environment estimate.
- On the transits where neither method fails, the learned model is ahead (-0.42 m at n30).

**B1+B2 finals (26 Nov 21:12, tone, 3 seeds context / 3 ablation / 2 bound, 160k steps, logs `scratch/context_diag/fin_b12_*.log`).**
Mean error in m over the 4000 B1+B2 deployments; seed sd in brackets. The references are the earlier models small80 / C80
(one seed each, same transits).

| condition | learned (sd) | ensemble | gate closed (sd) | true-env bound (sd) | C80 | small80 |
|---|---|---|---|---|---|---|
| n10 | 2.59 (0.07) | 2.32 | 6.14 (0.37) | 2.50 (0.19), ens 2.32 | 2.79 | 3.41 |
| n1 | 3.64 (0.05) | 3.16 | - | - | 4.06 | 5.12 |
| n40 | 2.36 (0.06) | 2.14 | - | - | 2.53 | 3.05 |
| n10 GPS 2 m | 2.66 (0.07) | 2.40 | - | - | 2.88 | 3.48 |
| n10 GPS 5 m | 2.97 (0.06) | 2.73 | - | - | 3.27 | 3.83 |
| n10 random window | 2.66 (0.06) | - | - | - | 2.90 | 3.52 |
| n10, 3 lost | 3.96 (0.13) | - | 9.57 (0.56) | 3.88 (0.18) | 4.28 | 5.23 |
| n10, 5 lost | 7.80 (0.28) | - | 19.42 (1.33) | 7.94 (0.02) | 8.33 | 10.43 |
| n10, 7 lost | 45.8 (1.2) | - | 90.3 (3.5) | 49.2 (1.4) | 47.2 | 55.4 |
| B2 subset, n10 | 1.52 (0.04) | 1.34 | 4.24 (0.25) | - | - | - |
| B1 subset, n10, theta 0.1 | 2.33 | - | 5.83 | - | - | - |

- Deployment intervals at n10: learned 2.59 [2.49, 2.70], gate closed 6.14 [6.00, 6.28], bound 2.50 [2.35, 2.67].
  The val pool is about 0.6 m harder than test for every model.
- Share of the room taken: (6.14 - 2.59) / (6.14 - 2.50) = 97%. The context model is at the true-environment bound
  within seed noise, and the ensembles are equal (2.32 / 2.32). With lost sensors it is level with the bound too.
- Against C80 it is 7% better at n10 and 3-10% better elsewhere (least with 7 lost sensors); against small80, 24% at n10.
- On the B2 subset the pooled model equals the B2 specialist (1.52 vs 1.54; ensembles 1.34 vs 1.38): pooling costs nothing.
- The B1 subset data (pfn10kd) also holds theta 0.2 transits. The models never saw them: learned 25.5, gate closed 21.7 m,
  the known tone-mismatch collapse (13.32). The table row is theta 0.1 only.
- Same-transit fallback (st): n1 3.61, n10 2.57, n30 2.35 m (after-context 3.70), gate closed 6.1.
- Controls (3 seeds): own calibration 2.40-2.57; empty context 10.9-11.7; permuted labels 10.3-11.8; foreign
  deployment 173-209 m. A 10 m label shift moves the predictions by 1.9 m (0.19 of the shift).
- Full-set MFP paired, on MFP's 800 deployments (`mfp_full_paired_b12.log`), learned - MFP per deployment:
  - exact labels: seed average +0.17 [+0.04, +0.29] (learned better on 21% of deployments; median 1.85 vs 1.48, p90 3.96
    vs 4.41); ensemble level, -0.10 [-0.23, +0.03] (35%).
  - GPS 2 m: -1.14 [-1.33, -0.95] (72%; ensemble -1.40, 83%).
  - GPS 5 m: -3.09 [-3.42, -2.77] (85%; ensemble -3.33, 89%).
  The pattern is the same as on tone B2: MFP slightly ahead at exact labels on the typical deployment (the learned model
  has the lighter tail), and the learned model clearly ahead under GPS noise. The same caveat applies: MFP takes the
  noisy positions as exact.

**Straight calibration tracks across benchmarks, and a fully learned remedy (26 Nov 21:30-22:00, user request, CPU,
evaluation only).** Scripts: `scratch/context_diag/straight_across.py` (logs `straight_{b2,b12,b2c,b3,b3e}.log`) and
`b3_extend_rule.py` (logs `extend_{b3,b3e}.log`). Straightness = minor / major sd of the donor's first n points;
Q1 = the straightest 20% of calibration tracks.

- **Where it appears.** Only where the context has to give the sensor positions (B3, B3-env). On tone B2, tone B1+B2
  and chirp B2 (positions known, the context gives the environment) there is no link for any model (context, gate
  closed, C80, PFN, small80, chirp LS): failure rates are flat across quintiles, the worst 1% of transits sit in Q1 at
  chance (15-23%), and Spearman correlation is 0.00 +- 0.01. The 10-point tone/chirp calibrations are all nearly
  straight (median 0.010), and that costs nothing there.
- **On B3 / B3-env it affects every method: current, previous stage and classical.** The straightest 20% hold 95-100% of
  the worst 1% of transits for the learned models at n20-30, and 61-98% for LS. n30 failure rate in Q1 / in Q2-Q5:
  - B3: learned 7.8% / 0.1-0.2%; previous stage 19.6% / 0.3-1.3%; LS 2.7% / 0.1-0.6%.
  - B3-env: learned 7.5% / 0.2-0.6%; previous stage 37.4% / 1.7-8.8%; LS (full) 9.6% / 0.3-2.2%.
  So on B3-env the learned model fails less often than LS even on straight tracks. Outside Q1 the learned model leads
  everywhere: B3 n30 mean over Q2-Q5 3.15 vs LS 3.72.
- **Mechanism (B3, `collapse.py` in the scratchpad).** On straight tracks the posterior of each sensor has two modes:
  the true position and its mirror image across the track line. The learned geometry stage has a Gaussian head, so it
  averages them. Failed sensor estimates sit nearest to the foot of the perpendicular on the line (47-60%) or the true
  position (34-46%), rarely at the mirror (6-14%). Median signed position +0.26 / +0.38 / +0.43 at n20 / 30 / 40
  (1 = true side, 0 = on the line).
- **The model knows.** Its predicted sensor sd is a median 160-194 m on failed transits vs 1.3-4.1 m on good ones; as
  a failure flag, AUC 0.96-0.98. Its 90% radius covers 80-91% of the failed sensors. This flag needs neither the
  environment nor the classical method.
- **Fully learned remedy (B3, n30 base):** if the largest predicted sensor sd exceeds 10 m (fixed, not tuned), the
  calibration continues to 50 points on the same donor transit.

  | rule (B3, base 30 points) | learned | LS | mean points | paired learned - LS | deployments |
  |---|---|---|---|---|---|
  | fixed 30 | 5.86 | 4.67 | 30 | +1.18 [+0.62, +1.75] | 76% |
  | fixed 40 | 3.48 | 3.49 | 40 | -0.01 [-0.21, +0.21] | 81% |
  | fixed 50 | 3.05 | 3.21 | 50 | -0.16 [-0.23, -0.05] | 80% |
  | learned own-sd flag / LS straight rule (same share) | 3.17 | 3.73 | 32.5 | -0.56 [-0.69, -0.43] | 88% |
  | straight rule for both | 3.26 | 3.73 | 32.5 | -0.47 [-0.59, -0.34] | 85% |
  | learned own-sd flag / LS covariance (GDOP) flag | 3.17 | 4.08 | 32.5 | -0.91 [-1.34, -0.55] | 85% |

  The flag fires on 12.7% of transits and catches 96% of the 30-point failures. Flagged transits drop from 25.4 to
  4.1 m, with 0.7% still failed. LS's best rule at the same budget is the straight rule (3.73). Its own covariance flag
  catches more LS failures (77% vs 54%) but gives a worse mean (4.08).
- **Same remedy on B3-env** (n30 base, the same fixed 10 m threshold):

  | rule (B3-env, base 30 points) | learned | LS (full) | mean points | paired learned - LS | deployments |
  |---|---|---|---|---|---|
  | fixed 30 | 6.50 | 6.56 | 30 | -0.06 [-0.37, +0.27] | 62% |
  | fixed 40 | 4.39 | 4.29 | 40 | +0.10 [-0.05, +0.26] | 51% |
  | fixed 50 | 3.93 | 3.69 | 50 | +0.24 [+0.16, +0.34] | 36% |
  | learned own-sd flag / LS straight rule (same share) | 4.22 | 4.73 | 33.3 | -0.51 [-0.59, -0.42] | 61% |
  | straight rule for both | 4.34 | 4.73 | 33.3 | -0.39 [-0.48, -0.28] | 59% |

  The flag fires on 16.3% of transits and catches 88% of the failures. Flagged transits drop from 18.9 to 4.9 m, with
  0.9% still failed. The LS covariance-flag row is pending: the B3-env LS re-run with `--save` (`faildiag_ls_b3e.log`)
  ends about 23:00.
- **Other remedies, not tested:**
  - LS fallback on flagged transits (the hybrid what-if above);
  - abstaining on flagged transits;
  - in training: a two-mode (mirror) geometry head, which fixes the cause; a range-consistency loss on the geometry
    stage; more curved calibration windows.

**26 November 22:00: two-candidate geometry test queued (user-approved). The extend-when-flagged rows were also added to
"Current state".**

Idea: on straight calibration tracks the single-Gaussian geometry head averages each sensor with its mirror image (see the
diagnostic above). A two-candidate head keeps both and picks one.

Code. All opt-in; defaults unchanged.
- `pilot_geom.py --mix K`:
  - the first network gives K candidates per sensor (mean, log sd, weight logit);
  - the refinement pass refines every candidate and adds its own logit to the detached input log-weights;
  - every pass is supervised with the mixture NLL;
  - read-out = the highest-weight candidate.
  With `--init` of a single-candidate checkpoint, candidate 0 is the old head and candidate 1 its mirror across the
  canonical x axis, with equal weights.
- `src/models/ctxreg.py`: `spatial.geo_pilot_mix` (config default 1), with the same mixture.
  - The localizer gets the MAP candidate, with the mixture's second moment about it as its variance.
  - `aux_nll` is the mixture NLL.
  - `load_geometry_pilot` checks `mix`.

Checks:
- The finals' B3 s0 geometry is bit-identical after the change (max diff 0 on 512 transits).
- A mix=2 model built from the adopted estimator (mirror candidate, equal weights) reproduces the single-candidate MAP to
  1.2 mm.
- `pilot_geom.py --mix 2` at initialization reproduces the adopted estimator's logged test errors exactly (B3 n30
  2.49 / 5.92 / 8.97). A 200-step training smoke run is fine.
- The composed training config differs from the finals' saved B3 s0 config only in name, `geo_pilot_mix: 2` and the
  estimator path.

Queue `scratch/context_diag/queue_twocand.sh` (log `queue_twocand.log`) starts when the 320k checks print their DONE
marker:
1. Stage 1: 60k synthetic fine-tune steps of the adopted d96 estimator, with the outlier fine-tune's settings (lr 1e-4,
   real training outliers), two ways side by side: `--mix 2` and a control without `--mix` (the same extra steps).
2. Stage 2: the B3 final recipe, seed 0, with each estimator, side by side (`B3_small_win_pilot96{mix2,ctrl}_warm_r160k_ln5_det`).
3. Evaluation only:
   - `pilot_mix_eval.py`: geometry on the finals' B3 and B3-env transits for the adopted / ctrl / mix2 estimators,
     including failures on the straightest 20% and the oracle candidate;
   - the B3 suite at n20-50 (eval seed 0) with the finals' s0 as reference (`twocand_b3_n*`);
   - the geometry sd for the extension rule;
   - paired vs LS (`twocand_paired_b3.log`).

The estimator alone, before the in-domain fine-tune that the final training does, fails on 22.6% of B3 n30 transits;
the finals' geometry fails on 12.0%. So stage 2 is the real test.

Expected timing: B1 finals about 08:00 on 27 November, the 320k checks about 02:00 on 28 November, this queue about
12:00 on 28 November. If it helps, B3 seeds 1-4 and B3-env come next (5 seeds each, not queued).

**27 November 04:06: B1 finals done; 320k checks started 04:10.** B1 (tone, one environment), theta 0.1, 2000
deployments, 3 seeds each (`fin_b1_*`, `fin_b1_intervals.log`):
- Context model 1.83 [1.73, 1.95] vs gate closed 1.85 [1.76, 1.97]; ensembles 1.73 / 1.74. The 80k models gave 2.06 / 2.01.
- 40 points = 10 points. Sensors lost 3 / 5 / 7: 2.69 / 4.88 / 31.8 vs 2.71 / 4.95 / 32.2.
- Controls (`fin_b1_controls.log`, both thetas): calibration, empty, foreign, permuted labels and a 10 m label shift
  give the same error per seed (prediction shift 0.000 of the label shift).
- So B1 stays the negative control: with one environment the context has nothing to give, and the final model is the
  gate-closed model.
- The both-theta means (25.3 / 28.3, seed sd 5-11) are the theta 0.2 collapse of models trained at theta 0.1 only (13.32).

Straight calibration tracks on B1 (`straight_b1.log`, theta 0.1): a weak link (AUC 0.55-0.57; mean 2.05 in the
straightest quintile vs 1.61 in the least straight), but the gate-closed ablation, which never sees the donor, shows the
same pattern. So the link comes from the deployment (deployments with straight transits are harder targets), not from the
calibration. No effect of the context there, as on the other position-known benchmarks.

B3-env extension row, LS covariance flag (the LS re-run with `--save` finished 26 Nov 22:52; `extend_b3e.log`): LS 5.57
with its own GDOP flag vs 4.73 with the straight-track rule. So the straight rule stays LS's best, and the "Current
state" row (learned 4.22 vs LS 4.73, -0.51 [-0.59, -0.42]) is the comparison against LS's best rule.

**27 November 20:15: 320k checks, training-loop validation curves (test evaluation pending).** B3-env trained by 14:30; tone B2 at
epoch 782/800. Validation MAE (the training loop's own validation set, not the test protocol):
- B3-env: 320k lr 3e-4 best 7.88 m at epoch 16/48, last 10.28; lr 6e-4 best 11.00 at epoch 16, last 14.36; the 160k final s0
  reached 4.28 at its last epoch. Mid-run instability while the lr is still high: train MAE climbs back from 42.7 (epoch 20) to
  48.5 (epoch 26) at 3e-4; at 6e-4 spikes to 99.5 / 161.7 (epochs 20-21). The annealing tail does not recover it, and best.pt is
  epoch 16. So on B3-env the longer schedule at the same peak lr hurts; the 160k final looks at or near its best budget.
- Tone B2: 320k lr 3e-4 best 1.282 m (epoch 778), lr 6e-4 1.363, against 1.541 / 1.565 / 1.520 for the 160k finals s0-s2
  (-17% / -12% for seed 0, well outside the 0.045 m seed range). If the test protocol confirms it (chk320_b2_n10), tone passes
  the >= 10% reading rule and retraining the tone finals becomes a decision for the user.

**27 November 20:25: B1 MFP per-transit rescoring queued between the 320k checks and the two-candidate test (user-approved).**
`scripts/eval/mfp/b1_mfp.py` gained an opt-in `--save-per-transit <npz>` (gid, theta, mae per scored transit; scores
unchanged: 3-deployment smoke test OK). `scratch/context_diag/mfp_full_paired.py` gained an opt-in `--bench b1` (one row
"exact env": fin_b1_n10 restricted to theta 0.1 vs `mfp_full/mfp_b1_theta01.npz`; no GPS rows, MFP uses no calibration on
B1); `--bench b2` output re-run and diffed identical to `mfp_full_paired_b2.log`. The two-candidate queue's waiter (PID
1070602, still only waiting) was stopped; `scratch/context_diag/queue_b1mfp_then_twocand.sh` (log
`queue_b1mfp_then_twocand.log`) waits for `=== CHECK320 DONE`, runs the MFP (`mfp_b1_theta01_pt.log`, must reproduce 1.77 m)
and the paired test (`mfp_full_paired_b1.log`, models new / new_ens / nogate / nogate_ens), then starts `queue_twocand.sh`
unchanged (appends to `queue_twocand.log`). Expected: MFP about 23:00, two-candidate results about 09:00-10:00 on 28 Nov.
User decisions (27 Nov): two-candidate decision rule agreed (adopt only if its B3 run beats both the finals and the control
by >= 10% in mean at 30 points, with fewer failures on the straightest 20% of tracks); if adopted it goes in as an add-on
(remedy for the straight-track ambiguity), not as the basis of the main tables. Note for the framing: the LS baseline
already resolves the mirror per sensor (geo_classical_env.py calibrate(): each sensor's mirror image across the calibration
track is refitted and kept if its cost is lower), so a two-candidate head is parity with LS, not extra information. B1 MFP
paired row: the user wants it in the results only if it does not hurt the learned results (inclusion rule under discussion).
User decision (27 Nov, later): the B1 MFP paired row is reported either way, framed as the exact-physics reference for a
known environment (beside the true-environment bound), not as a competitor.

**27 November 20:31: 320k checks, test protocol (seed 0 vs the 160k final s0 in the same run; `chk320_*`).**
| Tone B2 (mean over eval seeds 0-2) | 160k s0 | 320k lr 3e-4 | 320k lr 6e-4 |
|---|---|---|---|
| n10 (main) | 1.54 | **1.30 (-16%)** | 1.39 |
| n1 | 2.37 | 1.84 (-22%) | 1.89 |
| n40 | 1.36 | 1.16 (-15%) | 1.26 |
| n10, GPS 5 m | 2.00 | 1.78 (-11%) | 1.88 |
| n10, 5 sensors lost | 4.82 | 3.92 (-19%) | 4.23 |

| B3-env (eval seed 0) | n20 | n30 (main) | n40 | n50 | n30 GPS 5 m |
|---|---|---|---|---|---|
| 160k s0 | 23.95 | 6.55 | 4.28 | 3.81 | 13.01 |
| 320k lr 3e-4 | 33.08 | 10.91 | 7.59 | 7.07 | 16.61 |
| 320k lr 6e-4 | 41.35 | 14.49 | 10.98 | 10.27 | 19.76 |
Reading rule: tone B2 passes (-16% at n10, seed sd about 0.03 m); B3-env fails (+67% at n30). lr 6e-4 is worse than 3e-4
everywhere. The tone 320k s0 (1.30) is already at the 160k true-environment bound (1.31), so a 320k adoption must retrain
the bound and the gate-closed ablation at the same budget. Gain in the last 10% of the 160k finals' epochs (validation,
5-epoch smoothed, seed mean): tone B2 context 5.0% / ablation 1.8% / bound 2.5%; B1+B2 5.0% / 2.6% / -0.2%; B1 1.1% / 1.7%
(B1 flat). Chirp B2 uses the same from-scratch 400-epoch recipe as tone B2 and was not checked.

**27 November 20:43: B1 MFP paired test done** (`mfp_full_paired_b1.log`; the rerun reproduced 1.77 m exactly). Learned
1.83 vs MFP 1.77, +0.07 [-0.01, +0.16], learned better on 62% of deployments (median 1.43 / 1.46, p90 2.75 / 3.00);
ensemble 1.73, -0.03 [-0.11, +0.07], 79%. Level in mean, learned ahead on the typical deployment (the reverse of what I
expected: I had guessed MFP would win the median). Added to the Current state B1 block.

**27 November 21:11: 320k tone finals queued (user-approved): tone B2 and B1+B2, plus the chirp B2 320k check.**
`scratch/context_diag/queue_final320_tone.sh` (log `queue_final320_tone.log`) waits for `=== TWOCAND DONE`. The 160k recipes
with the epochs doubled (B2 800 / warm-up 10, B1+B2 160 / warm-up 2), lr 3e-4; model 3 seeds (B2 s0 = the check run
PD_B_lean_win_d192_l6_f2_r320k_ln5 s0, same recipe), gate-closed ablation 3, bound 2: `PD_B_{lean,nogate,bound}_win_d192_l6_f2_r320k_ln5`,
`B12_{lean,nogate,bound}_win_d192_l6_f2_r320k_ln5`. Chirp B2 check: `PD_B_lean_win_d192_l6_f2_chirp_r320k_ln5` s0 (800 epochs),
evaluated as chk320_b2c_* against the 160k s0. B1 stays at 160k (flat validation curves). Suites = queue_final_tone.sh's,
unchanged, tags `fin320_b2_*` / `fin320_b12_*`; then the MFP paired tests (`mfp_full_paired.py` gained an opt-in
`--fin-prefix`, default unchanged: b2 / b12 / b1 outputs diffed identical). Dry-run configs diffed against the saved 160k
configs: only the name, the epochs and schema keys added since (geo_pilot_mix: 1; on chirp B2 the geometry / env-input keys,
inactive with ctx_geometry false and env_input null). Two lanes; lane A runs the B2 suite once lane B's B2 runs are done,
and the B1+B2 suite after both lanes' B1+B2 runs. Estimate (from the 160k run times, doubled): B2 suite about 23 h after
the start, chirp check about 24 h, B1+B2 about 47 h; the start is about 08:00 on 28 Nov, so the chirp check and B2 come in
around 07:00-08:00 on 29 Nov and B1+B2 around 07:00 on 30 Nov.

**27 November 22:50: two-candidate stage 1, intermediate geometry (pilot_geom.py's own B3 evaluation, sensor error
median / mean / p90).** Adopted estimator (start point): n20 4.80 / 17.62 / 30.60, n30 2.49 / 5.92 / 8.97. mix2 at 20k of
60k steps: n20 4.17 / 12.90 / 17.54, n30 2.47 / 5.39 / 8.37. Control at 40k: n20 4.65 / 18.21 / 29.80, n30 2.43 / 5.99 /
8.77 (the extra steps alone give nothing). mix2 sensors > 10 m at n30: MAP 6.97%, oracle 6.21% (the pick between the two
candidates is nearly always right; most of the remaining failures have neither candidate right). Stage 1 is slower for mix2
(about 4.3 h vs 2.9 h); stage 2 (B3 recipe, about 5 h each) follows, so TWOCAND DONE about 07:00 on 28 Nov.

**28 November 06:14: two-candidate test done; it passes the decision rule (seed 0; goes in as an add-on, user decision).**
B3, eval seed 0, 2000 deployments / 12000 transits, exact labels (`twocand_b3_n*`, `twocand_paired_b3.log`):
| Calibration points | mix2 (two candidates) | ctrl (same extra steps) | finals s0 | LS true env | mix2 - LS |
|---|---|---|---|---|---|
| 20 | **8.62** | 26.60 | 28.57 | 18.18 | -9.56 [-10.93, -8.29], closer on 81% of transits |
| 30 | **3.16** | 5.67 | 6.00 | 4.67 | -1.52 [-1.92, -1.17], 81% |
| 40 | **2.89** | 3.34 | 3.59 | 3.49 | -0.60 [-0.70, -0.53], 80% |
| 50 | **2.88** | 2.96 | 3.09 | 3.21 | -0.33 [-0.40, -0.24], 78% |
Rule: -44% vs ctrl and -47% vs the finals at 30 points (>= 10% required); failed transits (> 20 m) on the straightest 20% of
tracks at 30 points 1.12% vs 7.29% / 8.17% (LS 2.67%), mean there 4.21 vs 15.93 / 17.08 (LS 8.51); the other 80% only
slightly better (2.83-3.02 vs 3.04-3.23) (`straight_twocand.log`). At 20 points: failed 3.56% vs 11.38% / 12.34% (LS 6.61%).
In-model geometry at 30 points (`twocand_inmodel_geo.log`; sensor error median / mean / p90; transits with a sensor > 10 m):
finals s0 0.49 / 3.74 / 2.61, 12.0% (Q1 34.2%); ctrl 0.47 / 3.53 / 2.50, 11.8%; mix2 0.28 / 0.78 / 1.20, 4.1% (Q1 12.7%);
LS 0.93 / 2.83 / 3.44, 9.7% (Q1 24.2%). The stage-2 in-domain fine-tune matters again (standalone mix2 at 30 points: 2.07 / 4.21 / 7.17).
Shortcut checks (`twocand_chirality.log`): no label path at inference (sensor_pos only in the auxiliary loss, as for one
candidate); the estimator is permutation-equivariant over sensors (no index embedding); on the straightest 20% of tracks
the sensors sit on the concave side 50.9% of the time and left of the direction of travel 50.0%, and mix2's sensor failure
rate is the same on both sides (1.21 / 0.88% concave / convex; 2.04 / 1.50% left / right). So no simulator-handedness cue;
the side is resolved from the calibration data (slight curvature plus the cross-sensor layout prior) better than per-sensor LS.
Not run yet: seeds 1-4, B3-env, GPS noise, the extend rule with mix2.

**28 November 12:10: two-candidate seeds queued (user-approved): B3 s1-4 and B3-env s0-4, after the 320k tone finals.**
`scratch/context_diag/queue_mix2_b3.sh` (log `queue_mix2_b3.log`) waits for `=== FINAL320 TONE DONE`. Recipe =
queue_final_b3_pilot.sh's b3() / b3e() with the test's two-candidate estimator (`pilot/est_..._mix2_ft60k.pt`, shared by all
seeds) and `geo_pilot_mix=2`: `B3_small_win_pilot96mix2_warm_r160k_ln5_det` s1-4 (s0 = the test run),
`B3E_small_win_pilot96mix2_warm_r160k_ln5_det` s0-4. Dry-run configs diffed: B3 s1-4 vs the test's s0 only the seed; B3-env vs the
B3-env finals only the name, the estimator path, geo_pilot_mix 2 and null schema keys. Suites = the pilot finals' (eval seed 0),
tags `mfin_<b3|b3e>_*`, labels mix2 (5 seeds) and fin (the pilot finals, same run); then paired vs LS / EIV
(`mfin_paired_<b>.log`), geometry sd (`fail_diag/learned_geo_mix2_<b>.npz`), extend-when-flagged (`extend_mix2_<b>.log`;
b3_extend_rule.py gained opt-in --lt / --model / --geo, defaults diffed identical) and the straight-track breakdown
(`straight_mix2_<b>.log`). geo_eval.py and ctx_controls.py smoke-tested on the mix2 checkpoint. Estimate: start about 07:00
on 30 Nov, B3 about 18:00 on 30 Nov, B3-env about 11:00 on 1 Dec.

**28 November 16:40: 320k tone B2, the gate-closed ablation does not gain from the longer schedule (training curves, no test yet).**
Best validation MAE (m), 160k -> 320k: context model s0 / s1 / s2 1.54 / 1.57 / 1.52 -> 1.28 / 1.29 / 1.27 (best at epochs
788-796 of 800, still improving); gate-closed ablation s0 / s1 3.81 / 3.79 -> 4.24 / 4.13 (best at epochs 521 / 451). The ablation
is not overfitting: its *training* loss also rises in the long high-learning-rate phase (s0 -2.47 at epoch 550 -> -2.28 at 650;
s1 -2.47 at 450 -> -1.99 at 650; validation up to 5.2 / 8.4) and does not recover by epoch 800 (4.81 / 6.18). Gradient clipping at 1.0
is already on (train_np_geometry.py). Same pattern as the 320k B3-env check. At 160k the ablation's last-50-epoch validation
gain was 1.8% (context 5.0%), so a stable longer run would add little to it. Proposed rule: each model at its better
validated budget, so the B2 tables pair the 320k context model with the 160k ablation (fin_b2_*, same transits and eval seeds,
no extra evaluation needed); the 320k ablation is reported as tried and worse. The queue is left untouched (editing a running
bash script is unsafe); nogate s2 and the B1+B2 nogate runs still train at 320k and give the full record. Bound s0 / s1 at 320k
started 16:15; same check when they finish.

**28 November 17:20: user decision: each learned model at its better validated budget.** Rule: for the context model, the
gate-closed ablation and the true-environment bound (tone B2 and B1+B2), the budget (160k or 320k) with the lower mean
best validation MAE over the model's seeds (finished runs only) is used; the other budget is reported as tried. Implemented
in `scratch/context_diag/budget_merge.py --bench b2|b12` (run by hand once the fin320 suites finish; the queue is unchanged):
reads the runs' train_log.csv, takes each model's rows from fin_<bench>_* (160k) or fin320_<bench>_* (320k), checks that the
reference models scored in both suites (C80 / pfn80 / small80) give identical per-transit errors, and prints per condition the
merged means, the other budget in brackets and the paired context - ablation / context - bound differences per deployment.
Tested with the 160k suite on both sides (reference check max |diff| 0). Current choice: B2 context 320k, ablation 160k,
bound pending (320k runs finish about 22:00); B1+B2 all pending.

**28 November 22:10: B2 bound at 320k breaks down too.** Best validation 1.41 / 1.63 m (s0 / s1) vs 1.30 / 1.34 at 160k. s1's training
loss rises from -2.99 (epoch 400) to -2.27 (500) and validation stays 4.3-5.6 m to the end; s0 dips at epoch 700 (val 1.52 -> 1.98).
So by the rule the bound is taken at 160k (budget_merge.py: context 320k, ablation 160k, bound 160k). Consequence: the 320k context
model's validation (1.28) is now at or below the 160k bound's (1.32). That reflects the references not training stably for longer,
not context being worth more than the true environment, so the gap-to-bound statement should be made at the matched 160k budget
(all three stable; test n10 1.54 / 3.82 / 1.31). Option if a strict same-budget 320k comparison is wanted: stabilized 320k reruns
of ablation and bound (e.g. lower peak learning rate), about 18 h of GPU for B2 and similar for B1+B2. Raised with the user.
Progress: B2 ablation s2 at epoch 389/800 and chirp check at 265/800 (22:10); B2 suite starts when s2 ends (about 00:10).

**28 November 22:30: user decision (option 1).** Tables keep the budget rule (B2: context 320k, ablation 160k, bound 160k; B1+B2 by
the same rule once its runs finish), but the gap-to-bound claim is made at the matched 160k budget, where all three models train
stably (B2 test n10: context 1.54, ablation 3.82, bound 1.31, gap closed 91%, context - bound +0.23 [+0.17, +0.27] m). The 320k
context model is the final model against MFP and the classical baselines; the text states that the ablation and bound did not
benefit from 320k (validation numbers above). No stabilized 320k reruns. budget_merge.py now prints the matched-160k line
('controlled, all at 160k') and no longer pairs the 320k context model with the 160k bound.

**29 November 15:00: tone B2 320k finals done (fin320_b2_*, 3 seeds; merged tables `budget_merge_b2.log`) + chirp B2 320k check.**
Budget rule: context 320k (val 1.28), ablation 160k (val 3.80; 320k 4.24 / 4.13 / 4.03), bound 160k (1.32; 320k 1.41 / 1.63).
Test, eval seeds 0-2, mean MAE (m), 320k context (160k context in brackets); ablation / bound at 160k:
10 pts 1.30 (1.54), ensemble 1.20 (1.38); ablation 3.82, bound 1.31. Held-out test split (split_check): 1.31 (val half 1.29), so no
selection effect from choosing the budget on validation. 1 pt 1.86 (2.42); 40 pts 1.16 (1.36); GPS 2 m 1.40 (1.63); GPS 5 m 1.77
(2.01); random-start window 1.29 (1.55); sensors lost 3 / 5 / 7: 1.96 / 3.92 / 31.35 (2.34 / 4.82 / 36.84) vs ablation 6.14 / 13.17 /
71.53 and bound 2.02 / 4.64 / 38.16; drift copies all 0.2-0.5 m better (d0 1.30, d3h1 3.58, d10h3 9.99, c3 1.44, c10 2.32, h1 3.60,
h3 10.00); self-donor 1 / 10 / 30 pts 1.84 / 1.28 / 1.16. Paired context (320k) - ablation (160k): -2.52 [-2.60, -2.46] m, 100% of
deployments. Controlled gap-to-bound at matched 160k (user decision): 91% closed, +0.23 [+0.17, +0.27] m. Controls unchanged in
kind (empty context 5.9 m, foreign 181 m, permuted labels 10-12 m, shift 10 m -> 0.27-0.28 of the shift).
MFP paired (strong search, 800 deployments; `mfp_full_paired_b2_320k_early.log`, run by hand; the queue reruns it at its end):
exact labels 1.30 vs 1.43, -0.13 [-0.20, -0.07] m, Wilcoxon p 0.16, learned better on 46% of deployments, median 1.09 / 1.11,
p90 1.84 / 2.30 (160k was +0.11, 25%); ensemble 1.20, -0.23 [-0.31, -0.17], 65%; GPS 2 m 1.40 vs 3.19 (93%); GPS 5 m 1.77 vs 5.74
(96%). Reading: at exact labels level with MFP on the typical deployment (median equal, MFP ahead on 54%), ahead in mean through
fewer bad deployments; clearly ahead under GPS noise.
Chirp B2 320k check (s0 vs the 160k s0, eval seed 0): 10 pts 0.89 vs 1.33; 1 pt 1.43 vs 1.70; 40 pts 0.81 vs 1.29; GPS 5 m 1.45
vs 1.77; 5 sensors lost 1.80 vs 2.28: far past the 10% rule. Validation 0.89 (best at epoch 628; 160k seeds 1.32 / 1.08 / 1.13).
Training was noisy late (training loss -3.18 at 550 -> -3.09 at 700, validation 0.99-1.31 after 600) but did not break down.
Chirp finals have no bound (context + ablation, 3 seeds each). Proposed: context s1-2 at 320k plus 320k attempts for the chirp
ablation s0-2 (the budget rule needs the attempt), about 17 h after the two-candidate queue. Asked the user.
Progress: B1+B2 320k context s0-2 and ablation s0 trained; ablation s1 / s2 and bound s0 / s1 running or queued; B1+B2 suite
about 22:00-24:00 today, then the two-candidate queue starts (B3 about 11:00 on 30 Nov, B3-env about 04:00 on 1 Dec).

**29 November 15:10: chirp B2 320k finals queued (user-approved).** `scratch/context_diag/queue_final320_chirp.sh` (log
`queue_final320_chirp.log`), waits for `=== MIX2 SEEDS DONE`. Lane A: context `PD_B_lean_win_d192_l6_f2_chirp_r320k_ln5` s1, s2
(s0 = the check run); lane B: 320k ablation attempts `PD_B_nogate_win_d192_l6_f2_chirp_r320k_ln5` s0-2. Recipe = the check run's
(800 epochs, warm-up 10, label noise 5); dry-run configs: context s1 vs the check s0 only the seed; ablation 320k vs 160k only the
name, the epochs and inactive schema keys added since. Suite = the 160k chirp finals' block + same-transit n1 / 10 / 30, tags
fin320_b2c_* (eval seeds 0-2, same transits as fin_b2c_*), controls, intervals, paired vs LS / EIV (`fin320_paired_b2c_eiv.log`,
context model only) and `budget_merge.py --bench b2c` (new: chirp support, context + ablation, no bound; tone outputs unchanged
apart from the header) -> `budget_merge_b2c.log`. About 13 h of training: start about 04:30 on 1 Dec, results about 19:00 on 1 Dec.

**29 November 15:45: queue order swapped (user-approved) + AOR control-protocol script (open issue 5).**
Order now: 320k tone queue -> `queue_final320_chirp.sh` (waits for `=== FINAL320 TONE DONE`) -> `queue_mix2_b3.sh` (waits for
`=== FINAL320 CHIRP DONE`). Both were only sleeping when stopped; relaunched 15:36 (logs appended). Main tables complete about
15:00 on 30 Nov; two-candidate B3 about 01:00 on 1 Dec, B3-env about 19:00 on 1 Dec.
Controls: `eval_calibration.py --controls` (opt-in; defaults unchanged): besides the noise control (always computed: target
acoustics -> Gaussian noise of the same overall sd), target acoustics -> zero, target points in a random order (order_tgt), context
and target points both in a random order (order = the AOR control), and the no-acoustics reference (every target at the mean
calibration position, const_ctx); per-transit mae_noise / mae_zero / mae_order_tgt / mae_order / mae_const. Permutations use their
own generator after the noise pass. Regression: tone B2 320k s0, eval seed 0, 4800 transits: per-transit MAE identical to
fin320_b2_n10 (max |diff| 0), and identical with and without --controls (all metrics). Smoke results: tone B2 s0 1.30 m, noise
x215, zero x205, order_tgt x1.00, order x1.00, constant 249 m. B3 pilot final s0 (30 pts; per-transit identical to pfin_b3_n30):
6.00 m, noise x107, zero x107, order_tgt x1.00, order x4.48 but x1.09 in medians (the canonical frame is oriented from the
first to the last calibration point, so a shuffled calibration track flips frames and the tail grows; the time order of the
calibration track is real information, not a shortcut; the target order, the trajectory-shortcut test here, is x1.00).
Driver `scratch/context_diag/queue_aor_controls.sh [bench ...]` (b2 b12 b1 b2c b3 b3e, add-on b3m b3em; eval seed 0, 10 points,
30 for B3 / B3-env; models = the finals, tone / chirp at the budget chosen by `budget_merge.py --choice-only`, which answers
"none" until every seed of both budgets has finished, and the driver then skips that benchmark); summary
`aor_controls_summary.py` -> `aor_controls_summary.log` (ratios per seed, mean (sd), order also as a ratio of medians; B1 theta
0.1). The data-side control is met by design (own trajectories per deployment, calibration context from another transit).
Not run yet: when to run is the user's call (b2 b1 b3 b3e are ready; about 1 h of GPU evaluation).

**29 Nov 19:40: AOR controls launched (user-approved: the four ready benchmarks now, as a third, evaluation-only GPU job).**
`queue_aor_controls.sh b1 b3 b3e` running since 19:35 (log `queue_aor_controls.log`). The first b2 attempt failed at once
(exit 2): the driver passed the manifest glob unquoted, so the shell expanded it, while eval_calibration.py expects the pattern.
Fixed copy `queue_aor_controls.sh.new` (`set -f` around the call); a waiter swaps it in after "=== AOR CONTROLS DONE" and runs
b2 alone (log `queue_aor_controls_b2.log`; it reruns the summary over everything present). b12 and b2c to run when their
finals land (`queue_aor_controls.sh b12`, `... b2c`).

**29 Nov 22:55: AOR controls done on b2 b12 b1 b3 b3e; tone B1+B2 320k finals done (21:36).**
Controls (`aor_controls_summary.log` + `queue_aor_controls_b12.log`; eval seed 0; ratio = control MAE / intact MAE, mean (sd) over
training seeds):
  tone B2 (10 pts): context 1.30 m, noise x217, zero x206, order_tgt x1.00, order x1.00; ablation 3.82 (x73 / x73); bound 1.31
    (x222 / x214); no-acoustics reference 249 m.
  tone B1+B2: context 2.35, x134 / x132; ablation 6.14, x52 / x57; bound 2.50, x130 / x126; reference 250 m.
  tone B1 (theta 0.1): context 1.83, x160 / x154; ablation 1.85, x164 / x161; reference 252 m.
  B3 (30 pts): 5.86, x110 / x109, order_tgt x1.00, order x4.50 (0.32) mean but x1.08 in medians; reference 565 m.
  B3-env (30 pts): 6.50, x100 / x99, order_tgt x1.00, order x2.97 (0.16) mean, x1.08 medians; reference 565 m.
  order_tgt is exactly invariant (max |diff| 0 on every benchmark: target points are decoded independently), so the
  trajectory-shortcut test holds by construction; full order on tone differs only by float rounding (max 6e-3 m). B3 / B3-env
  full order: 21% / 25% of transits >10% worse, a tail of frame flips (the canonical frame runs from the first to the last
  calibration point), not a shortcut.
B1+B2 320k (budget_merge_b12.log): budgets context 320k (val 2.56 vs 2.89), ablation 160k (6.65 vs 7.36), bound 160k (2.80 vs
3.27; unstable at 320k as on B2). 10 pts: context 2.35 (ens 2.12), ablation 6.14, bound 2.50; paired context - ablation -3.80
[-3.87, -3.73]; matched 160k: 2.59 / 6.14 / 2.50, gap closed 97%, context - bound +0.09 [+0.01, +0.16]. NOTE: at the budget
rule the context model is 0.15 m below the bound (bound at 160k), so the table needs the footnote that the bound is a
same-budget reference, not a strict bound; the gap claim stays at matched 160k (option 1). 1 / 40 pts 3.16 / 2.16; GPS 2 / 5 m
2.43 / 2.78; random window 2.37; drop 3/5/7: 3.62 / 7.17 / 44.16 vs ablation 9.57 / 19.42 / 90.30, bound 3.88 / 7.94 / 49.18;
self-donor 1/10/30: 3.14 / 2.32 / 2.14; on B2 1.40 (ens 1.25), on B1 2.17. Validation half 2.62 vs test half 2.07 (all models
show the same split difference). MFP paired (800 dep.): exact labels -0.05 [-0.17, +0.07] m, learned better on 30%, median 1.65
vs MFP 1.48, p90 3.50 vs 4.41 (at 160k it was +0.17, 21%) = MFP wins the typical deployment, mean level, learned fewer failures;
ensemble -0.28 (48%); GPS 2 m -1.35 (81%), 5 m -3.26 (88%).
Remaining: chirp B2 320k (training since 21:46; then aorc b2c), two-candidate B3 / B3-env after it.

**30 Nov: reporting convention for training length (user-approved).** The paper gives each training budget in optimizer steps
(80k / 160k / 320k) plus the batch size; epochs per benchmark go in the appendix training table only (steps per epoch differ:
400 on tone / chirp B2, 2000 on B1+B2, so 800 vs 160 epochs are the same 320k budget). The cosine schedule spans the run, so
the step count also fixes the length of the high-lr phase.

**30 Nov 10:45: chirp B2 320k finals done (suite 09:41) + AOR controls b2c. Main tables complete.**
Budgets (budget_merge_b2c.log): context 320k (val 0.774 vs 1.179 at 160k), ablation 320k (3.074 vs 3.125; marginal; the chirp
ablation does not break down at 320k). 10 pts: context 0.81 (ens 0.68), ablation 3.09 (ens 2.92); paired -2.28 [-2.36, -2.19],
context better on 100% of deployments; validation half 0.81 = test half 0.81. 1 / 40 pts 1.30 / 0.70; GPS 2 / 5 m 0.93 / 1.34;
random window 0.78; drift d0 / d3h1 / d10h3 0.81 / 0.96 / 1.85; self-donor 1/10/30 1.30 / 0.81 / 0.70; drop 3/5/7 1.06 / 1.57 /
15.43 vs ablation 3.67 / 4.52 / 15.54 (NOTE: at 7 lost sensors the 320k context model is worse than at 160k, 11.27, and level
with the ablation). Paired vs classical (fin320_paired_b2c_eiv.log, 14400 transits): exact labels LS 1.42, -0.61 [-0.63, -0.60],
learned closer on 99% of transits; GPS 2 m LS 1.63 / EIV 1.55 vs 0.93 (98% vs EIV); GPS 5 m LS 2.40 / EIV 1.72 vs 1.34, -0.39
[-0.41, -0.37] vs EIV, 79%. AOR controls (aorc_b2c): context noise x343, zero x336, order_tgt x1.00 (exact), order x1.00 (max
diff 0.08 m on one transit); ablation x90 / x91; no-acoustics reference 249 m.

**30 Nov 11:10: chirp floor re-check (user-approved; CPU, evaluation only). The chirp advantage comes from the two
quantized ranges read jointly.** Box floor (`floor_check_uniform.py`, log `floor_check_uniform_320k.log`, 800 transits,
true positions and environment, peak range only): LS 1.384, box mean 1.199, box centre 1.176; learned 320k on the same
transits 0.821 (ensemble 0.690), 160k 1.192 / 1.108. New `scratch/context_diag/floor_check_joint.py` (log
`floor_check_joint.log`; a DIAGNOSTIC, not a baseline): both range features are tap indices on the same 4.99 m grid (the
first arrival is the first tap above 0.3 x the record peak, `process_data.delay_features`, plain argmax, no
interpolation), so k = (first arrival - peak) / cell is an integer (max deviation 2e-5) and which k occurs depends on
where the true arrival falls inside the cell: k 0 (45% of records) r_peak -0.13 +- 0.67 m, k -1 (26%) -2.04, k -2 (26%)
+1.64 +- 0.47, k -3 / -4 (3%); 0.2% are noise first arrivals far before the peak. Floors, every point on its own, true
positions and environment, posterior mean on a 0.2 m grid: empirical p(r_peak) 1.152; empirical joint p(r_peak, k)
**0.424 m** (MAP 0.441; + empirical source-position prior 0.429, so the prior adds nothing). Reading: the pair of
quantized ranges carries sub-cell information worth 1.2 -> 0.4 m; the 320k model (0.82) has learned to use part of it, the
160k model (1.19) hardly any. This explains why it beats the peak-only floors, and also why LS (peak only, Gaussian
errors) is far behind: the comparison is decided by a processing artifact. A real system would interpolate the
matched-filter peak (standard practice) and give the classical fit sub-cell ranges as well. Same features on B3 / B3-env
(LS there uses the peak only too). Raw pulse-compressed records are on disk for all three (chirp B2 55 GB, B3 1.2 TB,
B3-env 456 GB), so interpolated features can be re-extracted on the CPU. Options for the user: (A) caveat only;
(B) classical side on interpolated peaks (real-practice processing, consistent with the baseline realism rule; CPU, test
deployments only; learned side unchanged); (C) re-extract all chirp features with interpolation and retrain chirp B2
(about a day of GPU) and possibly B3 / B3-env (several days, incl. checking the synthetic estimator's range model).
Feature-shuffle test on the 320k models (CPU, `feature_perm_b2c_320k.log`): running.

**30 Nov 11:30: draft rewording of arguments 3 and 4 of 13.23 (open issue 7; user request, for the user to edit).**
Paper-ready drafts; every number is from the finals (coverage = 90% intervals, 10 calibration points, 30 on B3 / B3-env).

*Argument 3, was "one architecture for every signal".* Draft: "The same localizer serves every benchmark: one network
size (2.57 M parameters), one architecture and one training recipe, tuned once on tone B2 and reused unchanged for tone
and chirp signals, for one and many environments, and for pinned and random layouts. When the sensor positions are
unknown (B3, B3-env) a geometry module is added, pretrained on synthetic layouts and trained jointly with the localizer.
The classical side needs a different method per signal: matched-field processing with an environment search for tone,
range-based least squares for chirp, and a separate calibration step when the positions are unknown. Neither side came
without engineering: the learned geometry module went through as many design iterations as the classical calibration.
What changes is where the effort goes, into a simulator and a training recipe rather than into deriving and inverting a
forward model for each signal." Plus, in the methods (open issue 7, second half): "Model size, training budget and the
geometry module were selected during development on validation data; the selection rules and the alternatives tried
are listed in Appendix X." (Do not present the rules as fixed in advance.)

*Argument 4, was "calibrated predictive uncertainty out of the box".* Draft: "Every prediction comes with a Gaussian
predictive distribution at no extra cost. Within the training distribution the 90% intervals are conservative with
exact calibration labels (coverage 0.95-0.97 on tone, 0.99 on chirp, 0.95 on B3 and B3-env) and close to nominal under
5 m GPS noise (0.82-0.91). The uncertainty is also informative: when the sensor positions are unknown, the predicted
spread of the sensor estimates separates failed calibrations from good ones (AUC 0.96-0.98), and extending the
calibration pass only where that spread is large beats least squares at the same average number of calibration points
(B3 3.17 vs 3.73 m, B3-env 4.22 vs 4.73 m). The intervals describe the simulated prior, not the real world: outside the
training distribution coverage falls [to 0.23 / 0.02 under a 0.5% / 2% seabed slope (tone) and to 0.69-0.81 for
environments outside the prior (chirp)], so they do not flag model mismatch." Bracketed numbers: 160k models, mismatch
test 13.32; keep only if mismatch is reported (then rescore at 320k), and leave out SNR (set aside). Coverage under
calibration-pass drift was measured on the 80k C model only (0.15 / 0.01); not cited. B1 coverage is not available on
the theta 0.1 half alone (`fin_b1_n10.log` pools both thetas), so B1 is not cited.

*Arguments 1 and 2 also need rewording (not requested; for the record).* 1, "enabling where classical methods barely
work (tone)", is withdrawn: strong-search MFP is level on tone. A defensible replacement: "competitive with exact-physics
inversion at a fraction of the cost, and 2-3x better when the calibration positions carry GPS noise", which needs the
inference-timing measurement (now required, not optional, if cost carries the argument). 2, "matching a near-optimal
pipeline on chirp", depends on the chirp-floor decision of 30 Nov 11:10 (options A / B / C).

**30 Nov 12:00: draft rewording of argument 1 of 13.23 (user request; replaces "enabling where classical methods barely
work", withdrawn).** MFP cost from the strong-search fit logs (`mfps_fit_b2.log`, `mfps_fit_b1b2.log`,
`mfp_audit_fit_search10.log`): about 1 130 forward-model runs per deployment for the environment fit, 5-10 min of one
CPU core each (290-650 s per deployment depending on the machine load), before the per-point position search. The
learned model's inference time is not measured yet ([X] in the draft). Draft:
"Narrowband tone pingers are cheap and low-power but give no travel times, so a classical method has to invert the full
acoustic field: matched-field processing (MFP) with the exact forward model, which fits the environment to the
calibration pass with about 1 100 forward-model runs per deployment (about 1.5 min of one CPU core) and then searches the
source position of every point. The learned model replaces both searches with a single forward pass (25 ms on one CPU
core, 2.5 ms on a GPU, per deployment),
without losing accuracy. With exact calibration positions it matches this strong MFP: 1.30 against 1.43 m on tone B2
(paired difference -0.13 m [-0.20, -0.07]; medians 1.09 and 1.11 m), and 2.35 against 2.30 m on B1+B2, where both the
array layout and the environment are unseen (-0.05 m [-0.17, +0.07]; MFP is better on the typical deployment, the
learned model has the lighter tail, 90th percentile 3.50 against 4.41 m). With one known environment (B1) it is within
0.07 m of MFP given the true environment. When the calibration positions carry GPS-like errors, which MFP takes as
exact, the learned model, trained with such label noise, is two to three times more accurate (5 m: 1.77 against 5.74 m on
B2, 2.78 against 5.95 m on B1+B2) and better on 81-96% of deployments at 2 and 5 m. A single model trained on random
layouts and environments covers B1+B2 and stays within 0.10 m of the B2 specialist on B2."
Scope sentence (here or in the limitations; only if mismatch is reported, then rescored at 320k): "These results hold
inside the simulated prior; outside it MFP is the more robust method (rougher seabed than in training, theta 0.2:
learned 22.8 m against MFP 3.4 m)."

**30 Nov 12:10: feature-shuffle test on the chirp 320k models done (`feature_perm_b2c_320k.log`, CPU, 4800 transits,
eval seed 0).** Target feature shuffled within its transit, context intact; intact -> shuffled, s0 / s1 / s2:
first-arrival range 0.89 / 0.81 / 0.74 -> 64.1 / 32.3 / 31.5 m (x72 / x40 / x42; at 160k it was x10-15); peak range x151-191;
log amplitude x1.03-1.05; delay spread x1.04-1.10; both ranges x179-214. Gate-closed ablation 320k: first arrival x23, peak
x38. Reading: the 320k model leans on the first arrival 3-5x more than the 160k model, while amplitude and spread still
carry almost nothing. This confirms the 11:10 reading: the gain from 160k to 320k on chirp is the model learning the
sub-cell information in the first-arrival / peak pair (joint floor 0.42 m), not a new feature or a prior.

**30 Nov 12:30: user decisions: chirp features option A (disclose, no re-extraction or retraining; wording measured, not
self-deprecating); inference timing only on an idle machine.**
Chirp wording, draft:
- Methods (data, every chirp benchmark): "For the chirp signal, four delay features per sensor are taken from the
  pulse-compressed record: the range of the strongest arrival, the range of the first arrival above 30% of the peak,
  the log peak amplitude and the RMS delay spread. Ranges are read at the record's sample resolution (4.99 m)."
- Results (chirp B2), after the comparison with least squares: "Part of this margin comes from reading the two range
  features together: on the same sample grid, their offset carries sub-sample timing that the peak-range fit does not
  use (Appendix X)."
- Appendix X (short table + one sentence): per-point ranging floors with the true sensor positions and environment, 800
  transits: least squares on the peak range 1.38 m, quantization-aware likelihood on the peak range 1.20 m, both ranges
  jointly 0.42 m; learned model 0.82 m with 10 calibration points and the environment inferred; amplitude and delay
  spread carry little (shuffling them costs 3-10%).
Timing: `scratch/context_diag/timing_inference.py` (one deployment = 10 calibration points + 50 target points; learned
tone B2 320k s0 in float32 on the GPU at batch 1 and 64 and on one CPU core; MFP strong search = one environment fit +
replica table on one core, as in b2_focal's workers, + the 50-point position search on the GPU as in b2_mfp; checks the
machine state at start and end and prints VALID / INVALID). Smoke test (CPU, tiny settings) passed. Waiter
`queue_timing.sh` (log `queue_timing.log`, launched 11:22): after "=== MIX2 SEEDS DONE", two idle checks 2 min apart (no
GPU compute process, GPU utilization < 5%, load < 4), then `timing_inference.log`, marker "=== TIMING DONE". The add-on's
AOR controls (b3m / b3em) must wait for that marker. Correction to the 12:00 entry: the 290-650 s per deployment in the
MFP fit logs covers TWO environment fits and two replica tables (the leave-one-transit-out protocol) under a loaded
machine, so one deployment's fit is about half of that; the timing run gives the clean number for argument 1.

**30 Nov 13:00: draft rewording of argument 2 of 13.23 (user request; option A for the chirp features).** Was "matching a
near-optimal, expert-built pipeline where the physics is trivially simple". Draft:
"With chirp signals the classical route is direct: the arrivals give ranges, the environment enters through two numbers
(sound speed and a depth offset), and robust least squares fits them from the calibration pass. Here the learned model
is at least as accurate and degrades less when the calibration is imperfect. On chirp B2 it localizes to 0.81 m against
1.42 m for least squares with exact calibration positions (part of this margin comes from reading both range features
jointly, Section X), and it stays ahead of an errors-in-variables fit that is told the GPS error (0.93 against 1.55 m at
2 m, 1.34 against 1.72 m at 5 m) and when the calibration pass is recorded in a drifted environment (1.85 against 2.90 m
under the strongest drift). When the sensor positions are unknown the task becomes trilateration, where least squares is
hard to beat: with exact labels it leads B3 in the mean at 30 calibration points (4.67 against 5.86 m), whose learned
mean is set by a few failed calibrations on nearly straight tracks, and the two are level on B3-env (6.50 against
6.56 m). The learned model is nevertheless better on most deployments (76% on B3, 62% on B3-env), clearly ahead under GPS
noise (5 m: 11.8 against 18.8 m on B3, 13.0 against 21.3 m on B3-env), and its own uncertainty identifies the failing
calibrations: extending only those to 50 points beats least squares at the same average number of calibration points
(B3 3.17 against 3.73 m, B3-env 4.22 against 4.73 m)."
Optional sentence, depending on the add-on's prominence (update to 5 seeds): "[With the two-candidate geometry head
(Section Y) the learned model also leads B3 in the mean: 3.24 against 4.67 m at 30 points (5 seeds).]"
For the limitations section, not the argument: "With most sensors lost (7 of 10) the classical fit is the more robust
(5.6 against 15.4 m on chirp B2)."

**1 December 11:10: two-candidate add-on, B3 5-seed suite done (00:58).** Best validation s0-4 2.95 / 3.05 / 3.26 / 2.94 /
3.09 m. Test, exact labels, 5-seed mean (sd) at 20 / 30 / 40 / 50 points: 8.94 / 3.24 (0.10) / 2.97 (0.09) / 2.92 (0.08)
vs LS 18.18 / 4.67 / 3.49 / 3.21 and the single-candidate main model 27.55 / 5.86 / 3.48 / 3.05; paired vs LS at 30
points -1.44 [-1.84, -1.09], closer on 76% of transits. Seed 0's 3.16 was slightly the best seed. The add-on is ahead
of LS at every calibration size, under GPS noise (5 m: 9.68 vs EIV 18.80) and with 3 / 5 sensors lost (4.15 / 6.24 vs
5.90 / 7.80, where the main model was behind). Full table in Current state. B3-env: s0-2 trained (best val 4.00 /
3.94 / 4.04), s3-4 training, suite about 19:30.

**1 December 11:45: straight calibration tracks on the 320k finals (user question, CPU, evaluation only;
`straight320_{b2,b12,b2c}.log`).** The 26 November result holds for the final models: no link on tone B2, tone B1+B2 or
chirp B2. Mean error Q1 (straightest 20%) / Q5: tone B2 1.32 / 1.30, B1+B2 2.40 / 2.30, chirp B2 0.82 / 0.82; failure
AUC 0.50-0.52; the worst 1% sit in Q1 at chance (16-25%); Spearman 0.00 +- 0.01. The gate-closed ablation and the bound
are flat too. B1 (160k finals, unchanged): the weak link of 27 November is shared by the gate-closed ablation, so it
comes from the deployment, not the calibration. The straight-track failure is specific to B3 / B3-env, where the
calibration has to fix the sensor positions.

**1 December 17:40: two-candidate add-on, B3-env 5 seeds (suite done 17:09 except failgeo / extend / straight, running).**
Best validation s0-4 4.00 / 3.94 / 4.04 / 4.78 / 6.81 m (single-candidate finals 4.28 / 4.32 / 4.14 / 4.36 / 4.82; both
still falling at epoch 24 of 24). Test, exact labels, per seed and 5-seed mean, vs single candidate (5-seed mean) and LS
(positions and environment fitted):

| Points | Two candidates s0-s4 | Mean | Single candidate | LS | Two cand. - LS / transits closer |
|---|---|---|---|---|---|
| 20 | 12.68 12.64 12.77 13.57 15.48 | **13.43** | 23.57 | 25.43 | -12.00 [-13.12, -10.98] / 55% |
| 30 | 4.79 4.78 4.75 5.42 7.59 | **5.47** | 6.50 | 6.56 | -1.09 [-1.35, -0.84] / 39% |
| 40 | 3.92 3.90 3.99 4.54 6.84 | 4.64 | 4.39 | 4.29 | +0.34 [+0.27, +0.42] / 28% |
| 50 | 3.72 3.66 3.77 4.36 6.68 | 4.44 | 3.93 | 3.69 | +0.75 [+0.69, +0.81] / 20% |

Seed 4 is uniformly worse (median transit error 6.0-6.3 m at 30-50 points vs 3.1-3.7 for s0-3 and 3.1-3.9 for the single
candidate); its geometry is as good as the others (validation sensor error 1.57 m at epoch 24, s0 1.58) and its
validation localization error lagged throughout (8.79 at epoch 16 vs 6.07-6.65), so its localizer had not converged in the
160k budget. Seeds 0-3 have a lower per-seed median than the single candidate at every n and fewer failures at 30 points
(0.8-1.6% vs 1.6-2.1%). GPS noise at 30 points: 2 m 7.83 vs EIV 11.22 (single 8.77); 5 m 12.63 vs EIV 21.28 (single
13.04). Sensors lost 3 / 5 at 30 points: 6.69 / 9.48 vs LS 8.11 / 10.87 (single 7.93 / 11.06). 90% coverage 0.95.
Decision rule of 1 December: 30 points passes (5.47 vs threshold 5.85, -16%); at 40 / 50 points the 5-seed mean is worse
by 0.25 / 0.51 m, inside the two-candidate seed spread (sd about 1.3) but only because seed 4 inflates that spread.
Reported to the user for the table decision.

**1 December 18:20: inference timing done (`timing_inference.log`, 17:39-17:44, VALID: no other GPU process, load 0.08 /
1.14 at start / end).** One deployment = 10 calibration points + 50 target points, tone B2 320k s0, float32. Learned: GPU
batch 1 median 2.49 ms (p10 2.47, p90 2.56); one CPU core batch 1 25.1 ms; GPU batch 64 16.8 ms per batch (0.26 ms per
deployment). Strong-search MFP (3 deployments): environment fit 79-86 s of one CPU core (1 108-1 191 forward-model runs,
about 72 ms each), replica table 9-13 s, position search of the 50 points 82 ms on the GPU; about 92-99 s per deployment
in total, so about 3 800 times the learned model on the same single CPU core. This replaces the 290-650 s read from the
loaded-machine fit logs. Argument 1's draft is filled in.
**1 December 18:12: one extra B3-env two-candidate seed (s5) launched (user request, `queue_mix2_b3e_s5.sh`, log
`queue_mix2_b3e_s5.log`):** same recipe, then exact-label evaluations n 20/30/40/50 (`mfin_b3e_s5_n*`). Expected about
21:00-22:00. The add-on's AOR controls (b3m, b3em) launched 18:14 alongside (evaluation only).

**1 December 21:05: add-on AOR controls done (18:28, `aor_controls_summary.log`, 30 points, 5 seeds).** B3 two-candidate:
3.24 m, noise x199 (sd 6), zero x198, target order x1.00, full order x7.34 mean / x1.06 median; B3-env: 5.47 m, noise
x123 (sd 22, seed 4), zero x122, target order x1.00, full order x4.25 / x1.08. Same pattern as the single-candidate
finals (full order = canonical-frame flips in a few deployments, medians unchanged). B3-env seed 5 at epoch 21 of 24:
validation 4.38 m (s0-2 at epoch 20: 4.48-4.84; s4 7.47), i.e. tracking the good seeds.

**1 December 22:45: B3-env two-candidate seed 5 done (21:22).** Best validation 3.93 m (the best of the six seeds). Test,
exact labels, eval seed 0, same transits: n20 12.63, n30 4.69, n40 3.85, n50 3.62 m (90% coverage 0.95-0.94). So seed 4 was
a one-off: five of six seeds sit at 4.69-5.42 (n30) and 3.62-4.36 (n50), seed 4 at 7.59 / 6.68.
| Points | 6-seed mean | Seed median | s0-3 + s5 mean | Single candidate (5 seeds) | LS |
|---|---|---|---|---|---|
| 20 | 13.30 | 12.73 | 12.86 | 23.57 | 25.43 |
| 30 | 5.34 | 4.79 | 4.89 | 6.50 | 6.56 |
| 40 | 4.51 | 3.96 | 4.04 | 4.39 | 4.29 |
| 50 | 4.30 | 3.75 | 3.83 | 3.93 | 3.69 |
Table decision back to the user (recommendation: all six seeds reported, no seed dropped; seed 4 named as not converged
within the budget, flagged by its validation error).

**1 December 22:50: user decision, B3-env two-candidate reported with seeds 0, 1, 2, 3, 5 (seed 5 replaces seed 4), the same
way as B3.** `queue_mix2_b3e_swap.sh` (log `queue_mix2_b3e_swap.log`, launched 22:45) reruns the B3-env suite with those
seeds (tags `mfin_b3e5_*`; seed 5 at train_seed index 4; geometry keys s5_* renamed s4_*), then the AOR controls
(`aorc_b3em5`, `aor_controls_summary_b3em5.log`; `aor_controls_summary.py` gained the `b3em5` name). Seeds 0 / 1 reproduce
exactly (n20 12.68 / 12.64). Expected about 01:00-01:30 on 2 December.

**2 December 09:10: B3-env swap suite done (00:58); results in Current state (two-candidate add-on, B3-env table).** All
result runs planned for the paper are now in.
