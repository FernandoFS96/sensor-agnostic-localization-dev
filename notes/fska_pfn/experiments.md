# Training and evaluating the spectral PFN

## Reproduce the tone B2 reference

Use the surveyed ten-hydrophone array with a pinned layout, variable shallow-water propagation and the 201-sample tone record. The ordinary pass and the target come from different trajectories in the same deployment under the same channel option. Exact-fix evaluation takes the first ten points of the donor and scores all 50 target points. The existing split contains 3,200 training, 400 validation and 400 test deployments, each with six transits. The historical evaluator's pooled run scores 4,800 transits per evaluation seed. [Methods](../../paper_followup/methods.tex) · [Final training queue](../../scratch/context_diag/queue_final320_tone.sh)

Run the examples from the localization repository root in Bash. The following **existing** command exercises model loading, denormalization, split data and per-transit output before any spectral work. It selects one archived checkpoint and one evaluation draw. The full historical comparison averages three training seeds and three evaluation draws. On another machine set `PY` to an interpreter with the [repository requirements](../../requirements.txt) installed.

```bash
cd /home/fer/tesis/sensor-agnostic-underwater-localization
PY=/home/fer/miniconda3/envs/torch/bin/python
B2=data/pathD/hermite_distinct/processed/geometry_split
ARCHIVE=output/hydra/training/2026-11-27/PD_B_lean_win_d192_l6_f2_r320k_ln5/seed_0
RUNS=output/fska_pfn/b2_v1

"$PY" scripts/eval/eval_calibration.py \
  --data-dir "$B2" --models "softmax=$ARCHIVE/best.pt" \
  --n-ctx 10 --ctx-start first --eval-seeds 0 --cap-traj 6 \
  --save-per-transit --out-dir "$RUNS/archive_check"
```

Check against the matching seed and draw in the [historical evaluation log](../../scratch/context_diag/fin320_b2_n10.log). Its seed-0/draw-0 MAE is 1.30 m and its 90% coverage rounds to 0.966. For three-seed pooled summaries, the manuscript gives 1.30 m MAE and 96.7% coverage for nominal conditions. The archived best checkpoints for training seeds 1 and 2 live under the same run name dated `2026-11-28`. Reuse these as the full-budget softmax reference if their config and predictions match. An old short-budget checkpoint is a separate baseline. [Split and coverage tables](../../paper_followup/appendices.tex)

## Fit the calibration-attention variants

| Arm | Calibration attention | Question |
|---|---|---|
| `softmax` | Original learned Q/K/V attention | How well does the current PFN use the pass? |
| `stationary_rff` | Positive, shift-invariant Fourier kernel on projected queries and keys | How much does a learned stationary frequency distribution suffice? |
| `fska` | Learned bivariate frequencies, positive ELU features and spectral regularization | Does the proposed attention improve error or uncertainty? |
| `paired_offset` | Bivariate frequencies with the stationary arm's positivity rule | Which differences can be attributed to pairing when the positivity rule is held fixed? |

Use the first three arms for the operational comparison. Include the fourth when drawing a conclusion about the mechanism. Exact affinities, scaling and common projections are in the [implementation spec](implementation.md). Set the initial regularizer weight to 0.001 with the **mean** reduction defined there. If tuning is needed, use validation only. A modest pilot is 32 versus 64 pairs and weights 0, 0.0001 and 0.001. Record how many settings each arm received and the selection metric. The same step budget controls optimization exposure. Also report elapsed time and parameter counts, since the flows introduce additional work.

1. Run the numerical tests, then a short smoke and a single-seed validation pilot. Establish finite gradients, a reloadable checkpoint and useful calibration dependence. Exclude these exploratory fits from the final table.
2. Freeze the selected architecture, comparison arms, sampling rule and drift conditions before scoring the test pool. Use training seeds 0, 1 and 2 per full-budget arm and identical checkpoint selection. If investigating training on drifted donors, start a separate factorial comparison in which softmax gets the same drift exposure. The first experiment trains only on ordinary matched deployments.
3. Use the archived B2 recipe. Each transit receives a random window of 2–40 fixes, horizontal context-label noise with standard deviation drawn uniformly from 0–5 m, and exact target labels. The recipe uses rotations/reflections, receiver dropout probability 0.3 with at least three retained, and whole-context dropout 0.1. Use AdamW, weight decay 0.0001, gradient norm clip 1, batch size 48, learning rate 0.0003, ten warm-up epochs and cosine decay over 800 epochs (320k updates). Select `best.pt` by validation MAE. [Archived seed-0 config](../../output/hydra/training/2026-11-27/PD_B_lean_win_d192_l6_f2_r320k_ln5/seed_0/config.yaml) · [Manuscript training protocol](../../paper_followup/appendices.tex)

The following arguments reproduce the B2 model and training settings. The `ctx_kernel` and `spectral_*` keys in the second block are **new** keys to declare during implementation. The first block can be composed today. Use a fresh `RUNS` directory for a new experiment series.

```bash
common=(
  model=spatial_ctxreg "data.data_dir=$B2"
  data.max_train_geometries=null data.max_train_trajectories=null
  data.max_val_trajectories=null data.rot_aug=true
  data.context.per_sample=true data.context.calibration=true
  data.context.sample_mode=window data.sensor_drop.mode=bernoulli
  data.calib_label_noise_m=5 model.spatial.ctx_gate=true
  model.spatial.ctx_mode=attn model.spatial.ctx_share=true
  model.spatial.ctx_pool_layers=0 'model.spatial.ctx_attn_layers=[1,2,5,6]'
  model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2
  training.epochs=800 training.batch_size=48 training.lr=3e-4
  training.warmup_epochs=10 training.early_stop_patience=0 wandb.enabled=false
)
"$PY" scripts/train/train_np_geometry.py "${common[@]}" --cfg job
```

```bash
# Example full fit after implementation. Repeat with the selected arm and seed.
arm=fska
seed=0
dest="$RUNS/train/$arm/seed_$seed"
args=(
  "${common[@]}" "seed=$seed" "exp_name=b2_$arm"
  "hydra.run.dir=$dest" "model.spatial.ctx_kernel=$arm"
  model.spatial.spectral_pairs=32 model.spatial.spectral_flow_depth=3
  model.spatial.spectral_kl_weight=0.001 model.spatial.spectral_eval_seed=173
)
"$PY" scripts/train/train_np_geometry.py "${args[@]}" --cfg job
"$PY" scripts/train/train_np_geometry.py "${args[@]}"
```

Check `config.yaml`, `train_log.csv`, `last.pt` and `best.pt` in the output directory. Compare the resolved configs with the archived baseline, allowing for the new attention fields, seed and output naming. Report the actual steps and best epoch. A one-epoch smoke needs its own output directory and a shorter warm-up. A pilot with an abbreviated cosine schedule should be compared to other pilot arms on the same schedule.

## Make the evaluator support paired uncertainty analysis

The current evaluator reads validation and test into one pool. Add a `--split {val,test,pooled}` option with `pooled` as the backward-compatible default. Apply it in `load_pool` to both targets and alternate context data. In validation pilots load only validation deployments. The primary final estimate uses only the 400 test deployments. Optionally add a pooled reproduction column matching the manuscript. Pool choice changes the RNG sequence that selects donor trajectories, so pair the models **within the same invocation and pool**. [Evaluator and output schema](../../scripts/eval/eval_calibration.py)

Extend `--save-per-transit` where `mu`, `var` and `yt` are already in physical units. Keep the existing MAE field for historical comparisons. Add horizontal Euclidean MAE as `mean_t ||mu_xy-y_xy||₂` and identify which metric is used in each table. The current harness computes its historical MAE over all supplied output coordinates. Save the following per transit:

- The count of scored points and counts inside each 50%, 90% and 95% horizontal ellipse. Let `r² = Σ_i (y_i-μ_i)²/v_i` for `i=x,y`; count a hit when `r² ≤ -2 log(1-p)`.
- Mean physical joint horizontal NLL per target, `mean_t 0.5 * Σ_i [log(2πv_i) + (y_i-μ_i)²/v_i]`. Also save the mean nominal-90% ellipse area, `mean_t π * 4.60517 * sqrt(v_x v_y)`, in m². This separates uncertainty calibration from simply increasing variance.
- Keep pool, geometry ID, target trajectory, channel option, evaluation draw and model label. Save the actual training seed or a mapping from model-list index to seed. Save donor trajectory and donor deployment, window start, condition and evaluation configuration. In foreign-donor mode carry the actual donor ID from the pairing routine. Assert distinct donor/target trajectories and equal deployment for ordinary calibration.

Regression-check pooled runs with the archived checkpoint after these additions. Existing MAE and coverage should agree to the displayed precision. Sum the new per-transit hits and counts and recompute the existing coverage. Test that selecting `test` yields 400 unique deployments, disjoint from validation, and no training IDs.

## Run nominal and drifted calibration

Use the original B2 split as the **target** in every condition. For drift, `--ctx-data-dir` replaces only the donor acoustics. The evaluator looks up the same donor by deployment, trajectory and channel option and verifies the positions and layout against the original. Check the original and regenerated split manifests and donor IDs before interpreting differences. The existing drift copies hold the required processed validation and test data. [Drift generation and checks](../../scratch/context_diag/queue_drift_split_cpu.sh)

| Condition | Donor directory under `data/drift/` | Purpose |
|---|---|---|
| Ordinary nominal | Use original donor, omit `--ctx-data-dir` | Nominal accuracy and uncertainty |
| Regenerated control | `pathD_d0` | Quantify any change introduced by regeneration alone |
| **Primary drift** | `pathD_h1` | Depth offset ±1 m, sound speed fixed |
| Larger depth shift | `pathD_h3` | Dose response at ±3 m |
| Sound-speed shifts | `pathD_c3`, `pathD_c10` | ±3 and ±10 m/s with fixed depth |
| Combined shifts | `pathD_d3h1`, `pathD_d10h3` | Joint sound-speed and depth offsets |

The examples below use the proposed `--split` option after implementation. Each label occurs once per training seed, in matching order across arms. The historical softmax uses the two date directories described above. If you train it anew, use the same path pattern as the other arms.

```bash
models=()
for seed in 0 1 2; do
  day=2026-11-28
  if [[ "$seed" == 0 ]]; then day=2026-11-27; fi
  models+=("softmax=output/hydra/training/$day/PD_B_lean_win_d192_l6_f2_r320k_ln5/seed_$seed/best.pt")
  for arm in stationary_rff fska; do
    models+=("$arm=$RUNS/train/$arm/seed_$seed/best.pt")
  done
done
evaluation=(
  --data-dir "$B2" --models "${models[@]}" --split test
  --n-ctx 10 --ctx-start first --eval-seeds 0,1,2
  --cap-traj 6 --batch 64 --save-per-transit
)
"$PY" scripts/eval/eval_calibration.py "${evaluation[@]}" \
  --out-dir "$RUNS/test/nominal"
for tag in d0 h1 h3 c3 c10 d3h1 d10h3; do
  "$PY" scripts/eval/eval_calibration.py "${evaluation[@]}" \
    --ctx-data-dir "data/drift/pathD_$tag/hermite_distinct/processed/geometry_split" \
    --out-dir "$RUNS/test/$tag"
done
```

For a paper-protocol reproduction the three archived softmax models give about 1.30 m / 96.8% coverage on pooled `d0`, 3.60 m / 22.5% on `h1` and 10.00 m / 1.5% on `h3`. Use these as checks of units and donor direction. Test-only values may differ. To assess the contribution of the stale pass, repeat the nominal and primary drift runs with empty context and score the same targets. On a surveyed array the empty-context prediction should be identical across donor conditions. [Archived d0 results](../../output/eval_paper/context_diag/fin320_b2_drift_d0_n10/results.csv) · [Archived h1 results](../../output/eval_paper/context_diag/fin320_b2_drift_h1_n10/results.csv) · [Archived h3 results](../../output/eval_paper/context_diag/fin320_b2_drift_h3_n10/results.csv)

### Controls that distinguish shortcuts from calibration

- Sweep 0, 1, 10 and 40 valid fixes. For zero use `--n-ctx 0` in the standard evaluator without `--controls` or `--score-after-ctx`; the constant-context-position control would take the mean of an empty window. One and zero fixes probe extrapolation from the ordinary 2–40-fix training windows. Report the trained no-context regressor separately from hiding context at evaluation.
- Use `--foreign-donor` on nominal B2, and shuffle **only** the source labels across fixes within the same pass using [ctx_controls.py](../../scratch/context_diag/ctx_controls.py) as a reference. Keep original target/donor assignments for the label shuffle. A joint permutation of fix records and labels tests order invariance and preserves their correspondence. If comparing valid and foreign contexts pointwise, draw the target manifest once and replace only donors; the existing foreign branch uses the pairing RNG differently.
- At ten valid fixes use `--controls` for noise and zero target acoustics and target/context reordering. Keep the resulting errors relative to intact input. A kernel can improve drift performance by ignoring the entire pass, which the nominal/empty and foreign-context comparisons will expose.
- Repeat exact-fix nominal evaluation with `--label-noise 2` and `5` (metres per axis), then with `--drop 3`, `5` and `7` (number of unavailable receivers). Change one setting at a time. Fix the evaluation batch size, seed and target order for each paired comparison because several perturbations are seeded by batch offset.

## Estimate differences and report the decision

1. Verify complete one-to-one pairing before computing differences. A comparison row is indexed by condition, pool, training seed, evaluation draw, geometry ID, channel option and target trajectory. Match donor/window as well for cross-model comparisons. Require the exact same key sets and point counts. Separate single fits from optional ensembles.
2. For each deployment average paired differences across its transits, draws and training seeds. For each metric report the mean across deployments and a 95% interval obtained by resampling deployments with replacement (2,000 replicates, fixed bootstrap seed). Resample the same deployment indices jointly across models and conditions. Preserve all nested measurements on each draw. Also report each training seed's result and the across-seed spread. This interval describes deployment variation conditional on the fitted models. [Manuscript statistical protocol](../../paper_followup/appendices.tex)
3. The primary accuracy comparison is horizontal MAE for FSKA minus softmax at `h1` (negative favors FSKA). Report the nominal difference alongside it. Quantify drift sensitivity as the paired difference of differences, `(FSKA_h1 − FSKA_d0) − (softmax_h1 − softmax_d0)`. Give the FSKA–stationary comparison on the same deployments. If a smaller drift penalty arises from worse nominal performance, the absolute-condition table will show it.
4. Report 90% coverage, absolute deviation from 90%, horizontal NLL and ellipse area under nominal, `d0`, `h1` and `h3`. For uncertainty intervals on coverage, recompute from hits and counts within each bootstrap draw. Inspect both directions of depth drift if the manifests permit it. Use mean error plus the deployment median and 90th percentile to distinguish a broad improvement from a small number of avoided failures.
5. Record trainable parameters (block and model), peak training memory, time per update and full-transit inference time. For latency use ten fixes, 50 targets, batch sizes 1 and 64, fixed spectral draws and `eval()` in inference mode. Warm up first, synchronize CUDA around timed calls, and report hardware, dtype, repetitions and median. If profiling the cached key/value summaries separately, label which costs were included. [Existing timing procedure](../../scratch/context_diag/timing_inference.py)

For publication, one row per arm and condition should give deployment count, seeds, MAE in metres, paired difference and interval, 90% coverage, mean ellipse area and NLL. A lower error with rapidly expanding ellipses supports an accuracy improvement but weakens a claim about uncertainty quality. Comparable stationary and FSKA results support the usefulness of the tested Fourier construction without identifying a benefit specific to nonstationarity. If deployment intervals span practically important improvements and degradations, report that uncertainty. Choose any application-specific tolerance for nominal MAE before inspecting test results.

## Receiver self-attention and transfer

For the receiver-only experiment, use the B1 no-context regressor as both baseline and challenger. The published front-end diagnostic uses raw records, centroid-relative raw coordinates, six layers, width 256, **both** B1 channel settings and target points 11–50. Its baseline is about 3.01 m. The final calibrated B1 headline instead scores a different recipe on all targets. Reproduce the diagnostic using the `raw` configuration of the [acoustic regressor](../../scripts/eval/acoustic_regressor.py), add the spectral option to its receiver attention, and compare the same target IDs, seeds and scoring window. Preserve the readout token, tokenizer, feed-forward layers, augmentation and coordinate frame. Report interpolation and extrapolation separately along with total MAE. A deployment-level B1 follow-up can also use `spatial_ctxreg` with `ctx_gate=false`; give that experiment its own matched softmax baseline. [Encoder results and protocol](../../paper_followup/results.tex) · [Raw regressor runs](../followup_status.md)

The B1 diagnostic has its own trainer and loss. Inside `SensorSetRegressor`, give each receiver layer the selected attention module and retain its original prenorm, residual, activation and feed-forward operations. In `train`, add the spectral penalty to the existing Euclidean position loss for spectral runs. Keep 80,000 steps, batches of 2,048 **points**, the OneCycle learning-rate schedule and the default zero training-time receiver dropout used by this diagnostic. Use the same raw feature cache for every arm. The original CLI below reproduces the softmax setup. After adding a proposed `--receiver-kernel` option, repeat the training line with `--receiver-kernel fska` or `stationary_rff`, a unique output directory per arm and seed, and identical optimization settings. These mean-only runs measure localization error. The B2 PFN experiment above measures uncertainty. [Historical B1 ablation recipe](../../scratch/acoustic/run_frontend_ablation.sh)

```bash
B1=data/pfn10kd/hermite_distinct/processed/geometry_split
B1OUT=output/fska_pfn/b1_receiver_v1
B1CACHE="$B1OUT/raw_cache"
"$PY" scripts/eval/acoustic_regressor.py extract --data-dir "$B1" --cache "$B1CACHE"
"$PY" scripts/eval/acoustic_regressor.py train --data-dir "$B1" --cache "$B1CACHE" \
  --feat raw --steps 80000 --batch 2048 --d 256 --layers 6 --seed 0 \
  --loss euclid --frame centroid --pos-code raw --aug rot \
  --out-dir "$B1OUT/softmax/seed_0"
```

After B2, a B1+B2 confirmation tests calibration transfer with both changing layouts and changing propagation. Chirp B2 tests whether the effect persists when the receiver inputs retain absolute range. Train each on its original benchmark schedule and keep the kernel design selected on B2. For B3/B3-env, retain the two-candidate geometry estimator and its detached coordinates and spreads. Compare downstream localizers with the same geometry checkpoint and donor data. These extensions answer different questions from the primary surveyed-array drift experiment.
