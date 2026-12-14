# FSKA in the B1 receiver encoder at the historical 80k budget (10 Dec 2026)

Follow-up to the 40k pilot (`receiver_b1_pilot.md`). Tone B1 no-context regressor, validation only, training seed 0.

## Answers

**Did the extra training narrow or reverse the FSKA gap?** It narrowed it slightly but did not reverse it.
- Simplified FSKA (A) minus simplified softmax (B) was +0.223 m [+0.173, +0.266] at 40k and is +0.170 m [+0.143, +0.197] at 80k.
- The change in the gap is −0.053 m [−0.096, −0.010]. Relative to the error level, the gap barely moved: A was 6.0% worse than B at 40k and is 5.2% worse at 80k.
- A is still worse than B on 90% of validation deployments, on both interpolation and extrapolation layouts.

**Did FSKA offer a better size–accuracy trade-off than narrowing softmax?** No.
- C narrows the standard softmax PFN's feed-forward width to 857, which gives it the same parameter count as A's compact form (within 54).
- A is 0.336 m worse than C [+0.296, +0.384] and worse on 96% of deployments. It also has 13.6% more trained parameters than C.
- B, with 15% fewer parameters than C, also beats A.
- C costs nothing measurable against the archived full-width model: +0.008 m [−0.035, +0.038] with 10.4% fewer parameters.

**Decision rule.** The seed-0 A−C interval lies entirely above zero. As planned, the study stops after the three primary runs.
- There was no seed-1 replication and no compact-flow conversion or benchmark.
- There was no sweep, and the test split was not touched.

All intervals are 95% paired deployment-bootstrap intervals, conditional on training seed 0. They do not include seed variation. Positive values mean the first arm is worse.

## What was trained, calculated and measured

- **Trained in this follow-up**, all from scratch with seed 0 and 80,000 updates:
  - A, simplified FSKA (`--attn fska --proj fixed`): the pilot's architecture, dense flow;
  - B, simplified softmax (`--attn softmax --proj fixed`);
  - C, standard softmax with learned Q/K/V, width 256, 8 heads, 6 layers and inner feed-forward width 857 instead of 1,024 in all six layers (`--attn softmax --proj learned --ffn-width 857`).
- **Reused, not retrained:**
  - A40 and B40, the 40k pilot checkpoints of the same A and B architectures;
  - S80, the archived 80k standard softmax at seed 0 (`output/eval_paper/baselines/b1/acoustic_raw.pt`), re-scored here on the same validation transits as a reference.
- **Calculated, not built:** A's compact parameter count (4,409,570). No compact FSKA model was built, converted or trained.
- **Runtimes measured in this follow-up:** none under controlled conditions. The three arms trained concurrently on one GPU, so their wall-clock times are not timings (A 169 min, B 68 min, C 114 min).
  - The trainer recorded each process's peak allocated GPU memory, which is not affected by sharing: A 3.95 GiB, B 1.46 GiB, C 1.51 GiB.
- **Runtimes measured in the pilot** (9 Dec, idle RTX 5080, median of 30 repetitions):

  | architecture | evaluation forward, 8,192 points [ms] | training step [ms] | peak memory [GiB] |
  |---|---|---|---|
  | A, simplified FSKA (dense flow) | 109.0 | 70.2 | 3.99 |
  | B, simplified softmax | 50.0 | 15.5 | 1.51 |
  | full-width standard softmax | 55.9 | 29.7 | 1.63 |

  These are the A and B architectures; their 80k weights do not change runtime.
- **C was not timed.** Compact FSKA's runtime is unknown.

## Results

Validation set: 1,000 deployments (500 interpolation and 500 extrapolation layouts), 6 transits each. Horizontal MAE in metres over target points 11–50, using the final checkpoints.

| model | trained parameters | compact parameters (calculated) | MAE [95%] | interpolation | extrapolation | median point | 90th pct point |
|---|---|---|---|---|---|---|---|
| **A** simplified FSKA, 80k | 5,008,610 | 4,409,570 | 3.426 [3.234, 3.647] | 2.539 | 4.312 | 1.38 | 7.42 |
| **B** simplified softmax, 80k | 3,739,394 | same | 3.256 [3.069, 3.476] | 2.378 | 4.133 | 1.25 | 7.08 |
| **C** standard softmax, FFN 857, 80k | 4,409,624 | same | 3.090 [2.929, 3.281] | 2.248 | 3.931 | 1.14 | 6.87 |
| A, 40k pilot | 5,008,610 | 4,409,570 | 3.928 [3.710, 4.183] | 2.985 | 4.871 | 1.73 | 8.22 |
| B, 40k pilot | 3,739,394 | same | 3.705 [3.485, 3.971] | 2.800 | 4.611 | 1.59 | 7.79 |
| *S80 reference: archived standard softmax, FFN 1,024, 80k* | 4,923,650 | same | 3.082 [2.910, 3.288] | 2.229 | 3.935 | 1.14 | 6.79 |

Paired differences use the same 2,000 resampled deployment sets for every model and contrast within a group, drawn as in the pilot. The last column is the share of deployments where the first arm is better.

| paired difference [m] | all | interpolation | extrapolation | first arm better |
|---|---|---|---|---|
| A80 − B80, FSKA gap at 80k | +0.170 [+0.143, +0.197] | +0.161 [+0.144, +0.182] | +0.179 [+0.127, +0.231] | 10% |
| A40 − B40, FSKA gap at 40k | +0.223 [+0.173, +0.266] | +0.186 [+0.166, +0.210] | +0.260 [+0.152, +0.351] | 13% |
| change in the gap, (A80 − B80) − (A40 − B40) | −0.053 [−0.096, −0.010] | −0.024 [−0.048, +0.002] | −0.082 [−0.163, +0.010] | 61% |
| **A80 − C80**, FSKA vs parameter-matched softmax | **+0.336 [+0.296, +0.384]** | +0.291 [+0.268, +0.315] | +0.380 [+0.307, +0.466] | 4% |
| B80 − C80 | +0.166 [+0.131, +0.213] | +0.130 [+0.115, +0.144] | +0.202 [+0.135, +0.285] | 16% |
| A80 − A40, gain from the budget | −0.503 [−0.552, −0.461] | −0.446 [−0.479, −0.415] | −0.560 [−0.648, −0.483] | 99% |
| B80 − B40, gain from the budget | −0.450 [−0.517, −0.403] | −0.422 [−0.452, −0.395] | −0.478 [−0.602, −0.393] | 99% |
| C80 − S80, narrowing the feed-forward | +0.008 [−0.035, +0.038] | +0.019 [+0.008, +0.032] | −0.003 [−0.088, +0.057] | 44% |

Reading:
- **Both arms gained about half a metre from the doubled budget.** FSKA gained 0.053 m more, which is where the narrowing comes from.
- **The narrowing is uncertain within each layout group.** The overall interval excludes zero only narrowly, and each group's interval includes zero.
- **Closing the gap by more training is unlikely on this evidence.** A 0.05 m narrowing per doubling, against a remaining 0.17 m gap, points that way. That is an extrapolation from two budgets, not a measurement.
- **Model size versus accuracy, at seed 0:**
  - B: 3.74 M, 3.26 m.
  - C: 4.41 M, 3.09 m.
  - S80: 4.92 M, 3.08 m.
  - A: 4.41 M compact and 5.01 M trained, 3.43 m.
  - A is worse than both softmax arms, even when counted at its compact size.

**Secondary, unpaired.** This is the trainer's automatic robustness pass: all 50 points, every validation transit, perturbation seed 1234 (`runs/results_*_robust.csv`). No arm was trained with sensor dropout.

| arm | intact | sensor position error 2 m | 5 m | 3 receivers removed | 5 removed | 7 removed |
|---|---|---|---|---|---|---|
| A | 3.35 | 4.91 | 9.04 | 41.6 | 110.9 | 222.6 |
| B | 3.17 | 4.81 | 9.03 | 15.1 | 37.7 | 124.6 |
| C | 3.01 | 4.74 | 9.09 | 14.1 | 28.1 | 92.9 |

FSKA's fragility to missing receivers, seen in the pilot, persists at 80k.

## Parameter accounting

| | A | B | C |
|---|---|---|---|
| trainable parameters, as trained | 5,008,610 | 3,739,394 | 4,409,624 |
| flow entries that cannot affect the output | 599,040 | – | – |
| compact count (calculated) | 4,409,570 | 3,739,394 | 4,409,624 |
| difference from C | +598,986 trained, −54 compact | −670,230 | – |
| fixed buffers (not parameters) | 393,216 fixed V + 98,304 stored evaluation draws | 393,216 fixed V | none |
| checkpoint file | 22.1 MB | 16.6 MB | 17.7 MB |

- **Dead flow entries.** In each RealNVP coupling layer (dimension 64, hidden width 32), the conditioning mask zeroes the inputs of the 32 free coordinates and discards the outputs of the 32 conditioning coordinates.
  - The first-layer weight rows, last-layer weight columns and last-layer biases attached to those coordinates are therefore dead in both the s and t networks: 4,160 entries per head per coupling layer.
  - Across 8 heads, 3 couplings and 6 layers, that is 599,040 entries.
  - A test confirms that they receive zero gradient and that perturbing them leaves the output unchanged.
- **The compact count is calculated.** The dense model is what was trained and what the runtimes describe.
- **Width 857 for C.** Narrowing the feed-forward from 1,024 to 857 in all six layers removes 6 × 167 × (2 × 256 + 1) = 514,026 parameters from the 4,923,650 standard model. Only the feed-forward weights change.

## Learning curves

![Held-out MAE during training](../../output/fska_pfn/b1_receiver_80k/analysis/learning_curves.png)

- **What the curves show.** The trainer's logged MAE on the first 1,000 validation transits (points 11–50, mean over transits). It is the same subset and metric for all runs:
  - 80k runs: logged every 2,500 updates;
  - 40k pilot runs: logged every 5,000 updates.
- **Not the table's scores.** The tables above are averaged per deployment over all 6,000 validation transits.
- **Check.** Each run's last logged value equals its final checkpoint's MAE on that subset, within the two-decimal rounding of the pilot's logs.
- **The schedules differ.** At 40k updates the 80k runs are mid-schedule, with a high learning rate. Compare curve ends, not the curves at equal step counts.
- **End values on the subset:**
  - A 4.07, B 3.87, C 3.62; the S80 reference is 3.57;
  - the 40k pilot ended at A 4.67 and B 4.31.
- **Shape.** Mid-training orderings cross several times; at 42.5k A was briefly 0.06 m below B. From 45k updates on, C ≤ B ≤ A at every logged point.
- **Spectral penalty.** A's spectral penalty fell to 0.0036 at 80k.

## Matched conditions and checks

- **Recipe.** As in the pilot:
  - 201-sample raw records, centroid frame (scale 100 m), rotation and reflection augmentation;
  - Euclidean loss, AdamW 3×10⁻⁴ with weight decay 10⁻⁴, gradient clip 1, batch 2,048;
  - bf16 training and float32 evaluation, final checkpoint;
  - FSKA m = 32, flow 3 × 32, penalty 10⁻³.
- **Budget.** 80,000 updates with a fresh OneCycle schedule: 5% warm-up (4,000 updates), learning rate annealed to the end. The 40k runs were not extended.
- **Same minibatches and augmentations.** The trainer logs a step-weighted checksum of minibatch indices, targets and augmented positions every 2,500 updates. All 32 checkpoints are identical across A, B and C, although C has different tensor shapes.
  - This holds because the models are built on the CPU and training draws nothing else from the CUDA generator; a test checks this.
  - FSKA's spectral draws come from separate per-layer generators.
- **Initialization.** A and B copy their shared weights from the same seed-0 standard encoder. C draws its own: from its first feed-forward layer onward, its random initialization differs from A and B's because the shapes differ. The A−C contrast therefore includes an initialization difference, as any architecture change does.
- **Evaluation path.** C, like S80 and every historical standard model, is scored through PyTorch's fused inference path, which uses tanh-approximate GELU. A and B use exact GELU. The pilot measured this effect at 3×10⁻⁴ m.
- **Alignment.** All six predictions (A80, B80, C80, A40, B40, S80) were checked to cover the same 6,000 validation transits in the same order: deployment ID, channel setting, transit index, pool and layout group. Every pool is validation.
- **Tests: 76 pass**, the pilot's 68 plus 8 in `tests/test_receiver_ffn_width.py`. They cover:
  - default models unchanged without `--ffn-width` or with 1,024;
  - the width applied to all six layers and nothing else;
  - the expected counts;
  - dead flow entries;
  - checkpoint round trips, with the width read back from the checkpoint;
  - an unchanged CUDA random state for all three arms.
- **End-to-end reload.** After training, the C checkpoint was reloaded through the `eval` stage without `--ffn-width`. The loader read width 857 from the checkpoint, and the robustness table reproduced the training run's table exactly.
- **Code snapshot.** The working tree that trained the runs (git `1a5692f` plus uncommitted changes) is snapshotted in `output/fska_pfn/b1_receiver_80k/code/` and was unchanged at the end of the runs.

## Limitations

- **One training seed.** The intervals reflect only variation across validation deployments. The one available seed pair for this recipe (standard softmax at 80k) differs by 0.012 m, far below the 0.34 m A−C gap. FSKA arms might vary more, but not by enough to reach zero without a large seed effect.
- **The S80 reference is an archived run** with the same recipe and seed. Its minibatch stream was not fingerprinted, so C80 − S80 is a reference, not a controlled contrast.
- **One FSKA configuration**, the documented defaults. The test split remains closed.

## Reproduction

From `/home/fer/tesis/sensor-agnostic-underwater-localization`:

```bash
PY=/home/fer/miniconda3/envs/torch/bin/python
R=output/fska_pfn/b1_receiver_80k
CACHE=output/fska_pfn/b1_receiver_v1/raw_cache      # the pilot's validation + training cache (read only, no test pool)

# parameter audit (no data needed)
{ $PY scripts/eval/acoustic_regressor.py audit --cache none --feat raw --attn fska --proj fixed | tail -1
  $PY scripts/eval/acoustic_regressor.py audit --cache none --feat raw --attn softmax --proj fixed | tail -1
  $PY scripts/eval/acoustic_regressor.py audit --cache none --feat raw --attn softmax --proj learned --ffn-width 857 | tail -1
} > $R/parameter_audit.jsonl

# tests (GPU; 76 tests)
$PY -m unittest tests.test_spectral_attention tests.test_fska_integration tests.test_attn_selection \
    tests.test_receiver_fska tests.test_receiver_ffn_width

# smoke run, 300 updates per arm (checksums compared at 100/200/300), e.g. C:
$PY scripts/eval/acoustic_regressor.py train --cache $CACHE --feat raw --steps 300 --log-every 100 --seed 0 \
    --attn softmax --proj learned --ffn-width 857 --split val --save-per-transit \
    --tag smoke_softmax_learned_ffn857 --out-dir $R/smoke

# the three 80k arms, seed 0, concurrently (launched 10 Dec 09:43:58; finished 10:52, 11:38, 12:33; all exit 0)
setsid nohup scratch/fska_pfn/queue_b1_receiver_80k.sh > $R/queue.log 2>&1 &
# which runs, per arm:
$PY scripts/eval/acoustic_regressor.py train --cache $CACHE --feat raw --steps 80000 --log-every 2500 --seed 0 \
    <--attn fska --proj fixed | --attn softmax --proj fixed | --attn softmax --proj learned --ffn-width 857> \
    --split val --save-per-transit --tag b1rx80k_<fska_fixed|softmax_fixed|softmax_learned_ffn857> --out-dir $R/runs

# analysis (validation only); the paired script writes reference_S80.npz, which the curves script reads
$PY scratch/fska_pfn/b1_receiver_80k_paired.py
$PY scratch/fska_pfn/b1_receiver_80k_curves.py

# checkpoint reload check (width read from the checkpoint)
$PY scripts/eval/acoustic_regressor.py eval --cache $CACHE --feat raw --seed 0 --attn softmax --proj learned \
    --split val --ckpt $R/runs/acoustic_raw_b1rx80k_softmax_learned_ffn857.pt \
    --tag b1rx80k_softmax_learned_ffn857 --out-dir <scratch dir>

# not run (the decision rule did not trigger it): seed-1 replication of A and C
# SEED=1 ARMS="fska_fixed softmax_learned_ffn857" setsid nohup scratch/fska_pfn/queue_b1_receiver_80k.sh > $R/queue_s1.log 2>&1 &
```

## Outputs

Everything is under `output/fska_pfn/b1_receiver_80k/`. The pilot's `output/fska_pfn/b1_receiver_v1/` was read only.

| path | content |
|---|---|
| `parameter_audit.jsonl` | audit of A, B, C, including `model_compact` |
| `smoke/` | 300-update runs of the three arms and their logs |
| `queue.log`, `logs/train_<arm>_s0.log` | launch, exit codes, training logs with checksums |
| `code/` | the trainer diff and model sources that trained these runs |
| `runs/acoustic_raw_b1rx80k_<arm>.pt` | final 80k checkpoints |
| `runs/per_transit_acoustic_raw_b1rx80k_<arm>.npz` | per-transit point errors (6,000 × 50) with deployment ID, channel setting, transit, pool, layout group |
| `runs/run_acoustic_raw_b1rx80k_<arm>.json` | arguments, parameter audit, logged curve and checksums, wall-clock (concurrent), peak memory |
| `runs/results_*.csv`, `runs/results_*_robust.csv` | trainer summary rows; robustness pass |
| `analysis/paired.{md,csv,json}` | the results and paired tables above |
| `analysis/reference_S80.npz` | S80 re-scored on the same validation transits |
| `analysis/learning_curves.{png,pdf,json}` | the figure and its data |

New or changed code:
- `scripts/eval/acoustic_regressor.py`: `--ffn-width`, width read back from checkpoints in `eval`, and the batch checksum and logged curve in `train`.
- `src/models/receiver_attn.py`: `flow_dead_entries` and the compact count in `parameter_audit`.
- `tests/test_receiver_ffn_width.py`.
- `scratch/fska_pfn/queue_b1_receiver_80k.sh`, `b1_receiver_80k_paired.py`, `b1_receiver_80k_curves.py`.
