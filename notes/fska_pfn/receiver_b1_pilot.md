# FSKA in the B1 receiver encoder: matched validation pilot (9 Dec 2026)

**Question.** In the tone B1 no-context regressor, the receiver encoder uses self-attention across the readout token and the 10 receiver tokens. Can a learned spectral kernel (FSKA) keep localization accuracy on unfamiliar surveyed layouts when the learned query/key projections are removed and the value projection is fixed?

**Answer in one line.** No. The simplified FSKA arm is 0.56 m worse than standard softmax (95% interval [+0.52, +0.61] m, validation, seed 0). It is also 0.22 m worse than simplified softmax. It is not smaller than standard softmax (+1.7% trainable parameters), and it is about 2× slower to evaluate and 4× slower to train. The only result in FSKA's favour is a negative interaction: removing the projections costs FSKA 0.20 m and softmax 0.34 m. FSKA's receiver attention is almost uniform, so it had less selectivity to lose.

## 1. Design

There are two factors, each with two levels, so four arms. All arms share the readout token, the MLP tokenizer, centroid-relative raw coordinates, pre-norm residual layers, the GELU feed-forward of width 4d, layer norms, masks and the output head.

| | Learned Q/K/V | Q/K removed, V fixed |
|---|---|---|
| **softmax** | standard arm (`nn.TransformerEncoder`, unchanged) | Q = K = heads of the pre-normalized token embedding; V = x W_V with W_V fixed orthogonal; scores q·k/√d_h |
| **FSKA** | learned Q/K/V; FSKA kernel | as simplified softmax, with the FSKA kernel |

- **Output projection.** Learned in every arm and initialized from the same tensor.
- **Fixed V** (`src/models/receiver_attn.py: fixed_orthogonal`):
  - One 256×256 matrix per layer, from the QR decomposition of a seeded Gaussian matrix, with signs fixed by diag(R).
  - Seed `derive_seed(value_seed=0, 0xF1ED, layer)`. It is stored as a buffer, has no bias and is never trained.
  - Both simplified arms use the same matrices. The column blocks give the 8 heads mutually orthogonal value subspaces.
- **FSKA kernel** (`src/models/spectral_attn.py`, the paired-frequency flow of the FSKA paper, §§3.3–3.4):
  - m = 32 frequency pairs per head, so 64 features. Head width d_h = 32.
  - Phase u = x·w/√d_h in radians.
  - Features f = [cos u_a + cos u_b, sin u_a + sin u_b]/(2√m), followed by the positive map ELU(f)+1.
  - Factorized normalized aggregation, computed in float32 outside autocast.
- **Flow and prior.**
  - Per-head RealNVP flow on the 64-dimensional pair (w_a, w_b): 3 coupling layers, hidden width 32, scale bound 2.
  - Prior: a trainable 10-component diagonal Gaussian mixture with s.d. floor 0.01.
  - Both FSKA arms use the same flow and prior.
  - Spectral penalty: mean over layers of mean(log q(w) − log p(w)), weight 10⁻³.
- **Draws.**
  - Training draws fresh base noise on every forward pass from a per-layer generator.
  - Evaluation uses a stored buffer `eval_noise` (seed 173 with the layer index). Evaluation is therefore deterministic, and the draw is saved in the checkpoint.
- **Initialization and loss.**
  - Every arm first builds the standard encoder from the global RNG, exactly as a standard run does. The custom layers then copy its norms, feed-forward weights, output projection and (in the learned-projection arm) input projection.
  - New tensors (flows, priors, fixed V, draws) come from their own generators. The global RNG state, and so the training minibatches and the rotation augmentation, are identical across arms. A test checks this.
  - The residual branches are not zero-initialized, as in the historical recipe.
  - Loss: Euclidean distance in network units, plus the spectral penalty in the FSKA arms.
- **Code.**
  - `scripts/eval/acoustic_regressor.py`: new options `--attn {softmax,fska}`, `--proj {learned,fixed}`, `--spectral-*`, `--value-seed`, `--split val` and `--save-per-transit`, and a new `audit` stage.
  - `src/models/receiver_attn.py`: `ReceiverAttention`, `ReceiverLayer`, `parameter_audit`.

**Default path.** `--attn softmax --proj learned`, the default, builds the original `nn.TransformerEncoder` with unchanged state-dict keys. The archived checkpoints load strictly and reproduce the HEAD code's predictions bit for bit (tests below).

**PyTorch inference path.** In evaluation mode with gradients off, `nn.TransformerEncoderLayer` takes a fused inference path that uses the **tanh-approximate GELU**; training uses exact GELU. This was confirmed in PyTorch 2.12.1, where it agrees with a manual tanh-GELU layer to 9×10⁻¹⁰.
- The standard arm, and every historical evaluation of this regressor, is scored through that path. The three `ReceiverLayer` arms are trained and scored with exact GELU.
- On this pilot's standard arm the difference changes validation MAE by 3×10⁻⁴ m, which is negligible next to every contrast below.
- The saved scores of the standard arm keep the historical path. The uniform-weight intervention (§5.4) runs every arm through `ReceiverLayer`.

## 2. Parameter audit (recorded before training)

`acoustic_regressor.py audit`, saved to `output/fska_pfn/b1_receiver_v1/parameter_audit.jsonl`. All columns are trainable parameters, except the last one, which is fixed buffer values (not trained, but stored in the checkpoint).

| arm | whole model | receiver encoder | attention modules | Q/K/V | output proj. | flows | priors | rest of encoder (FFN, norms, tokenizer, readout) | fixed V buffers |
|---|---|---|---|---|---|---|---|---|---|
| softmax | 4,923,650 | 4,856,832 | 1,579,008 | 1,184,256 | 394,752 | 0 | 0 | 3,277,824 | 0 |
| softmax, Q/K removed + fixed V | 3,739,394 | 3,672,576 | 394,752 | 0 | 394,752 | 0 | 0 | 3,277,824 | 393,216 |
| FSKA | 6,192,866 | 6,126,048 | 2,848,224 | 1,184,256 | 394,752 | 1,207,296 | 61,920 | 3,277,824 | 0 |
| FSKA, Q/K removed + fixed V | **5,008,610** | 4,941,792 | 1,663,968 | 0 | 394,752 | 1,207,296 | 61,920 | 3,277,824 | 393,216 |

The output head has 66,818 parameters in every arm.

**Recorded before training: simplified FSKA is larger than baseline softmax**, by 84,960 trainable parameters (+1.7%). Removing Q/K/V saves 1,184,256 parameters. The six per-layer flows and priors add 1,269,216 back.

## 3. Tests

The new file is `tests/test_receiver_fska.py` with 13 tests. Together with the existing spectral, integration and selection tests, 68 tests pass on GPU (`Ran 68 tests ... OK`, 9 Dec 2026, after the pilot).

| Requested check | Test |
|---|---|
| default path loads an existing B1 checkpoint and reproduces its predictions | `test_default_arm_is_the_original_encoder`; `test_default_path_reproduces_the_archived_b1_checkpoint`. Archived `acoustic_raw_s1.pt` (strict) and `acoustic_raw.pt` (with a `body.` prefix remap) give bit-identical outputs to `git archive HEAD` code on the first 2,048 validation points |
| joint receiver permutation invariance | `test_joint_receiver_permutation` (positions and records permuted together, all four arms) |
| masking of missing receivers | `test_missing_receivers_are_ignored` (masked receivers' content has no effect) |
| readout token validity | `test_readout_is_always_a_valid_key` (readout kept as a key when receivers are masked; finite outputs) |
| fixed V orthogonal and immutable | `test_orthogonal_and_immutable` (VᵀV = I, head blocks mutually orthogonal, buffer not a parameter, unchanged by an optimizer step, identical in both simplified arms) |
| dense vs factorized outputs and gradients | `test_dense_and_factorized_agree_with_gradients` (float64) |
| fixed evaluation draws | `test_fixed_evaluation_draws` (same evaluation output twice; training draws change) |
| checkpoint round trips | `test_checkpoint_round_trip` (state dict including `eval_noise` and `w_value`) |
| localization loss reaches the flow with the penalty disabled | `test_localization_loss_reaches_the_flow_without_penalty` |
| custom layer = PyTorch layer; matched initialization and RNG; audit sums | `test_custom_layer_matches_the_torch_layer`, `test_matched_initialization_and_random_state`, `test_parameter_audit_adds_up` |

**Gap.** `test_custom_layer_matches_the_torch_layer` runs with gradients enabled, where PyTorch never takes the fused tanh-GELU path. It therefore did not reveal the inference-path difference described in §1, which was found and measured during the analysis.

## 4. Pilot recipe and departures

**Kept from the historical raw-record B1 diagnostic:**
- data: `data/pfn10kd/hermite_distinct/processed/geometry_split`, both channel settings
- input: 201-sample raw records, centroid-relative coordinates (scale 100 m)
- augmentation: random rotation and reflection
- model: width 256, 6 layers, 8 heads, Euclidean loss
- training: batch 2,048 random points, AdamW (lr 3×10⁻⁴, weight decay 10⁻⁴), OneCycle with 5% warm-up, gradient clip 1, bf16 autocast
- scoring: float32 evaluation
- selection rule: the final checkpoint (no model selection)

All four arms use seed 0, the same data, the same minibatch sequence and the same schedule.

**Departures:**
1. **40,000 updates instead of 80,000.** The OneCycle schedule is compressed to 40k (2,000 warm-up updates).
   - Every arm is undertrained relative to the historical recipe. The standard arm scores 3.367 m on validation, against 3.082 m and 3.070 m for the archived 80k seeds 0 and 1.
   - The ranking at 40k need not hold at 80k. FSKA converged more slowly. On the logged subset, its gap to the matching softmax arm shrank between 10k and 40k, though not monotonically (§5.6), so a longer budget could narrow the gaps further. This pilot cannot say by how much.
2. **Validation only.** Scores cover the 1,000 validation deployments (500 interpolation, 500 extrapolation layouts), 6 transits each, target points 11–50.
   - The historical 3.01 m is pooled validation + test at 80k and is a reference only.
   - On B1, validation is harder than test: the archived seed-0 checkpoint scores 3.08 m on validation alone.
3. **The logged "held-out (1000 transits)" values during training** come from the first 1,000 validation transits. They are printed only and select nothing.
4. **The four arms trained concurrently on one GPU.** Training minutes (45–136) are therefore not timings; latency was measured separately (§5.5).

**Split and overwrite safeguards:**
- The pilot cache (`raw_cache/`) contains only validation and training; test was never extracted.
- `extract` refuses a first pool other than validation, because validation sets the record scale as in the historical cache, and refuses to overwrite.
- `train --split val` loads only validation. `train` refuses to overwrite an existing checkpoint, results file or per-transit file without `--overwrite`.
- Every per-transit file records the pool of each transit, and the paired analysis aborts unless all are validation and identical across arms.

## 5. Results

All numbers are validation MAE in metres, target points 11–50, training seed 0.
- Intervals: 2,000 deployment-bootstrap resamples (seed 0), with the same resampled deployments for every arm and contrast within a group.
- Intervals are conditional on the training seed. Seed variability is not included.

### 5.1 Accuracy and size

| arm | trainable parameters | MAE all [95%] | interpolation | extrapolation | median point error | 90th pct |
|---|---|---|---|---|---|---|
| softmax | 4.92 M | 3.367 [3.175, 3.596] | 2.482 | 4.252 | 1.36 | 7.18 |
| softmax, Q/K removed + fixed V | 3.74 M | 3.705 [3.485, 3.971] | 2.800 | 4.611 | 1.59 | 7.79 |
| FSKA | 6.19 M | 3.734 [3.511, 4.001] | 2.821 | 4.647 | 1.62 | 7.80 |
| FSKA, Q/K removed + fixed V | 5.01 M | 3.928 [3.710, 4.183] | 2.985 | 4.871 | 1.73 | 8.22 |
| *reference: archived 80k softmax, seed 0* | 4.92 M | 3.082 [2.910, 3.288] | 2.229 | 3.935 | 1.14 | 6.79 |
| *reference: archived 80k softmax, seed 1* | 4.92 M | 3.070 [2.904, 3.268] | 2.221 | 3.918 | 1.13 | 6.80 |

### 5.2 Paired differences (positive = first arm worse)

| contrast | all | interpolation | extrapolation | share of deployments with a negative difference |
|---|---|---|---|---|
| simplified softmax − softmax | +0.338 [+0.303, +0.386] | +0.318 [+0.290, +0.346] | +0.359 [+0.294, +0.446] | 0.05 |
| simplified FSKA − FSKA | +0.195 [+0.159, +0.225] | +0.165 [+0.149, +0.182] | +0.224 [+0.156, +0.285] | 0.12 |
| simplified FSKA − simplified softmax | +0.223 [+0.173, +0.266] | +0.186 [+0.166, +0.210] | +0.260 [+0.152, +0.351] | 0.13 |
| simplified FSKA − softmax | +0.561 [+0.520, +0.608] | +0.503 [+0.470, +0.540] | +0.619 [+0.541, +0.705] | 0.01 |
| FSKA − softmax (kernel change only) | +0.367 [+0.325, +0.419] | +0.338 [+0.311, +0.367] | +0.395 [+0.317, +0.496] | 0.04 |
| interaction: (simplified FSKA − FSKA) − (simplified softmax − softmax) | −0.144 [−0.207, −0.092] | −0.153 [−0.177, −0.130] | −0.135 [−0.265, −0.038] | 0.70 |

- Every FSKA contrast is adverse, and no interval crosses zero.
- The interaction is negative: removing the projections costs FSKA about 58% of what it costs softmax.
- The adverse point estimates are larger on extrapolation layouts. Their intervals are wider there too, so this single-seed pilot does not establish a group difference.

### 5.3 What the receiver attention does

`b1_receiver_attn.py`, first 8,192 validation points, evaluation mode, float32. Entropy is normalized over the 11 keys (1 = uniform). "Peak × 11" is the largest weight times 11 (1 = uniform). Ranges are over the six layers.

| arm | entropy, readout query | peak × 11, readout | entropy, receiver queries | peak × 11, receivers | readout weight on itself |
|---|---|---|---|---|---|
| softmax | 0.79–0.92 | 2.2–3.3 | 0.59–0.83 | 3.1–5.5 | 0.02–0.23 |
| softmax, Q/K removed + fixed V | 0.67–0.81 | 3.8–5.5 | 0.69–0.77 | 3.7–4.2 | 0.34–0.50 |
| FSKA | 0.999–1.000 | 1.04–1.12 | 0.999–1.000 | 1.04–1.12 | 0.086–0.099 |
| FSKA, Q/K removed + fixed V | 0.999–1.000 | 1.02–1.07 | 0.999–1.000 | 1.02–1.07 | 0.086–0.097 |

- FSKA's receiver attention is almost uniform in both FSKA arms. The readout gives itself 1/11 ≈ 0.091, as uniform weights would. This matches the B2 finding, where the FSKA weight ratio between keys was at most 1.40 for m = 32.
- With Q = K, simplified softmax shifts weight onto each token itself (the readout takes 34–50% of its own weight), because q·q usually exceeds q·k.

### 5.4 Uniform-weight intervention (evaluation only)

The trained attention weights of every layer and query are replaced by exact uniform weights over the valid keys. Everything else is kept as trained.
- All arms run through `ReceiverLayer`. Each is paired against itself without intervention, through the same code path and with the same bootstrap draws.
- Script: `b1_receiver_extra.py uniform`.

| arm | MAE as trained | MAE, uniform weights | uniform − trained, all | interpolation | extrapolation |
|---|---|---|---|---|---|
| softmax | 3.367 | 267.2 | +263.8 [+260.1, +267.8] | +240.0 | +287.7 |
| softmax, Q/K removed + fixed V | 3.705 | 231.5 | +227.8 [+223.7, +232.1] | +220.2 | +235.4 |
| FSKA | 3.734 | 4.175 | +0.441 [+0.404, +0.484] | +0.341 [+0.309, +0.377] | +0.542 [+0.475, +0.613] |
| FSKA, Q/K removed + fixed V | 3.928 | 4.129 | +0.200 [+0.185, +0.216] | +0.199 [+0.180, +0.220] | +0.202 [+0.177, +0.227] |

FSKA's near-uniform weights are not inert. Their small departures from uniform are worth 0.44 m with learned projections and 0.20 m without. Even so, both FSKA arms sit only 0.2–0.4 m above a uniform-mixing version of themselves (about 4.1–4.2 m). Both softmax arms depend on selective weights.

### 5.5 Latency and memory (identical conditions)

Measured with `b1_receiver_extra.py latency` on an RTX 5080 with the machine otherwise idle (GPU at 0% before the run). One arm at a time, the same input batch, 5 warm-up and 30 timed repetitions; the table gives the median.

| arm | evaluation forward, 8,192 points, float32 [ms] | training step, batch 2,048, bf16 [ms] | peak training memory [GiB] | checkpoint [MB] |
|---|---|---|---|---|
| softmax, as trained (`nn.TransformerEncoderLayer`) | 55.9 | 29.7 | 1.63 | 19.7 |
| softmax, `ReceiverLayer` copy (same implementation as the others) | 55.1 | 18.0 | 1.71 | – |
| softmax, Q/K removed + fixed V | 50.0 | 15.5 | 1.51 | 16.6 |
| FSKA | 113.9 | 74.0 | 4.33 | 25.2 |
| FSKA, Q/K removed + fixed V | 109.0 | 70.2 | 3.99 | 22.1 |

- At the same implementation, simplified FSKA takes 2.0× as long as softmax per evaluation forward and 3.9× as long per training step, with 2.3× the peak memory.
- The flow, which samples per forward and per layer, and the float32 feature maps dominate.

### 5.6 Secondary: training curves and sensor loss (not paired)

The held-out column below is the first 1,000 validation transits as logged during training, printed only; it is not the score.

| updates | softmax | simplified softmax | FSKA | simplified FSKA |
|---|---|---|---|---|
| 10k | 8.27 | 8.83 | 9.09 | 9.78 |
| 20k | 5.31 | 6.10 | 5.93 | 6.77 |
| 30k | 4.08 | 4.71 | 4.82 | 4.99 |
| 40k | 3.95 | 4.31 | 4.48 | 4.67 |

FSKA − softmax on this subset was +0.82, +0.62, +0.74 and +0.53 m at 10k, 20k, 30k and 40k. Simplified FSKA − simplified softmax was +0.95, +0.67, +0.28 and +0.36 m. Both gaps narrowed overall, though not monotonically, and the compressed OneCycle schedule makes the curve shapes budget-specific.

The spectral penalty at 40k was 0.009 (FSKA) and 0.006 (simplified FSKA). At weight 10⁻³ it adds less than 10⁻⁵ to the loss.

The automatic robustness pass of `train` (all 50 points, every validation transit, perturbation seed 1234; `runs/results_*_robust.csv`) gives the following MAE in metres. All arms were trained without sensor dropout.

| arm | intact | sensor position error 2 m | 5 m | 3 receivers removed | 5 removed | 7 removed |
|---|---|---|---|---|---|---|
| softmax | 3.29 | 4.89 | 9.13 | 14.4 | 30.0 | 94.6 |
| softmax, Q/K removed + fixed V | 3.62 | 5.11 | 9.24 | 15.5 | 42.2 | 140.8 |
| FSKA | 3.66 | 5.10 | 9.09 | 56.5 | 151.9 | 237.8 |
| FSKA, Q/K removed + fixed V | 3.84 | 5.22 | 9.11 | 31.6 | 78.3 | 181.3 |

Position errors affect all arms alike. Removing receivers hurts the FSKA arms far more, consistent with near-uniform mixing: every removed receiver shifts the mean that each token receives. No model here is usable with missing receivers; that needs sensor-dropout training.

## 6. Artifacts

Everything is under `output/fska_pfn/b1_receiver_v1/`:

| Path | Content |
|---|---|
| `raw_cache/{val,train}.npz`, `{val,train}_raw.npy` | pilot cache (11 GB); validation and training only; record scale from the first 300 validation transits |
| `parameter_audit.jsonl` | §2, one line per arm |
| `smoke/` | 200-update smoke run of simplified FSKA |
| `queue.log`, `logs/train_<attn>_<proj>.log`, `logs/extract.log` | launch times (git `1a5692f` plus uncommitted working-tree changes), exit codes, training logs |
| `runs/acoustic_raw_b1rx_<attn>_<proj>.pt` | final checkpoints (the fixed V and evaluation draws are buffers inside them) |
| `runs/per_transit_acoustic_raw_b1rx_<attn>_<proj>.npz` | per-transit point errors (6,000 × 50) with deployment ID `gid`, channel setting `theta`, `transit`, `pool`, `region` |
| `runs/run_acoustic_raw_b1rx_<attn>_<proj>.json` | arguments, parameters, audit, training minutes (concurrent), peak GPU memory |
| `runs/results_*.csv`, `runs/results_*_robust.csv` | summary rows from `train`; robustness pass |
| `analysis/paired.{md,csv,json}` | §5.1–5.2, including the archived 80k references |
| `analysis/attention.csv` | §5.3 per arm and layer |
| `analysis/uniform_intervention.{md,csv}` | §5.4 |
| `analysis/latency.{md,csv}` | §5.5 |

## 7. Reproduction

From `/home/fer/tesis/sensor-agnostic-underwater-localization`:

```bash
PY=/home/fer/miniconda3/envs/torch/bin/python
R=output/fska_pfn/b1_receiver_v1

# cache: validation first (it sets the record scale), then training; never the test pool
$PY scripts/eval/acoustic_regressor.py extract --cache $R/raw_cache --pools val,train

# parameter audit (no data needed)
for a in "softmax learned" "softmax fixed" "fska learned" "fska fixed"; do set -- $a
  $PY scripts/eval/acoustic_regressor.py audit --cache none --feat raw --attn $1 --proj $2 | tail -1
done > $R/parameter_audit.jsonl

# tests (GPU; 68 tests)
$PY -m unittest tests.test_spectral_attention tests.test_fska_integration tests.test_attn_selection tests.test_receiver_fska

# four arms, 40k updates, seed 0, concurrently (refuses to overwrite existing outputs)
setsid nohup scratch/fska_pfn/queue_b1_receiver.sh > $R/queue.log 2>&1 &
# or one arm alone, e.g.
$PY scripts/eval/acoustic_regressor.py train --cache $R/raw_cache --feat raw --steps 40000 --seed 0 \
    --attn fska --proj fixed --split val --save-per-transit --tag b1rx_fska_fixed --out-dir $R/runs

# analysis (validation only)
$PY scratch/fska_pfn/b1_receiver_paired.py --reference --out $R/analysis/paired
$PY scratch/fska_pfn/b1_receiver_attn.py
$PY scratch/fska_pfn/b1_receiver_extra.py uniform
$PY scratch/fska_pfn/b1_receiver_extra.py latency      # on an idle GPU
```

The FSKA defaults are the settings above: `--spectral-pairs 32 --spectral-flow-depth 3 --spectral-flow-hidden 32 --spectral-kl-weight 1e-3 --spectral-eval-seed 173 --value-seed 0`.

## 8. Limitations

- **One training seed per arm.** Intervals describe deployment variation for these fitted models only.
  - The only seed comparison available is the standard recipe at 80k, where seeds 0 and 1 differ by 0.012 m on validation. That is one pair, for one arm, at another budget. FSKA arms may vary more across seeds.
- **40k updates with a compressed schedule.** All arms are undertrained relative to the 80k recipe (standard arm 3.37 m against 3.08 m). The FSKA arms converged more slowly and narrowed their gaps between 10k and 40k, so the accuracy gaps at 80k could be smaller. Budget, not seed, is the main remaining uncertainty about the accuracy contrasts.
- **Validation only.** The test split was not touched. Interpolation and extrapolation are the dataset's layout groups; both are unfamiliar layouts.
- **One FSKA configuration**, the documented defaults: m = 32, flow 3×32, penalty 10⁻³. The near-uniform kernel at m = 32 matches B2. Other feature counts or a sharper kernel were not tried.
- **Implementation path.** The standard arm is scored through PyTorch's fused tanh-GELU path, as historically; the other arms use exact GELU. The effect is 3×10⁻⁴ m.
- **Secondary results.** Latency is from one GPU. The robustness table is unpaired, and those models were not trained for missing receivers.

## 9. Answers

**Did the learned kernel compensate for removing projections?**
No.
- Removing Q/K and fixing V costs FSKA +0.195 m [+0.159, +0.225] against +0.338 m [+0.303, +0.386] for softmax, an interaction of −0.144 m [−0.207, −0.092]. FSKA therefore loses less.
- It loses less because its kernel was nearly uniform to begin with (entropy ≥ 0.999, peak weight ≤ 1.12× uniform), so it had less selectivity to lose.
- It starts from a worse place: the kernel change alone costs +0.367 m. The simplified FSKA arm ends 0.223 m [+0.173, +0.266] behind simplified softmax and 0.561 m [+0.520, +0.608] behind standard softmax. It is worse than standard softmax on 99% of validation deployments.
- The learned kernel retains some useful structure: forcing exactly uniform weights costs a further 0.20 m. That structure does not recover what the projections provided.

**Did simplified FSKA actually produce a smaller model, and what accuracy did that buy or cost on unfamiliar layouts?**
No, it did not produce a smaller model.
- It has 5,008,610 trainable parameters against 4,923,650 for standard softmax (+84,960, +1.7%). The flows and priors (1,269,216) outweigh the removed Q/K/V (1,184,256). It also stores 393,216 fixed buffer values, and its checkpoint is 22.1 MB against 19.7 MB.
- At the same implementation it is about 2× slower to evaluate, 3.9× slower per training step, and uses 2.3× the training memory.
- It bought nothing in accuracy and cost +0.561 m [+0.520, +0.608] overall: +0.503 m on interpolation layouts and +0.619 m on extrapolation layouts (validation, seed 0, 40k updates).
- The arm that is actually smaller is simplified softmax (3.74 M, −24%). It costs +0.338 m and is still 0.223 m better than simplified FSKA.

**Is there enough evidence to justify a second seed and a narrower softmax baseline matched to FSKA's parameter count?**
No.
- **Narrower softmax baseline.** This would only be informative if simplified FSKA were smaller than standard softmax. It is not: standard softmax is already 1.7% smaller and 0.56 m better. Simplified softmax, 25% smaller than simplified FSKA, is also better.
- **Second seed.** It could only change the conclusion if seed variation were of order 0.2–0.6 m. The one available seed pair on this recipe differs by 0.012 m.
- **The interaction.** The negative interaction is the only result favouring FSKA, and the uniform-attention diagnostic already explains it.
- **Budget.** This is the main remaining uncertainty: the FSKA arms converged more slowly, and an 80k run could narrow the accuracy gaps. Even if simplified FSKA matched softmax accuracy at 80k, though, the aim of the simplification would still fail. The model would not be smaller, and it would still be 2–4× slower and use more than twice the memory.
- **Root cause.** The near-uniform kernel appears in both B2 and B1 with the documented FSKA settings. It is a property of the kernel at m = 32, not a sampling question.
- **Recommendation.** Close the B1 receiver pilot with this single-seed result. Keep the test split and any larger campaign in reserve. Reopen only if a kernel variant that is demonstrably selective at initialization is proposed for separate reasons.
