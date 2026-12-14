# Implementing spectral attention in the acoustic PFN

## Locate the active model

The follow-up recipe instantiates `model=spatial_ctxreg`. The intervention belongs in `ContextRegressor`; the older `PFNModel` implements a different readout. Use these paths from the localization repository root.

| File | Work to do |
|---|---|
| [src/models/ctxreg.py](../../src/models/ctxreg.py) | Keep the current `ContextAttention` as the softmax branch. Select the new block where `self.ctx_attn` is constructed. Follow `embed_context`, `SetBody.forward` and the loss in `ContextRegressor.forward`. |
| [config/model/spatial_ctxreg.yaml](../../config/model/spatial_ctxreg.yaml) | Declare the new keys under `spatial`. Give existing configurations the softmax default. Use the same defaults when reading old checkpoint dictionaries. |
| [src/models/registry.py](../../src/models/registry.py) and [src/models/frame.py](../../src/models/frame.py) | Exercise checkpoint reconstruction and the centroid wrapper through the public entry points. The existing spatial configuration already passes through the registry. |
| [scripts/train/train_np_geometry.py](../../scripts/train/train_np_geometry.py) | Retain the current optimization and checkpoint selection. Add separate logging for the spectral penalty if needed. |
| [scripts/eval/eval_calibration.py](../../scripts/eval/eval_calibration.py) | Add per-transit uncertainty statistics and a split selector for evaluation as specified in the [experiment protocol](experiments.md). |

### Tensor and masking contract

1. Follow-up B2 uses six shared receiver-attention layers with width 192, eight heads and feed-forward multiplier two. Each target and calibration point has a learned readout token and ten receiver tokens. The calibration input MLP additionally receives the centred source fix. Target readouts query context **before** layers 1, 2, 5 and 6. Their keys in the `ModuleDict` are `"0", "1", "4", "5"`.
2. The cross-block takes `q[B,T,D]`, `keys[B,K,D]`, `pad[B,K]` and returns a residual update of shape `[B,T,D]`. Here `T=50` for a full transit and `K=1+n` for a padded calibration window of length `n`. The leading key is the always-valid deployment token. With `ctx_pool_layers=0` it is a learned constant before normalization. It is the only valid key for a context-dropped sample. A true entry in `pad` denotes a forbidden key. The public `sensor_mask` uses true for a **present** receiver.
3. Use the existing pre-normalization for target queries and the context encoder's normalized keys. Project Q, K and V into eight heads of width 24 for the first comparison. Return the concatenated head outputs through a learned output projection with both weights and bias initialized to zero. `SetBody` already adds the residual. Each target point queries the same context independently. Computing all target outputs in a batch must give the same answer as processing them individually.

## Implement the flow and feature maps

Use the following concrete starting design for the acoustic experiment. The upstream text implementation is a reference for the bivariate construction, structured prior, positive features and optional fixed value projection. Its text forward path reshapes keys using the query length. The acoustic implementation needs independent lengths `T` and `K`. [Pinned reference implementation](https://github.com/ziyang18/FSKA/blob/dceebc9f635c569b1fe7f1bef4a5cc8aeb461e05/fska/models/text_model.py) · [Upstream sentence configuration](https://github.com/ziyang18/FSKA/blob/dceebc9f635c569b1fe7f1bef4a5cc8aeb461e05/configs/sentence.yaml)

**Frequency sampling.** Let `m` count frequency **pairs**, giving `2m` Fourier features. Start with `m=32`, three affine coupling layers and a 32-unit hidden layer in the coupling networks. At each active block and head draw `z[m,2d]` from a standard normal, with `d=24`. Apply that head's flow to get `w=[a,b]` and the log absolute Jacobian determinant. Share each draw across all queries and keys in the block and, for this adaptation, across the minibatch. Give different blocks and heads their own draws. This makes the random approximation independent of the order of targets and fixes.

**RealNVP.** Implement in PyTorch or use an invertible coupling implementation with verified log determinant. Split masked coordinates into an unchanged part `u` and a transformed part `v`. Output `(u, v * exp(s(u)) + t(u))` and add `sum(s(u))` to the forward log determinant. Alternate the mask at every layer. Zero-initialize the last layers of the scale and translation networks so that the initial flow is the identity. A bounded scale such as `2*tanh(raw_s/2)` is a reproducible stability choice. Perform densities and trigonometry in float32 even during bf16 encoder training.

**Spectral density and prior.** Compute `log_q(w) = log_normal(z) - log_abs_det` at the unmodified flow output. Use a normalized, per-head Gaussian mixture over the full `2d`-vector for the reference density. A concrete version following the reference code uses ten diagonal components, trainable logits, means and log scales. Initialize weights uniformly, centres to small distinct seeded draws and standard deviations to one. Use log-softmax for weights and log-sum-exp across component log densities. Enforce a positive scale floor. Evaluate the joint density of the pair. Record whether the mixture is trainable in each run. Estimate `R = mean(log_q - log_prior)` across draws, heads and active blocks. This mean convention and the PFN likelihood scale matter when choosing the coefficient. Check finite values before backpropagation. A finite Monte Carlo estimate can occasionally be negative.

**Phase convention.** For the proposed PFN use radians, `u_a(x) = (x @ a.T) / sqrt(d)` and likewise for `b`, with no phase clipping. This is a declared adaptation to the scale of the learned query and key vectors. The pinned text code uses a factor of `2π` and clips phase. Use one convention across the acoustic comparison and record it in the checkpoint.

For each token compute the signed vector

```text
f(x) = concat(cos(u_a(x)) + cos(u_b(x)),
              sin(u_a(x)) + sin(u_b(x))) / (2 * sqrt(m))
```

In the **FSKA arm** use `g(x) = ELU(f(x)) + 1`. Its pairwise affinity is `g(q) · g(k)`. It is positive and can be evaluated by either dense or factorized contractions. Monitor whether the normalized weights are nearly uniform for every query. Report attention entropy alongside comparisons with empty, shuffled and foreign context. Entropy by itself cannot establish how the values are used.

### Define the stationary control precisely

A common trap is to tie `a=b` and apply elementwise ELU + 1. Before ELU the sine/cosine inner product is shift-invariant. After ELU, a common phase shift generally changes the inner product. That arm would confound the interpretation of a “stationary” baseline.

Use an explicitly stationary, positive Fourier kernel on the **projected** head coordinates. Draw from the same flow architecture and apply the same regularizer. For half the pairs select `a` as the frequency and for the other half select `b`, by a fixed alternating index. Call this matrix `w*`. Set

```text
h(x) = concat(cos(u_w*(x)), sin(u_w*(x))) / sqrt(m)
k_stat(q,k) = 1 + rho * h(q) · h(k)            # choose rho = 0.9
```

For each fixed draw the dot product equals the mean cosine of the projected differences and lies in [−1, 1]. The offset gives a positive denominator even with one valid key. For the factorized implementation use `g(x) = concat(1, sqrt(rho) * h(x))`. The components may have either sign, but every resulting affinity is positive. Separate query and key projections mean that stationarity is a property of the kernel **after projection**.

The primary FSKA–stationary comparison changes both the paired-frequency construction and the positivity transform. To attribute an effect to pairing, add a fourth arm, **paired Fourier with offset**, using `g(x) = concat(1, sqrt(rho) * f(x))` with the same `rho`. Its positivity follows from `||f(x)|| ≤ 1`. Compare this arm against the stationary arm to test frequency pairing under the same positivity rule, and against FSKA to test the transform at the same pairing. For a secondary capacity check freeze the flow at identity and retrain the rest on exactly the same recipe.

### Aggregate the values

The following is single-block pseudocode. `Gq` and `Gk` share the realized frequencies and have shapes `[B,H,T,F]` and `[B,H,K,F]`. `V` has shape `[B,H,K,d]`. Do the reductions under autocast disabled with float32 operands.

```python
valid = (~pad)[:, None, :, None]
Gk = Gk.masked_fill(~valid, 0)
V = V.masked_fill(~valid, 0)
kv = torch.einsum("bhkf,bhkd->bhfd", Gk, V)
ksum = Gk.sum(dim=2)
num = torch.einsum("bhtf,bhfd->bhtd", Gq, kv)
den = torch.einsum("bhtf,bhf->bht", Gq, ksum)
heads_out = num / den.clamp_min(1e-6).unsqueeze(-1)
```

Apply the padding mask **after** the feature map. ELU + 1 maps a zero entry to one and the offset map contains a constant one. Retain the deployment token when masking all fixes. Record the minimum raw denominator and the fraction hitting the clamp. With these maps and at least one valid key, frequent clamping indicates a bug or a numerical problem. For the dense test oracle, compute `A = Gq @ Gk.transpose(-1,-2)`, zero padded affinities, normalize rows by their valid sum and multiply by `V`. An additional softmax would define a different model.

### Configuration, optimization and persistence

- Add `model.spatial.ctx_kernel` with values `softmax`, `stationary_rff`, `fska`, `paired_offset`. Proposed defaults for the spectral branches are `spectral_pairs=32`, `spectral_flow_depth=3`, `spectral_kl_weight=0.001`, `spectral_eval_seed=173`. Save all configurable choices, including the phase convention and positivity rule. Keep softmax module names and state keys compatible with existing checkpoints.
- Sample fresh training noise with an RNG independent of context dropout, data selection and receiver masks. Use dedicated, fixed, registered base-noise buffers for validation and testing. Save them in the checkpoint, pass them through the current learned flow at evaluation and broadcast the resulting frequencies across batches. Evaluation must be repeatable for different target chunk sizes and for separate runs of the evaluator. If training supports exact resume, persist the sampling generator state as well.
- One way to propagate the regularizer is to pass a local list of scalar penalties from the model's training forward into the cross-attention loop and average at its end. Return the usual residual tensor to `SetBody`. A separate per-block penalty calculation from an independent Monte Carlo draw is also valid. Avoid keeping differentiable tensors from earlier forwards on the module. Log detached summaries under a distinct spectral metric.
- With labelled training targets, use `loss = existing_loss + spectral_kl_weight * R`. Keep `nll` equal to the existing masked Gaussian NLL and the latent-model `kl` slot equal to `None`. Preserve the five-item return tuple on training, validation and prediction calls. Retain the float32 prediction head, physical variance floor, centroid conversion, validation-MAE checkpoint selection and current handling of empty context. Prediction needs no regularizer.
- Begin with learned Q, K, V and output projections in all arms. For the authors' projection ablation, independently toggle projection-free Q/K and fixed V after the primary comparison. To fix V, seed a QR decomposition of a square orthogonal matrix of width 192, split its columns into eight blocks of 24 and register the blocks as buffers. Removing Q/K means reshaping embeddings directly into heads. Keep the output projection and its zero initialization. This factorial ablation tests the asymmetry between the labelled and unlabelled streams.

## Tests before a full training run

| Test | Fixture and passing observation |
|---|---|
| Feature identity and stationarity | In float64, tie the frequencies and compare the signed dot product with the mean cosine of differences. Translate both projected inputs by the same vector and verify the stationary affinity is invariant. For a hand-picked unequal pair use inputs where the paired affinity changes. |
| Flow and KL | A forward/inverse round trip recovers a small tensor. An autograd Jacobian on a four-dimensional example agrees with the analytic log determinant. With identity flow and a unit Gaussian reference the per-sample log-density difference is zero to rounding. Check gradients reach both the flow and the trainable reference in a nontrivial fixture. |
| Dense versus factorized | Use `B=2, H=2, T=5, K=3` and mixed padding. Compare outputs **before** the zero output projection and compare gradients with respect to Q, K and V, with the same frequencies. Start around `atol=1e-5, rtol=1e-4` in float32. Repeat with one valid key; its value must be returned for every query. |
| Residual and gradients | At initialization every block contributes zero. On the first labelled batch the output projection should receive gradients. After its first update the localization loss alone should reach Q/K/V and the flow. Test with KL disabled to isolate this path. |
| Mask and set behavior | In eval mode, change padded fix records and labels. Predictions must agree. Test zero fixes, one fix, varying masks within a batch and a transit with only three receivers. Jointly permute receiver records, coordinates and masks. Jointly reorder fix records and labels. Verify means and variances agree within tolerance. |
| Target independence | Permute targets and undo the permutation on the outputs. Predict one target alone and within its full transit. Perturb all other targets. The selected target's mean and variance must agree. Changing `target_y` may change the loss only. |
| Persistence and precision | Load an archived softmax checkpoint strictly and reproduce its outputs. Save and reload each spectral arm via the normal registry and centroid wrapper. Verify fixed-draw predictions, variance floor and train/eval behavior. Run a CUDA bf16-training smoke if available and check finite outputs, gradients, denominators and KL. Use float32 evaluation. |
| Optimization smoke | Overfit a repeated handful of **training** deployments with augmentation and dropout off and fixed draws for diagnosis. Check declining localization NLL, nonzero output projection and flow gradients, and distinct predictions on distinct targets. Then restore the final recipe and check that a short run writes a reloadable checkpoint and finite validation MAE. |

For the second placement, change only attention inside the shared receiver layers and preserve the pre-norm residual and feed-forward ordering. Include the readout in the token axis and keep it valid under every receiver mask. Apply the same dense-reference, permutation and precision tests to this placement. The [experiment protocol](experiments.md#receiver-self-attention-and-transfer) specifies the B1 control that isolates it.
