"""Spectral kernel attention for the target-to-calibration blocks of ctxreg
(model.spatial.ctx_kernel; opt-in 4 Dec 2026, design in notes/fska_pfn/implementation.md).

SpectralContextAttention has the interface of ctxreg.ContextAttention: pre-norm queries q (B, T, d)
(the targets' readout tokens), the context encoder's normalized keys (B, K, d) and pad (B, K), True =
not a key, with token 0 (the deployment token) always valid; it returns the residual update
(B, T, d) through an output map whose weight and bias start at zero. Queries, keys and values are
learned projections into H heads of width dh = d / H, as in nn.MultiheadAttention. The softmax of
the scaled dot product is replaced by a positive kernel k built from random Fourier features g:

    out_t = sum_k k(q_t, k_k) v_k / sum_k k(q_t, k_k)   (valid keys),   k(q, k) = g(q) . g(k),

computed in factorized form (the key features are contracted with the values once, then queried).
The frequencies come from a learned distribution: per head, a RealNVP flow maps base noise
z (m, 2 dh) ~ N(0, I) to m frequency pairs w = (a, b), a, b in R^dh. Phases u_a(x) = x . a / sqrt(dh)
in radians, without clipping (spatial.spectral_phase = sqrt_d, the only convention implemented; the
reference code uses 2 pi x . w with clipping).

    fska            g(x) = ELU(f(x)) + 1,  f(x) = [cos u_a + cos u_b, sin u_a + sin u_b] / (2 sqrt m)
                    (|f_i| <= 1 / sqrt m, so g_i lies in [exp(-1 / sqrt m), 1 + 1 / sqrt m]: two keys'
                    weights differ by at most a factor (1 + 1 / sqrt m) / exp(-1 / sqrt m), 1.40 at m = 32)
    fska_scaled     g(x) = ELU(sqrt(m) f(x)) + 1 (opt-in 4 Dec 2026, notes/fska_pfn/selection_b2_results.md):
                    the fixed PFN rescaling of fska, multiplier applied before the ELU; g_i in [1 / e, 2],
                    so two keys' weights can differ by up to a factor 2 e = 5.4
    paired_offset   g(x) = [1, sqrt(rho) f(x)]:  k = 1 + rho f(q) . f(k) >= 1 - rho, since |f| <= 1
    stationary_rff  g(x) = [1, sqrt(rho) h(x)],  h(x) = [cos u_w, sin u_w] / sqrt m, w_j = a_j for
                    even j and b_j for odd j:    k = 1 + rho mean_j cos(w_j . (x_q - x_k) / sqrt(dh)),
                    invariant to a common shift of the projected query and key

Uniform control (kernel uniform, UniformContextAttention, opt-in 4 Dec 2026): every valid key, the
deployment token included, gets the same weight, so the update is the output map of the mean learned
value: no queries, no keys, the same for every target of a deployment.

Interventions on trained models (evaluation only; ctxreg.ContextRegressor.set_attn_intervention):
weight_mode = fix_uniform keeps each query's, head's and block's weight on the deployment token and
spreads the rest uniformly over the valid fixes; all_uniform gives every valid key, the deployment
token included, the same weight (intervene_weights). Values, output maps, residuals and masks are
unchanged. With no valid fix both leave the weights as they are (all mass on the token); with one
valid fix fix_uniform leaves them as they are. Three more set the fixes' weights uniform with one
token weight per pass or per head (8 Dec 2026, notes/fska_pfn/token_weight_b2_results.md; intervene):
fix_uniform_pass takes, per pass, head and block, the mean token weight of reference queries, the
calibration records themselves run as extra targets (deployable: calibration data only; the model
appends them, see ctxreg; each such query also finds its own record among the fixes);
fix_uniform_pass_rest the same with other, unlabelled records of the calibration pass as reference
queries (deployable; the evaluator passes the donor transit's records after the fixes as ref_x);
fix_uniform_passdiag the mean over the evaluated targets of the pass (a
diagnostic: it reads the transit being localized); fix_uniform_const a constant per head and block
(token_const, estimated beforehand, e.g. on training deployments).

Draws: training draws fresh z at every forward from the block's own generator, which the context
dropout, data order and receiver masks never use; evaluation and validation use the fixed buffer
eval_noise (saved in the checkpoint) through the current flow, so every batch, target chunk and run
gets the same frequencies. One draw is shared by all queries and keys of the minibatch; every block
and head has its own. fixed_noise = True uses eval_noise in training too (diagnostics only).

Spectral penalty: R = mean over the draws, heads and blocks of log q(w) - log p(w), q the flow's
density (log N(z) - log|det dw/dz|) and p a reference density per head, a Gaussian mixture over the
full pair (diagonal components; trainable unless spatial.spectral_prior_trainable=false). A block
appends its mean to `sink`, a list the model passes in labelled training forwards only; the model
adds spatial.spectral_kl_weight * mean(sink) to the loss. A Monte Carlo estimate can be negative.

Precision: the projections follow the ambient autocast (bfloat16 in training, as the softmax
block's), the flow, densities, trigonometry and reductions run in float32 with autocast disabled,
and the output map again follows the ambient autocast.
"""
import math

import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F

KERNELS = ("softmax", "stationary_rff", "fska", "paired_offset", "fska_scaled", "uniform")
SPECTRAL_KERNELS = ("stationary_rff", "fska", "paired_offset", "fska_scaled")
INTERVENTIONS = ("fix_uniform", "all_uniform", "fix_uniform_pass", "fix_uniform_pass_rest", "fix_uniform_passdiag",
                 "fix_uniform_const")
PHASES = ("sqrt_d",)
DEN_CLAMP = 1e-6                                       # lower clamp of the attention denominator
LOG_2PI = math.log(2.0 * math.pi)
PRIOR_SPREAD = 0.1                                     # sd of the mixture centres at initialization


def derive_seed(*parts):
    """A 63-bit generator seed from integers (numpy SeedSequence mixing)."""
    return int(np.random.SeedSequence([int(p) % 2 ** 64 for p in parts]).generate_state(1, np.uint64)[0]) >> 1


def stationary_pick(m, device=None):
    """(m,) bool: True where the stationary kernel takes the pair's first frequency a_j (even j)."""
    return t.arange(m, device=device) % 2 == 0


def _phase(x, w):
    """Phases (B, H, N, m) of the head vectors x (B, H, N, dh) for frequencies w (H, m, dh), radians."""
    return t.einsum("bhnd,hmd->bhnm", x, w) / math.sqrt(x.size(-1))


def paired_fourier(x, a, b):
    """Signed paired features f (B, H, N, 2 m), |f| <= 1: [cos u_a + cos u_b, sin u_a + sin u_b] / (2 sqrt m)."""
    ua, ub = _phase(x, a), _phase(x, b)
    return t.cat([ua.cos() + ub.cos(), ua.sin() + ub.sin()], -1) / (2.0 * math.sqrt(a.size(-2)))


def stationary_fourier(x, a, b):
    """Signed stationary features h (B, H, N, 2 m), |h| = 1: [cos u_w, sin u_w] / sqrt m with
    w_j = a_j for even j and b_j for odd j, so h(x) . h(y) = mean_j cos(w_j . (x - y) / sqrt(dh))."""
    w = t.where(stationary_pick(a.size(-2), a.device)[:, None], a, b)      # (H, m, dh)
    u = _phase(x, w)
    return t.cat([u.cos(), u.sin()], -1) / math.sqrt(a.size(-2))


def spectral_features(x, a, b, kernel, rho=0.9):
    """Feature map g of the projected head vectors x (B, H, N, dh) for the frequencies a, b
    (H, m, dh) -> (B, H, N, F) with F = 2 m (fska, fska_scaled) or 2 m + 1 (offset kernels); see the module
    docstring. Works in the dtype of x (float32 in the model, float64 in tests)."""
    if kernel == "stationary_rff":
        h = stationary_fourier(x, a, b)
        return t.cat([t.ones_like(h[..., :1]), math.sqrt(rho) * h], -1)
    f = paired_fourier(x, a, b)
    if kernel == "fska":
        return F.elu(f) + 1.0
    if kernel == "fska_scaled":
        return F.elu(math.sqrt(a.size(-2)) * f) + 1.0
    if kernel == "paired_offset":
        return t.cat([t.ones_like(f[..., :1]), math.sqrt(rho) * f], -1)
    raise ValueError(f"unknown spectral kernel {kernel!r} (use {'|'.join(SPECTRAL_KERNELS)})")


def kernel_attention(gq, gk, v, pad=None, eps=DEN_CLAMP):
    """Normalized kernel attention in factorized form. gq (B, H, T, F), gk (B, H, K, F) features,
    v (B, H, K, dv), pad (B, K) True = not a key (at least one valid key per row). The mask is
    applied after the feature map. Returns the heads' outputs (B, H, T, dv) and the raw
    denominators (B, H, T)."""
    if pad is not None:
        valid = (~pad)[:, None, :, None]
        gk = gk.masked_fill(~valid, 0.0)
        v = v.masked_fill(~valid, 0.0)
    kv = t.einsum("bhkf,bhkd->bhfd", gk, v)
    ksum = gk.sum(2)
    num = t.einsum("bhtf,bhfd->bhtd", gq, kv)
    den = t.einsum("bhtf,bhf->bht", gq, ksum)
    return num / den.clamp_min(eps).unsqueeze(-1), den


def kernel_weights(gq, gk, pad=None):
    """Dense reference: the normalized affinities (B, H, T, K), zero on padded keys."""
    A = gq @ gk.transpose(-1, -2)
    if pad is not None:
        A = A.masked_fill(pad[:, None, None, :], 0.0)
    return A / A.sum(-1, keepdim=True)


def intervene_weights(A, pad, mode, a0=None):
    """Attention weights A (B, H, T, K) over keys whose token 0 is the deployment token (always valid),
    pad (B, K) True = not a key (None: all valid). fix_uniform: keep A[..., 0] and spread 1 - A[..., 0]
    uniformly over the valid fixes (rows without a valid fix: all weight on the token, as attention
    gives; one valid fix: unchanged); all_uniform: 1 / (valid keys) on every valid key. a0 (broadcastable
    to (B, H, T, 1)), fix_uniform only: the token weight to use instead of A[..., :1]. Returns the new
    weights, zero on padded keys, rows summing to one."""
    if mode not in ("fix_uniform", "all_uniform"):
        raise ValueError(f"intervene_weights mode must be fix_uniform|all_uniform, got {mode!r}")
    B, K = A.size(0), A.size(-1)
    valid = A.new_ones(B, K, dtype=t.bool) if pad is None else ~pad
    if not bool(valid[:, 0].all()):
        raise ValueError("token 0 (the deployment token) must be a valid key in every row")
    fix = valid[:, 1:].to(A.dtype)                                             # (B, K - 1)
    nf = fix.sum(-1)                                                           # (B,)
    if mode == "all_uniform":
        w = valid.to(A.dtype) / (nf + 1.0)[:, None]
        return w[:, None, None, :].expand_as(A).clone()
    has = (nf > 0)[:, None, None, None]
    a0 = A[..., :1] if a0 is None else a0.to(A.dtype).expand_as(A[..., :1])
    a0 = t.where(has, a0, t.ones_like(A[..., :1]))                            # no fix: everything on the token
    share = (fix / nf.clamp_min(1.0)[:, None])[:, None, None, :]               # (B, 1, 1, K - 1)
    return t.cat([a0, (1.0 - a0) * share], -1)


def intervene(A, pad, mode, ref=None, const=None):
    """Rewrite attention weights A (B, H, T, K) by intervention `mode` (INTERVENTIONS, module docstring).
    ref = (n_ref, ref_valid (B, n_ref) bool): the last n_ref queries of each row are reference queries
    (fix_uniform_pass: their mean token weight over the valid ones; other modes: rewritten like targets);
    const (H,): the token weight per head (fix_uniform_const)."""
    if mode not in INTERVENTIONS:
        raise ValueError(f"attention intervention must be {'|'.join(INTERVENTIONS)}, got {mode!r}")
    if mode in ("fix_uniform", "all_uniform"):
        return intervene_weights(A, pad, mode)
    B, H, T, _ = A.shape
    n_ref = 0 if ref is None else int(ref[0])
    if mode == "fix_uniform_passdiag":                 # mean over the pass's targets (not its references)
        if n_ref >= T:
            raise ValueError("fix_uniform_passdiag needs target queries")
        a0 = A[:, :, :T - n_ref, :1].mean(2, keepdim=True)
    elif mode in ("fix_uniform_pass", "fix_uniform_pass_rest"):   # mean over the reference queries
        if n_ref == 0:
            raise ValueError("fix_uniform_pass needs reference queries (ContextRegressor appends the calibration "
                             "records when this mode is set)")
        w = ref[1].to(A.dtype)[:, None, :]                                    # (B, 1, n_ref)
        a0 = (A[:, :, T - n_ref:, 0] * w).sum(-1) / w.sum(-1).clamp_min(1.0)   # (B, H); no valid ref: no fix either
        a0 = a0[:, :, None, None]
    else:                                              # fix_uniform_const
        if const is None:
            raise ValueError("fix_uniform_const needs the token weights per head (token_const)")
        a0 = const.to(A)[None, :, None, None]
    return intervene_weights(A, pad, "fix_uniform", a0=a0)


def kernel_attention_dense(gq, gk, v, pad=None):
    """Dense reference of kernel_attention (test oracle): affinities, normalized rows, values."""
    return kernel_weights(gq, gk, pad) @ v


def std_normal_logprob(z):
    """log N(z; 0, I) summed over the last axis."""
    return -0.5 * (z ** 2).sum(-1) - 0.5 * z.size(-1) * LOG_2PI


class HeadFlow(nn.Module):
    """One RealNVP flow per head, all heads evaluated together (parameters with a leading head axis).

    Affine coupling layers on R^D: layer l keeps the coordinates i with i % 2 == l % 2 (the
    conditioning part u) and maps the others v -> v exp(s(u)) + t(u), with s = bound * tanh(raw /
    bound) (bound 2: the 2 tanh(raw / 2) of the design notes). s and t are separate MLPs with one
    tanh hidden layer of `hidden` units; their last layers start at zero, so the initial flow is the
    identity. The masks alternate at every layer. forward: z (H, n, D) -> (w, log|det dw/dz| (H, n));
    inverse: w -> (z, log|det dz/dw|)."""

    def __init__(self, heads, dim, depth=3, hidden=32, bound=2.0, generator=None):
        super().__init__()
        if depth < 1 or hidden < 1:
            raise ValueError(f"the flow needs depth >= 1 and hidden >= 1, got {depth}, {hidden}")
        self.depth, self.bound = int(depth), float(bound)
        keep = t.stack([(t.arange(dim) % 2 == (k % 2)) for k in range(self.depth)]).float()
        self.register_buffer("keep", keep, persistent=False)                # (depth, D), 1 = conditioning
        lim = 1.0 / math.sqrt(dim)                                         # nn.Linear's default bound

        def first(*shape):
            return nn.Parameter(t.empty(*shape).uniform_(-lim, lim, generator=generator))

        L, H = self.depth, heads
        self.s_w1, self.s_b1 = first(L, H, dim, hidden), first(L, H, hidden)
        self.t_w1, self.t_b1 = first(L, H, dim, hidden), first(L, H, hidden)
        self.s_w2, self.s_b2 = nn.Parameter(t.zeros(L, H, hidden, dim)), nn.Parameter(t.zeros(L, H, dim))
        self.t_w2, self.t_b2 = nn.Parameter(t.zeros(L, H, hidden, dim)), nn.Parameter(t.zeros(L, H, dim))

    def _st(self, k, u):
        """Log-scale and shift of layer k from the conditioning part u (H, n, D), zero on u's coordinates."""
        free = 1.0 - self.keep[k]
        raw = t.tanh(u @ self.s_w1[k] + self.s_b1[k][:, None]) @ self.s_w2[k] + self.s_b2[k][:, None]
        sh = t.tanh(u @ self.t_w1[k] + self.t_b1[k][:, None]) @ self.t_w2[k] + self.t_b2[k][:, None]
        return self.bound * t.tanh(raw / self.bound) * free, sh * free

    def forward(self, z):
        x, logdet = z, z.new_zeros(z.shape[:-1])
        for k in range(self.depth):
            keep = self.keep[k]
            u = x * keep
            s, sh = self._st(k, u)
            x = u + (1.0 - keep) * (x * t.exp(s) + sh)
            logdet = logdet + s.sum(-1)
        return x, logdet

    def inverse(self, w):
        x, logdet = w, w.new_zeros(w.shape[:-1])
        for k in reversed(range(self.depth)):
            keep = self.keep[k]
            u = x * keep
            s, sh = self._st(k, u)
            x = u + (1.0 - keep) * (x - sh) * t.exp(-s)
            logdet = logdet - s.sum(-1)
        return x, logdet


class HeadMixture(nn.Module):
    """Reference spectral density per head: a normalized Gaussian mixture over R^D (the full pair)
    with diagonal components. Weights log_softmax(logits) (uniform at the start), centres small
    distinct seeded draws (sd PRIOR_SPREAD), sd = floor + (1 - floor) exp(log_scale) (one at the
    start, never below floor). trainable=False keeps them as buffers. log_prob: w (H, n, D) -> (H, n)."""

    def __init__(self, heads, dim, components=10, trainable=True, floor=1e-2, generator=None):
        super().__init__()
        if components < 1 or not 0.0 < floor < 1.0:
            raise ValueError(f"the mixture needs components >= 1 and 0 < floor < 1, got {components}, {floor}")
        self.floor, self.trainable = float(floor), bool(trainable)
        init = {"logits": t.zeros(heads, components),
                "loc": PRIOR_SPREAD * t.randn(heads, components, dim, generator=generator),
                "log_scale": t.zeros(heads, components, dim)}
        for name, v in init.items():
            if self.trainable:
                setattr(self, name, nn.Parameter(v))
            else:
                self.register_buffer(name, v)

    def scale(self):
        return self.floor + (1.0 - self.floor) * self.log_scale.exp()

    def log_prob(self, w):
        sd = self.scale()                                                  # (H, C, D)
        zc = (w[:, :, None, :] - self.loc[:, None]) / sd[:, None]          # (H, n, C, D)
        lp = -0.5 * (zc ** 2).sum(-1) - sd.log().sum(-1)[:, None] - 0.5 * w.size(-1) * LOG_2PI
        return t.logsumexp(t.log_softmax(self.logits, -1)[:, None] + lp, -1)


class SpectralContextAttention(nn.Module):
    """Target-to-calibration attention with a spectral kernel (see the module docstring).

    kernel: stationary_rff | fska | paired_offset | fska_scaled. pairs: frequency pairs m per head. index: the
    block's layer key, so blocks get their own draws. init_seed: seeds the block's own generators
    (initialization and training noise; the model passes the training seed); eval_seed: the fixed
    evaluation noise. Constructing the block leaves the global random state unchanged."""

    def __init__(self, d, heads, kernel, pairs=32, flow_depth=3, flow_hidden=32, rho=0.9,
                 prior_components=10, prior_trainable=True, prior_floor=1e-2, scale_bound=2.0,
                 eval_seed=173, phase="sqrt_d", index=0, init_seed=0):
        super().__init__()
        if kernel not in SPECTRAL_KERNELS:
            raise ValueError(f"spectral kernel must be {'|'.join(SPECTRAL_KERNELS)}, got {kernel!r}")
        if phase not in PHASES:
            raise ValueError(f"spatial.spectral_phase must be {'|'.join(PHASES)}, got {phase!r}")
        if d % heads:
            raise ValueError(f"width {d} is not divisible by {heads} heads")
        if not 0.0 < rho < 1.0:
            raise ValueError(f"spatial.spectral_rho must lie in (0, 1), got {rho}")
        if pairs < 1:
            raise ValueError(f"spatial.spectral_pairs must be >= 1, got {pairs}")
        self.kernel, self.phase, self.rho = kernel, phase, float(rho)
        self.H, self.dh, self.m, self.index = heads, d // heads, int(pairs), int(index)
        g = t.Generator().manual_seed(derive_seed(init_seed, 0x5EC1, index))
        with t.random.fork_rng(devices=[]):            # nn defaults draw from the global generator
            self.norm = nn.LayerNorm(d)
            self.in_proj = nn.Linear(d, 3 * d)         # Q, K, V rows, as nn.MultiheadAttention's in_proj
            self.out_proj = nn.Linear(d, d)
        with t.no_grad():
            nn.init.xavier_uniform_(self.in_proj.weight, generator=g)
            self.in_proj.bias.zero_()
            self.out_proj.weight.zero_()
            self.out_proj.bias.zero_()
        self.flow = HeadFlow(heads, 2 * self.dh, flow_depth, flow_hidden, scale_bound, generator=g)
        self.prior = HeadMixture(heads, 2 * self.dh, prior_components, prior_trainable, prior_floor, generator=g)
        ge = t.Generator().manual_seed(derive_seed(eval_seed, 0x5EC2, index))
        self.register_buffer("eval_noise", t.randn(heads, self.m, 2 * self.dh, generator=ge))
        self._train_seed = derive_seed(init_seed, 0x5EC3, index)
        self._gen = None
        self.fixed_noise = False      # diagnostics: the evaluation draw in training too
        self.track = False            # keep attention-weight statistics in eval mode (set by the model)
        self.keep_weights = False     # diagnostics: keep the last dense weights in self.last["weights"]
        self.weight_mode = None       # evaluation-only intervention (intervene), None = the kernel's weights
        self.ref = None               # (n_ref, ref_valid): reference queries appended by the model (fix_uniform_pass)
        self.token_const = None       # (H,) token weights (fix_uniform_const)
        self.last = {}                # detached statistics of the last forward

    @t.no_grad()
    def copy_projections(self, softmax_block):
        """Initialize the pre-norm and the Q, K, V projections from a ctxreg.ContextAttention."""
        self.norm.load_state_dict(softmax_block.norm.state_dict())
        self.in_proj.weight.copy_(softmax_block.attn.in_proj_weight)
        self.in_proj.bias.copy_(softmax_block.attn.in_proj_bias)

    def noise(self):
        """Base noise z (H, m, 2 dh): a fresh training draw, or the fixed evaluation buffer."""
        z = self.eval_noise
        if self.training and not self.fixed_noise:
            if self._gen is None or self._gen.device != z.device:
                self._gen = t.Generator(device=z.device)
                self._gen.manual_seed(self._train_seed)
            z = t.randn(z.shape, generator=self._gen, device=z.device, dtype=z.dtype)
        return z

    def frequencies(self, z=None):
        """(z, w, log|det dw/dz|) in the flow's precision (float32; float64 after .double(), for tests):
        w (H, m, 2 dh) holds the pairs (a, b) = (w[..., :dh], w[..., dh:])."""
        z = (self.noise() if z is None else z).to(self.flow.s_w1.dtype)
        w, logdet = self.flow(z)
        return z, w, logdet

    def features(self, x, w):
        return spectral_features(x, w[..., :self.dh], w[..., self.dh:], self.kernel, self.rho)

    def project(self, q, keys):
        """Q (B, H, T, dh) from the pre-normed queries, K and V (B, H, K, dh) from the keys."""
        D = q.size(-1)
        W, b = self.in_proj.weight, self.in_proj.bias
        Q = F.linear(self.norm(q), W[:D], b[:D])
        Kp = F.linear(keys, W[D:2 * D], b[D:2 * D])
        V = F.linear(keys, W[2 * D:], b[2 * D:])
        return tuple(x.reshape(x.size(0), x.size(1), self.H, self.dh).transpose(1, 2) for x in (Q, Kp, V))

    def penalty(self, z, w, logdet):
        """Mean over the draws and heads of log q(w) - log p(w)."""
        return (std_normal_logprob(z) - logdet - self.prior.log_prob(w)).mean()

    def forward(self, q, keys, pad=None, sink=None):
        """q (B, T, d), keys (B, K, d), pad (B, K) True = not a key. Returns (B, T, d)."""
        B, T, D = q.shape
        Q, Kp, V = self.project(q, keys)
        with t.autocast("cuda", enabled=False):
            dt = self.flow.s_w1.dtype                  # float32 in the model, whatever the autocast
            Q, Kp, V = Q.to(dt), Kp.to(dt), V.to(dt)
            z, w, logdet = self.frequencies()
            gq, gk = self.features(Q, w), self.features(Kp, w)
            heads, den = kernel_attention(gq, gk, V, pad)
            A = None
            if self.weight_mode is not None:           # intervention: dense weights, rewritten, on the same values
                A = intervene(kernel_weights(gq, gk, pad), pad, self.weight_mode, self.ref, self.token_const)
                heads = A @ V
            if sink is not None:
                sink.append(self.penalty(z, w, logdet))
            dd = den.detach()
            self.last = {"den_min": dd.min(), "clamped": (dd < DEN_CLAMP).float().mean(),
                         "w_rms": w.detach().pow(2).mean().sqrt()}
            if (self.track and not self.training) or self.keep_weights:
                A = kernel_weights(gq.detach(), gk.detach(), pad) if A is None else A.detach()
                if self.keep_weights:
                    self.last["weights"] = A
                if self.track and not self.training:
                    self.last.update(weight_stats(A, pad))
            out = heads.transpose(1, 2).reshape(B, T, D)
        return self.out_proj(out)


class UniformContextAttention(nn.Module):
    """Uniform control of the target-to-calibration attention (kernel uniform): the residual update is
    out_proj(mean of v_proj(keys) over the valid keys, the deployment token included), the same for
    every query. v_proj and the zero-initialized out_proj mirror the value and output maps of
    ctxreg.ContextAttention (copy_projections takes the value rows of its in_proj). Construction leaves
    the global random state unchanged. Interventions (weight_mode) leave it as it is: its weights are
    already uniform over the valid keys."""

    def __init__(self, d, heads):
        super().__init__()
        self.H, self.dh = heads, d // heads
        with t.random.fork_rng(devices=[]):
            self.v_proj = nn.Linear(d, d)
            self.out_proj = nn.Linear(d, d)
        with t.no_grad():
            self.out_proj.weight.zero_()
            self.out_proj.bias.zero_()
        self.keep_weights = False
        self.weight_mode = None
        self.last = {}

    @t.no_grad()
    def copy_projections(self, softmax_block):
        D = self.v_proj.weight.size(0)
        self.v_proj.weight.copy_(softmax_block.attn.in_proj_weight[2 * D:])
        self.v_proj.bias.copy_(softmax_block.attn.in_proj_bias[2 * D:])

    def forward(self, q, keys, pad=None, sink=None):
        B, T, D = q.shape
        V = self.v_proj(keys)                                                  # (B, K, d)
        valid = q.new_ones(B, keys.size(1)) if pad is None else (~pad).to(V.dtype)
        w = valid / valid.sum(-1, keepdim=True)
        mean = t.einsum("bk,bkd->bd", w.to(V.dtype), V)
        if self.keep_weights:
            self.last = {"weights": w.detach().float()[:, None, None, :].expand(B, self.H, T, -1)}
        return self.out_proj(mean)[:, None, :].expand(B, T, D)


def weight_stats(A, pad=None):
    """Uniformity of attention weights A (B, H, T, K) over the valid keys of rows with at least
    two: mean entropy / log(valid keys) ("entropy", 1 = uniform) and mean max weight x valid keys
    ("peak", 1 = uniform). Detached scalars; NaN if no row has two valid keys."""
    A = A.detach().float()
    nv = (A.new_ones(A.shape[0], A.shape[-1]) if pad is None else (~pad).float()).sum(-1)   # (B,)
    ok = nv >= 2
    if not bool(ok.any()):
        nan = A.new_tensor(float("nan"))
        return {"entropy": nan, "peak": nan}
    A, nv = A[ok], nv[ok]
    ent = -t.special.xlogy(A, A).sum(-1) / nv.log()[:, None, None]
    peak = A.amax(-1) * nv[:, None, None]
    return {"entropy": ent.mean(), "peak": peak.mean()}
