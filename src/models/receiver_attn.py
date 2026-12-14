"""Receiver self-attention variants for the B1 sensor-set regressor (scripts/eval/acoustic_regressor.py;
FSKA receiver pilot, notes/fska_pfn/receiver_b1_pilot.md, 9 Dec 2026).

The regressor's encoder is a stack of pre-norm transformer layers over one readout token and one token per
receiver (nn.TransformerEncoderLayer, norm_first=True, GELU feed-forward of width 4 d, no dropout). ReceiverLayer
reproduces that layer exactly (h + attn(norm1 h), then h + linear2(gelu(linear1(norm2 h)))) with a replaceable
self-attention, ReceiverAttention, in a 2 x 2 design:

    kernel  softmax   exp(q . k / sqrt(dh)), normalized over the valid keys
            fska      ELU(f) + 1 random Fourier features of paired frequencies drawn from a per-head RealNVP flow
                      (spectral_attn: f = [cos u_a + cos u_b, sin u_a + sin u_b] / (2 sqrt m), u = x . w / sqrt(dh)
                      in radians), factorized normalized aggregation, spectral penalty log q(w) - log p(w)
    proj    learned   Q, K, V from a learned input projection (nn.MultiheadAttention's in_proj)
            fixed     no query/key projection: heads of the pre-normalized token embedding itself serve as queries
                      and keys; values through a fixed orthogonal d x d matrix (seeded QR, a buffer, never trained),
                      whose column blocks give the heads mutually orthogonal value subspaces (FSKA paper Eq. 21)

Every arm keeps the learned output projection, the layer norms, residuals and feed-forward sublayer. Masks follow
PyTorch: kpm (B, S) True = absent key; the readout token (position 0) is always valid. The standard arm (softmax,
learned) keeps the original nn.TransformerEncoder in the regressor; the other arms copy its initialization through
copy_from(), and construct their own tensors without touching the global random state, so shared parameters and the
training minibatches match across arms for one seed.

Draws (fska): training draws fresh base noise per forward from a per-layer generator; evaluation uses the stored
buffer eval_noise (seed eval_seed and the layer index), so evaluation is deterministic and saved with the model.
"""
import math

import torch as t
import torch.nn as nn
import torch.nn.functional as F

from .spectral_attn import (DEN_CLAMP, HeadFlow, HeadMixture, derive_seed, kernel_attention, kernel_weights,
                            spectral_features, std_normal_logprob)

RECEIVER_KERNELS = ("softmax", "fska")
RECEIVER_PROJ = ("learned", "fixed")


def fixed_orthogonal(d, seed):
    """A (d, d) orthogonal matrix from the QR decomposition of a seeded Gaussian matrix (signs fixed by R)."""
    g = t.Generator().manual_seed(int(seed))
    q, r = t.linalg.qr(t.randn(d, d, generator=g, dtype=t.float64))
    q = q * t.sign(t.diagonal(r))[None, :]
    return q.float()


class ReceiverAttention(nn.Module):
    """Self-attention over (B, S, d) pre-normalized tokens; see the module docstring. index: the layer index (own
    draws and fixed value matrix per layer); init_seed: the run seed (block generators); value_seed: seed of the
    fixed value matrices, shared by the two fixed-projection arms."""

    def __init__(self, d, heads, kernel="softmax", proj="learned", pairs=32, flow_depth=3, flow_hidden=32,
                 scale_bound=2.0, prior_components=10, prior_floor=1e-2, eval_seed=173, value_seed=0, index=0,
                 init_seed=0):
        super().__init__()
        if kernel not in RECEIVER_KERNELS or proj not in RECEIVER_PROJ:
            raise ValueError(f"kernel must be {RECEIVER_KERNELS} and proj {RECEIVER_PROJ}, got {kernel}, {proj}")
        if d % heads:
            raise ValueError(f"width {d} is not divisible by {heads} heads")
        self.kernel, self.proj, self.H, self.dh, self.index = kernel, proj, heads, d // heads, int(index)
        with t.random.fork_rng(devices=[]):            # nn.Linear draws from the global generator
            self.in_proj = nn.Linear(d, 3 * d) if proj == "learned" else None
            self.out_proj = nn.Linear(d, d)
        if proj == "fixed":
            self.register_buffer("w_value", fixed_orthogonal(d, derive_seed(value_seed, 0xF1ED, index)))
        if kernel == "fska":
            g = t.Generator().manual_seed(derive_seed(init_seed, 0x5EC1, index))
            self.m = int(pairs)
            self.flow = HeadFlow(heads, 2 * self.dh, flow_depth, flow_hidden, scale_bound, generator=g)
            self.prior = HeadMixture(heads, 2 * self.dh, prior_components, True, prior_floor, generator=g)
            ge = t.Generator().manual_seed(derive_seed(eval_seed, 0x5EC2, index))
            self.register_buffer("eval_noise", t.randn(heads, self.m, 2 * self.dh, generator=ge))
            self._train_seed = derive_seed(init_seed, 0x5EC3, index)
            self._gen = None
        self.keep_weights = False        # diagnostics: keep the dense weights (B, H, S, S) in self.last["weights"]
        self.last = {}

    @t.no_grad()
    def copy_from(self, mha):
        """Initialize from an nn.MultiheadAttention: its input projection (learned arms) and output projection."""
        if self.in_proj is not None:
            self.in_proj.weight.copy_(mha.in_proj_weight)
            self.in_proj.bias.copy_(mha.in_proj_bias)
        self.out_proj.weight.copy_(mha.out_proj.weight)
        self.out_proj.bias.copy_(mha.out_proj.bias)

    def heads(self, x):
        """Q, K, V (B, H, S, dh) from pre-normalized tokens x (B, S, d)."""
        B, S, D = x.shape
        split = lambda y: y.reshape(B, S, self.H, self.dh).transpose(1, 2)
        if self.in_proj is not None:
            W, b = self.in_proj.weight, self.in_proj.bias
            return split(F.linear(x, W[:D], b[:D])), split(F.linear(x, W[D:2 * D], b[D:2 * D])), \
                split(F.linear(x, W[2 * D:], b[2 * D:]))
        q = split(x)
        return q, q, split(x @ self.w_value.to(x.dtype))

    def noise(self):
        z = self.eval_noise
        if self.training:
            if self._gen is None or self._gen.device != z.device:
                self._gen = t.Generator(device=z.device)
                self._gen.manual_seed(self._train_seed)
            z = t.randn(z.shape, generator=self._gen, device=z.device, dtype=z.dtype)
        return z

    def forward(self, x, kpm=None, sink=None):
        """x (B, S, d) pre-normalized tokens; kpm (B, S) True = absent key. Returns (B, S, d)."""
        B, S, D = x.shape
        Q, K, V = self.heads(x)
        if self.kernel == "softmax":
            s = Q @ K.transpose(-1, -2) / math.sqrt(self.dh)
            if kpm is not None:
                s = s.masked_fill(kpm[:, None, None, :], float("-inf"))
            A = s.softmax(-1)
            out = A @ V
            if self.keep_weights:
                self.last = {"weights": A.detach().float()}
        else:
            with t.autocast("cuda", enabled=False):
                dt = self.flow.s_w1.dtype
                Q, K, V = Q.to(dt), K.to(dt), V.to(dt)
                z = self.noise().to(dt)
                w, logdet = self.flow(z)
                a, b = w[..., :self.dh], w[..., self.dh:]
                gq, gk = spectral_features(Q, a, b, "fska"), spectral_features(K, a, b, "fska")
                out, den = kernel_attention(gq, gk, V, kpm)
                if sink is not None:
                    sink.append((std_normal_logprob(z) - logdet - self.prior.log_prob(w)).mean())
                self.last = {"den_min": den.detach().min(), "clamped": (den.detach() < DEN_CLAMP).float().mean()}
                if self.keep_weights:
                    self.last["weights"] = kernel_weights(gq.detach(), gk.detach(), kpm)
        return self.out_proj(out.transpose(1, 2).reshape(B, S, D))


class ReceiverLayer(nn.Module):
    """nn.TransformerEncoderLayer(d, heads, ffn, dropout=0, activation=gelu, batch_first, norm_first) with a
    replaceable self-attention (ReceiverAttention)."""

    def __init__(self, d, ffn, attn):
        super().__init__()
        with t.random.fork_rng(devices=[]):
            self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.linear1, self.linear2 = nn.Linear(d, ffn), nn.Linear(ffn, d)
        self.attn = attn

    @t.no_grad()
    def copy_from(self, layer):
        """Copy norms, feed-forward and attention initialization from an nn.TransformerEncoderLayer."""
        for name in ("norm1", "norm2", "linear1", "linear2"):
            getattr(self, name).load_state_dict(getattr(layer, name).state_dict())
        self.attn.copy_from(layer.self_attn)
        return self

    def forward(self, h, kpm=None, sink=None):
        h = h + self.attn(self.norm1(h), kpm, sink)
        return h + self.linear2(F.gelu(self.linear1(self.norm2(h))))


def flow_dead_entries(flow):
    """Number of HeadFlow parameter entries that cannot affect its output or log-determinant (all heads and
    coupling layers). In coupling layer k the conditioning input u = x * keep_k is zero on the free coordinates,
    so the first-layer weight rows of the free coordinates multiply zeros; the log-scale and shift are multiplied
    by (1 - keep_k), so the last-layer weight columns and biases of the conditioning coordinates are discarded.
    Both the s and the t network. These entries receive zero gradient; a compact flow would not store them."""
    keep = flow.keep                                                  # (depth, D), 1 = conditioning coordinate
    heads, hidden = flow.s_w1.shape[1], flow.s_w1.shape[-1]
    n_keep = keep.sum(-1)
    n_free = keep.size(-1) - n_keep
    per_layer = 2 * (n_free * hidden + n_keep * hidden + n_keep)      # s and t: w1 rows, w2 columns, b2 entries
    return int(per_layer.sum().item()) * heads


def parameter_audit(model):
    """Trainable parameter counts by component of a regressor built by acoustic_regressor.Net (set encoder), and
    the fixed buffers. Returns a dict of integers. model_compact / flows_compact: the same model without the flow
    entries that the coupling masks disable (flow_dead_entries); a calculated count, equal to model elsewhere."""
    body = model.body
    out = {"model": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    enc_params = list(body.inp.parameters()) + ([body.cls] if hasattr(body, "cls") else []) + list(body.enc.parameters())
    out["receiver_encoder"] = sum(p.numel() for p in enc_params if p.requires_grad)
    out["head"] = sum(p.numel() for p in body.out.parameters())
    qkv = outp = flows = priors = attn = dead = 0
    fixed = 0
    for layer in body.enc.layers if isinstance(body.enc, nn.TransformerEncoder) else body.enc:
        if isinstance(layer, ReceiverLayer):
            a = layer.attn
            qkv += 0 if a.in_proj is None else sum(p.numel() for p in a.in_proj.parameters())
            outp += sum(p.numel() for p in a.out_proj.parameters())
            if a.kernel == "fska":
                flows += sum(p.numel() for p in a.flow.parameters())
                priors += sum(p.numel() for p in a.prior.parameters())
                dead += flow_dead_entries(a.flow)
            attn += sum(p.numel() for p in a.parameters())
            fixed += sum(b.numel() for n, b in a.named_buffers() if n == "w_value")
        else:                                           # nn.TransformerEncoderLayer
            m = layer.self_attn
            qkv += m.in_proj_weight.numel() + m.in_proj_bias.numel()
            outp += sum(p.numel() for p in m.out_proj.parameters())
            attn += sum(p.numel() for p in m.parameters())
    out.update(attention=attn, qkv=qkv, out_proj=outp, flows=flows, priors=priors, fixed_value_buffers=fixed)
    out["ffn_norms_tokenizer_readout"] = out["receiver_encoder"] - attn
    out.update(flows_compact=flows - dead, model_compact=out["model"] - dead)
    return out
