"""Context-conditioned regressor (model.arch=ctxreg).

A no-context sensor-set regressor whose sensor tokens also receive a deployment
embedding computed from the context:

    context point (records + label)
        -> sensor-set encoder with the label on every sensor token
        -> one vector per context point
        -> small transformer over the context points, with a readout token
        -> deployment embedding e
    target point: sensor tokens + gate(e) -> sensor-set encoder -> head

The gate is a linear map initialized to zero, so at initialization the model is
the no-context regressor, and the context enters before the target's records
are compressed (the PFN consults it after). With spatial.ctx_gate=false the
context branch is not built and the model is the plain regressor.

spatial.ctx_mode selects how the context reaches the target:
    summary  the deployment embedding above: one vector for every target of the
             deployment (a conditional neural process).
    attn     target-specific attention, as in a PFN or a transformer neural
             process: before every layer of the target's sensor-set encoder,
             the target's readout token attends to the individual context
             tokens (the context transformer's outputs, the summary among
             them). Targets attend to the context only, never to each other.
             Each attention's output map is initialized to zero.
    both     summary and attention.

Lighter variants (defaults keep the full model, 12.95 M parameters in attn mode):
    spatial.ctx_share=true      the context points run through the target
                                encoder's transformer layers (one sensor encoder
                                for both, as the PFN) and keep their own input
                                map, which receives the label, readout token
                                and norm. Saves 4.74 M at width 256 x 6.
    spatial.ctx_pool_layers=0   no transformer over the context points: the
                                targets attend to the per-point encodings
                                directly (attn mode only). Saves 1.58 M.
    spatial.ctx_attn_layers     the target-encoder layers, counted from 1, that
                                are preceded by a context attention (default:
                                all). 0.26 M each.

Unknown sensor positions (spatial.ctx_geometry=true, B3): the model is not given
the sensor positions. A geometry stage (GeometryStage) estimates each sensor's
position and variance from the calibration points: for every sensor, a
transformer over the context points whose tokens are (the point's position,
that sensor's records), then transformer layers across the sensors. The rest of
the model runs on the estimated positions exactly as on true ones (positions
relative to their centroid, plus the log standard deviation per sensor), and the
labels are expressed relative to the estimated array centroid. The frame is
built inside the model from the context labels, so use model.frame=absolute.
The true positions, when passed, enter only an auxiliary Gaussian NLL on the
estimates (weight spatial.geo_weight); predictions never depend on them. The
trainer calls set_y_stats (label normalization) for this mode. ctx_drop is not
used in this mode: without context the positions are unknown.

Environment head (spatial.geo_env_weight > 0, geometry mode; opt-in 22 Nov 2026,
for B3-env): an extra Gaussian output of the geometry stage, read from the mean of
the present sensors' representations after the cross-sensor layers: the
deployment's range scale s = 1500 / c and vertical offset dz, standardized with
spatial.geo_env_mean / geo_env_std. The simulator's (s, dz), passed as env, enter
only an auxiliary Gaussian NLL (weight geo_env_weight), as the true sensor
positions do. Nothing in the model uses the estimate (no rescaling of the ranges
by it): the head only adds a training signal, so the network learns to infer the
environment; estimate_environment reads it out for diagnostics.

Synthetic-trained estimator (spatial.geo_type=pilot; opt-in 24 Nov 2026, notes 13.29;
default geo_type=stage, the GeometryStage above): the geometry stage is replaced by
the calibration estimator trained on synthetic tasks (scratch/context_diag/pilot_geom.py
--refine 1) and loaded from its checkpoint (spatial.geo_pilot_init, read by the
trainer). It reads only the first-arrival and peak ranges (delay features 0 and 1,
ranges / 1000 m) and the calibration positions in meters: a canonical frame from the
valid calibration points (centroid, principal axis, direction of travel), a first
network, then spatial.geo_pilot_refine passes of a second network that sees every
point relative to the current estimate (its input estimate is detached, as in the
pilot). It always runs in float32 (bfloat16 would round coordinates of several hundred
meters to meters). Its per-axis standard deviations in the canonical frame become
the diagonal of the rotated covariance in the model's frame. The auxiliary loss is
the pilot's: the Gaussian NLL of every pass in the canonical frame (weight
spatial.geo_weight). No environment head in this mode.
Two candidates per sensor (spatial.geo_pilot_mix = K > 1; opt-in 26 Nov 2026, default
1 = the single Gaussian above; a pilot_geom.py --mix K checkpoint): on a nearly straight
calibration track a sensor and its mirror image across the track line fit the ranges
almost equally well, and a single Gaussian averages them onto the line. The first network
gives K means, log sds and weight logits per sensor; the refinement passes refine every
candidate (shared network, detached input) and add their logit to the detached input
log-weights. The localizer gets the highest-weight candidate, with the mixture's second
moment about it as its variance (large when the candidates disagree); the auxiliary loss
is the mixture NLL of every pass.

True-environment bound (spatial.env_input, a list of environment parameters out of
h0, hr0, c, c2f, k; opt-in 24 Nov 2026; default null = off): the no-context network
(spatial.ctx_gate=false, required) is GIVEN the deployment's true environment,
appended to every sensor token's features (each parameter mapped to [-1, 1] over the
B2 prior, ENV_INPUT_PRIOR, as scratch/context_diag/regressor_env.py), passed as env_in
(B, E) by the trainer and the evaluator from the simulator manifests (env_input_table).
It is what a calibration context could supply at best through the environment, with
the main model's own architecture and recipe.

Context-attention kernel (spatial.ctx_kernel; opt-in 4 Dec 2026, notes/fska_pfn): softmax
(the default, every earlier run: nn.MultiheadAttention in ContextAttention, same parameter names)
or a spectral kernel, stationary_rff | fska | paired_offset (spectral_attn.SpectralContextAttention:
learned Q, K, V and output maps, a positive random-Fourier-feature kernel whose frequencies a
per-head RealNVP flow learns; spectral_* keys). Only the target-to-calibration blocks change
(ctx_mode attn|both). The spectral blocks copy the Q, K, V initialization of the softmax blocks of
the same seed and leave the global random state as those left it, so every other tensor's
initialization, the data order and the context-dropout draws match the softmax run's. In labelled
training forwards the loss adds spectral_kl_weight * R, R the blocks' mean log q - log p of their
frequency draws (the spectral penalty); nll stays the Gaussian NLL. The trainer reads detached
statistics through set_spectral_tracking / pop_spectral_stats.
Two more kernels (opt-in 4 Dec 2026, notes/fska_pfn/selection_b2_results.md): fska_scaled (fska
with the multiplier sqrt(m) before the ELU) and uniform (UniformContextAttention: the output map of
the mean learned value over the valid keys, deployment token included; its value map copies the
softmax block's value rows). set_attn_intervention rewrites the weights of trained blocks at
evaluation (fix_uniform | all_uniform, see spectral_attn.intervene_weights).

Same interface as the models in anp.py and pfn.py (forward signature and the
5-tuple (mean, var, loss, kl, nll)). The front end is always the sensor-set
one: model.spatial.encoder must be `set`, and the width is spatial.set_d_model
(num_hidden is not used).

Precision: spatial.set_bf16 runs the encoders in bfloat16 while training only.
The output head is always float32 and evaluation is all float32: bfloat16 has
8 significant bits, which rounds a coordinate of 200 to 400 m to steps of
1.5 m (0.1 m of mean error on B2).
"""

import math

import torch as t
import torch.nn as nn
import torch.nn.functional as F

from .anp import gaussian_nll, reduce_nll, DEFAULT_VAR_FLOOR
from .spectral_attn import (INTERVENTIONS, KERNELS, SPECTRAL_KERNELS, SpectralContextAttention,
                            UniformContextAttention, intervene)


# True-environment bound (spatial.env_input): the B2 environment prior, (low, high) per parameter.
ENV_INPUT_PRIOR = {"h0": (30.0, 120.0), "hr0": (1.0, 5.0), "c": (1470.0, 1540.0), "c2f": (0.70, 0.95), "k": (1.4, 2.0)}


def env_input_table(pattern, keys):
    """(max geometry id + 1, len(keys)) float32 table of the deployments' environments from the
    simulator manifests matching the glob `pattern`, each parameter mapped to [-1, 1] over
    ENV_INPUT_PRIOR (c2f = c2 / c), NaN for ids without an entry (callers check theirs).
    Returns the table and the number of manifest files."""
    import glob
    import pickle
    import numpy as np
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no manifests match {pattern}")
    env = {}
    for f in files:
        with open(f, "rb") as fh:
            env.update(pickle.load(fh)["environments"])
    T = np.full((max(int(g) for g in env) + 1, len(keys)), np.nan, np.float32)
    for g, e in env.items():
        v = dict(e, c2f=e["c2"] / e["c"])
        T[int(g)] = [(v[k] - sum(ENV_INPUT_PRIOR[k]) / 2) / ((ENV_INPUT_PRIOR[k][1] - ENV_INPUT_PRIOR[k][0]) / 2)
                for k in keys]
    return t.from_numpy(T), len(files)


def _encoder(d, heads, layers, dropout, ffn_mult=4):
    layer = nn.TransformerEncoderLayer(d, heads, ffn_mult * d, dropout=dropout, activation="gelu",
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class ContextAttention(nn.Module):
    """Pre-norm cross-attention from point tokens (B, m, d) to a deployment's
    context tokens (B, K, d). Returns the residual update; the output map is
    initialized to zero."""

    def __init__(self, d, heads):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)
        self.weight_mode = None     # evaluation-only intervention (spectral_attn.intervene)
        self.ref = None             # (n_ref, ref_valid): reference queries appended by the model (fix_uniform_pass)
        self.token_const = None     # (H,) token weights (fix_uniform_const)
        self.keep_weights = False   # diagnostics: keep the per-head weights (B, H, T, K) in self.last["weights"]
        self.last = {}

    def weights(self, q, keys, pad=None):
        """Per-head softmax weights (B, H, T, K) and values (B, H, K, dh), recomputed from the module's
        own projections (nn.MultiheadAttention without dropout)."""
        a = self.attn
        B, T, D = q.shape
        H = a.num_heads
        W, b = a.in_proj_weight, a.in_proj_bias
        split = lambda x: x.reshape(B, x.size(1), H, D // H).transpose(1, 2)
        Q = split(F.linear(self.norm(q), W[:D], b[:D]))
        K = split(F.linear(keys, W[D:2 * D], b[D:2 * D]))
        V = split(F.linear(keys, W[2 * D:], b[2 * D:]))
        s = Q @ K.transpose(-1, -2) / math.sqrt(D // H)
        if pad is not None:
            s = s.masked_fill(pad[:, None, None, :], float("-inf"))
        return s.softmax(-1), V

    def forward(self, q, keys, pad=None):               # pad (B, K): True = not a key
        if self.weight_mode is None:
            out = self.attn(self.norm(q), keys, keys, key_padding_mask=pad, need_weights=False)[0]
            if self.keep_weights:
                self.last = {"weights": self.weights(q, keys, pad)[0].detach()}
            return out
        A, V = self.weights(q, keys, pad)
        A = intervene(A, pad, self.weight_mode, self.ref, self.token_const)
        if self.keep_weights:
            self.last = {"weights": A.detach()}
        B, T, D = q.shape
        return self.attn.out_proj((A @ V).transpose(1, 2).reshape(B, T, D))


class SetBody(nn.Module):
    """Transformer over one point's sensor tokens, read out through a learned
    token (as anp.SensorSetEncoder). Optional per-point inputs: extra (P, E),
    appended to every sensor token's features; cond (P, d), added to every token
    after the input map; cross = (blocks, keys (B, K, d), pad (B, K)), where the
    P points are B groups of P // B and, before each layer, every point's readout
    token attends to its group's keys through that layer's block (blocks maps
    the layer index, as a string, to its block; layers without one are plain).
    A fourth element, a list, is passed to every block as sink= (spectral blocks
    append their penalty to it).
    With layers=0 the body has no transformer layers of its own and forward is
    given another body's through `layers` (a shared encoder). pos_dim: per-sensor
    position features (2: the position; 4 in geometry mode: position and log
    standard deviation). ffn_mult: feed-forward width of each layer, in units of d."""

    def __init__(self, tau, d, layers, heads, dropout=0.0, extra=0, pos_dim=2, ffn_mult=4):
        super().__init__()
        self.norm_mode = "standardize"                  # the trainer sets the stats
        self.register_buffer("x_mean", t.zeros(1))
        self.register_buffer("x_scale", t.ones(1))
        self.inp = nn.Sequential(nn.Linear(tau + pos_dim + extra, d), nn.GELU(), nn.Linear(d, d))
        self.readout = nn.Parameter(t.zeros(1, 1, d))
        self.layers = _encoder(d, heads, layers, dropout, ffn_mult) if layers > 0 else None
        self.norm = nn.LayerNorm(d)

    def set_acoustic_stats(self, mean, std):
        self.x_mean.fill_(float(mean))
        self.x_scale.fill_(float(std) + 1e-8)

    def forward(self, tok, rel, kpm=None, extra=None, cond=None, cross=None, layers=None):
        """tok (P, S, tau) standardized records, rel (P, S, pos_dim) sensor
        positions, kpm (P, S) True = sensor absent. Returns (P, d)."""
        layers = self.layers if layers is None else layers
        P, S, _ = tok.shape
        feats = [tok, rel.to(tok.dtype)]
        if extra is not None:
            feats.append(extra[:, None, :].expand(P, S, extra.size(-1)).to(tok.dtype))
        h = self.inp(t.cat(feats, -1))
        h = t.cat([self.readout.expand(P, -1, -1).to(h.dtype), h], 1)
        if cond is not None:
            h = h + cond[:, None, :].to(h.dtype)
        if kpm is not None:
            kpm = t.cat([t.zeros(P, 1, dtype=t.bool, device=tok.device), kpm], 1)
        if cross is None:
            return self.norm(layers(h, src_key_padding_mask=kpm)[:, 0])
        blocks, keys, pad = cross[:3]
        kw = {"sink": cross[3]} if len(cross) > 3 else {}
        B = keys.size(0)
        for i, layer in enumerate(layers.layers):
            if str(i) in blocks:
                q = h[:, 0].reshape(B, P // B, -1)
                q = q + blocks[str(i)](q, keys, pad, **kw).to(q.dtype)
                h = t.cat([q.reshape(P, 1, -1), h[:, 1:]], 1)
            h = layer(h, src_key_padding_mask=kpm)
        return self.norm(h[:, 0])


class GeometryStage(nn.Module):
    """Sensor positions from the calibration points (spatial.ctx_geometry).

    For each sensor, a transformer over the context points read out through a
    learned token; a point's token is (its position relative to the context
    points' centroid, the sensor's records at that point). Then transformer
    layers across the present sensors and a float32 head. Positions are in units
    of pos_scale meters relative to the context points' centroid; returns the
    mean (B, S, 2) and variance (B, S, 2), and with env=True the environment
    head's standardized (s, dz) mean (B, 2) and variance (B, 2) (else None)."""

    VAR_FLOOR = 1e-4                                    # (0.01 pos_scale)^2: 1 m^2 at 100 m

    def __init__(self, tau, d, layers, sensor_layers, heads, env=False):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(2 + tau, d), nn.GELU(), nn.Linear(d, d))
        self.readout = nn.Parameter(t.zeros(1, 1, d))
        self.points = _encoder(d, heads, layers, 0.0)
        self.sensors = _encoder(d, heads, sensor_layers, 0.0) if sensor_layers > 0 else None
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 4))
        # Environment head (spatial.geo_env_weight > 0): from the mean over the present sensors.
        self.env = (nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 4))
                    if env else None)

    def forward(self, tok, yrel, km, kpm=None):
        """tok (B, n, S, tau) standardized context records; yrel (B, n, 2) context
        positions relative to their centroid, in pos_scale units; km (B, n) True =
        valid context point; kpm (B, S) True = sensor absent."""
        B, n, S, _ = tok.shape
        x = t.cat([yrel[:, :, None, :].expand(B, n, S, 2).to(tok.dtype), tok], -1)
        h = self.inp(x.transpose(1, 2).reshape(B * S, n, -1))
        h = t.cat([self.readout.expand(B * S, -1, -1).to(h.dtype), h], 1)
        pad = t.cat([t.zeros(B, 1, dtype=t.bool, device=tok.device), ~km], 1)
        pad = pad[:, None].expand(B, S, n + 1).reshape(B * S, n + 1)
        h = self.points(h, src_key_padding_mask=pad)[:, 0].reshape(B, S, -1)
        if self.sensors is not None:
            h = self.sensors(h, src_key_padding_mask=kpm)
        env = None
        with t.autocast("cuda", enabled=False):          # float32 heads, as the model's
            hf = h.float()
            out = self.head(self.norm(hf))
            if self.env is not None:
                w = (t.ones(B, S, 1, device=hf.device) if kpm is None
                     else (~kpm)[..., None].to(hf.dtype))
                e = self.env((hf * w).sum(1) / w.sum(1).clamp_min(1.0))
                emu, eraw = e.chunk(2, dim=-1)
                env = (emu, self.VAR_FLOOR + F.softplus(eraw))
        mu, raw = out.chunk(2, dim=-1)
        return mu, self.VAR_FLOOR + F.softplus(raw), env


def _canon(P, km):
    """Canonical frame of the valid calibration points (as pilot_geom.canon, with a
    mask): origin at their centroid, x along their principal axis, oriented from the
    first valid point to the last. P (B, n, 2) m, km (B, n) True = valid. Returns
    (origin (B, 2), R (B, 2, 2)); x_c = (x - o) @ R and x = o + R x_c."""
    w = km.to(P.dtype)[..., None]
    o = (P * w).sum(1) / w.sum(1).clamp_min(1.0)
    X = (P - o[:, None]) * w
    Cxx = (X[..., 0] ** 2).sum(1); Cyy = (X[..., 1] ** 2).sum(1); Cxy = (X[..., 0] * X[..., 1]).sum(1)
    th = 0.5 * t.atan2(2 * Cxy, Cxx - Cyy)
    u = t.stack([t.cos(th), t.sin(th)], -1)
    n = km.size(1)
    first = km.to(t.int8).argmax(1)                                    # first valid point
    last = n - 1 - km.flip(1).to(t.int8).argmax(1)                      # last valid point
    ar = t.arange(P.size(0), device=P.device)
    sgn = t.sign(((X[ar, last] - X[ar, first]) * u).sum(-1))
    sgn = t.where(sgn == 0, t.ones_like(sgn), sgn)
    u = u * sgn[:, None]
    R = t.stack([u, t.stack([-u[:, 1], u[:, 0]], -1)], -1)             # columns u, perp(u)
    return o, R


class PilotNet(nn.Module):
    """One network of the synthetic-trained estimator (pilot_geom.Est, same parameter
    names so its checkpoint loads; heads 6, feed-forward 2 d), with padding masks:
    per sensor, a transformer over the calibration points' tokens and attention
    pooling, then a transformer across the sensors and a head (mean 2, log sd 2, in
    the canonical frame) plus the pilot's environment head (unused here)."""

    def __init__(self, d, layers, xlayers, nin, nout=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(nin, d), nn.GELU(), nn.Linear(d, d))
        mk = lambda: nn.TransformerEncoderLayer(d, 6, 2 * d, dropout=0.0, batch_first=True,
                                                norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(mk(), layers, enable_nested_tensor=False)
        self.q = nn.Parameter(t.randn(1, 1, d) / d ** 0.5)
        self.pool = nn.MultiheadAttention(d, 6, batch_first=True)
        self.xenc = nn.TransformerEncoder(mk(), xlayers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, nout))
        self.env = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))

    def forward(self, f, pad, kpm=None):
        """f (B, n, S, nin); pad (B, n) True = not a point (never a whole row); kpm (B, S)
        True = sensor absent. Returns mean (B, S, 2), log sd (B, S, 2)."""
        o = self.raw(f, pad, kpm)
        return o[..., :2], o[..., 2:4].clamp(-9, 3)

    def raw(self, f, pad, kpm=None):
        """As forward; returns the head output (B, S, nout)."""
        B, n, S, nin = f.shape
        h = self.inp(f.permute(0, 2, 1, 3).reshape(B * S, n, nin))
        pp = pad[:, None].expand(B, S, n).reshape(B * S, n)
        h = self.enc(h, src_key_padding_mask=pp)
        h = self.pool(self.q.expand(B * S, 1, -1), h, h, key_padding_mask=pp, need_weights=False)[0]
        h = self.xenc(h.reshape(B, S, -1), src_key_padding_mask=kpm)
        return self.head(h)


class PilotGeometry(nn.Module):
    """Sensor positions from the calibration points with the synthetic-trained
    estimator (spatial.geo_type=pilot, see the module docstring). Returns, as
    GeometryStage, the mean (B, S, 2) and variance (B, S, 2) in pos_scale units
    relative to the calibration points' centroid, and None (no environment head).
    The last forward's passes and frame are kept for aux_nll."""

    SD_FLOOR_KM = 1e-4                                  # 0.1 m, as the pilot

    def __init__(self, n_sensors, pos_scale, d=192, layers=4, xlayers=2, refine=1, mix=1):
        super().__init__()
        if refine < 1:
            raise ValueError("spatial.geo_pilot_refine must be >= 1 (the pilot was trained with one pass)")
        if mix < 1:
            raise ValueError("spatial.geo_pilot_mix must be >= 1")
        self.S, self.pos_scale, self.refine, self.mix = n_sensors, pos_scale, refine, mix
        self.est = PilotNet(d, layers, xlayers, nin=4, nout=4 if mix == 1 else 5 * mix)
        self.ref = PilotNet(d, layers, xlayers, nin=6, nout=4 if mix == 1 else 5)
        self.passes = self.frame = None

    def forward(self, cx, prel, km, kpm=None):
        """cx (B, n, tau * S) raw tau-major records; prel (B, n, 2) calibration positions
        in meters relative to their centroid; km (B, n) True = valid point; kpm (B, S)
        True = sensor absent."""
        S = self.S
        with t.autocast("cuda", enabled=False):
            cx, P = cx.float(), prel.float()
            fs, pk = cx[..., :S], cx[..., S:2 * S]                     # ranges in km
            o, R = _canon(P, km)
            pad = ~km
            empty = pad.all(1)
            if empty.any():                                            # no valid point: finite output
                pad = pad.clone(); pad[empty, 0] = False
            B, n, _ = P.shape
            Xc = t.einsum("bni,bij->bnj", P - o[:, None], R) / 1000.0
            f = t.cat([Xc[:, :, None].expand(B, n, S, 2), pk[..., None], fs[..., None]], -1)
            if self.mix > 1:
                return self._forward_mix(f, P, pk, fs, o, R, pad, kpm)
            mu, ls = self.est(f, pad, kpm)
            G = t.einsum("bsj,bij->bsi", mu * 1000.0, R) + o[:, None]   # meters
            passes = [(G, ls)]
            for _ in range(self.refine):
                G = G.detach()
                rel = P[:, :, None] - G[:, None]                          # (B, n, S, 2) m
                relc = t.einsum("bnsi,bij->bnsj", rel, R)
                dist = rel.norm(dim=-1)
                f = t.cat([relc / 1000.0, dist[..., None] / 1000.0, pk[..., None], fs[..., None],
                           (pk * 1000.0 - dist)[..., None] / 10.0], -1)
                dmu, ls = self.ref(f, pad, kpm)
                G = G + t.einsum("bsj,bij->bsi", dmu * 10.0, R)
                passes.append((G, ls))
            self.passes, self.frame = passes, (o, R)
            sd = t.exp(ls) + self.SD_FLOOR_KM                             # km, canonical axes
            var = t.einsum("bij,bsj->bsi", R ** 2, sd ** 2) * (1000.0 / self.pos_scale) ** 2
            return G / self.pos_scale, var, None

    def _forward_mix(self, f, P, pk, fs, o, R, pad, kpm):
        """geo_pilot_mix = K > 1 (called inside forward, float32): K candidates per sensor."""
        S, K = self.S, self.mix
        B, n = P.shape[:2]
        out = self.est.raw(f, pad, kpm)
        mu = out[..., :2 * K].reshape(B, S, K, 2)
        ls = out[..., 2 * K:4 * K].reshape(B, S, K, 2).clamp(-9, 3)
        logp = t.log_softmax(out[..., 4 * K:5 * K], -1)
        G = t.einsum("bskj,bij->bski", mu * 1000.0, R) + o[:, None, None]       # meters
        passes = [(G, ls, logp)]
        Pf, pkf, fsf, Rf, padf = (x.repeat_interleave(K, 0) for x in (P, pk, fs, R, pad))   # row b * K + k
        kpmf = None if kpm is None else kpm.repeat_interleave(K, 0)
        for _ in range(self.refine):
            G = G.detach()
            Gf = G.permute(0, 2, 1, 3).reshape(B * K, S, 2)
            rel = Pf[:, :, None] - Gf[:, None]
            relc = t.einsum("bnsi,bij->bnsj", rel, Rf)
            dist = rel.norm(dim=-1)
            f2 = t.cat([relc / 1000.0, dist[..., None] / 1000.0, pkf[..., None], fsf[..., None],
                        (pkf * 1000.0 - dist)[..., None] / 10.0], -1)
            o2 = self.ref.raw(f2, padf, kpmf).reshape(B, K, S, 5).permute(0, 2, 1, 3)   # (B, S, K, 5)
            G = G + t.einsum("bskj,bij->bski", o2[..., :2] * 10.0, R)
            ls = o2[..., 2:4].clamp(-9, 3)
            logp = t.log_softmax(logp.detach() + o2[..., 4], -1)
            passes.append((G, ls, logp))
        self.passes, self.frame = passes, (o, R)
        kb = logp.argmax(-1)                                                   # (B, S) MAP candidate
        Gm = G.gather(2, kb[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        mc = t.einsum("bski,bij->bskj", G - o[:, None, None], R) / 1000.0        # canonical km
        mm = t.einsum("bsi,bij->bsj", Gm - o[:, None], R) / 1000.0
        sd = t.exp(ls) + self.SD_FLOOR_KM
        v = (logp.exp()[..., None] * (sd ** 2 + (mc - mm[:, :, None]) ** 2)).sum(2)   # second moment about the MAP
        var = t.einsum("bij,bsj->bsi", R ** 2, v) * (1000.0 / self.pos_scale) ** 2
        return Gm / self.pos_scale, var, None

    def aux_nll(self, tgt, present):
        """The pilot's loss on the last forward: Gaussian NLL in the canonical frame (km),
        mean over the present sensors and the two axes, summed over the passes. tgt
        (B, S, 2) true positions in meters relative to the calibration centroid,
        present (B, S, 1). geo_pilot_mix > 1: the mixture NLL per sensor, halved (per axis)."""
        o, R = self.frame
        with t.autocast("cuda", enabled=False):
            tc = t.einsum("bsi,bij->bsj", tgt.float() - o[:, None], R) / 1000.0
            tot = 0.0
            if self.mix > 1:
                for G, ls, logp in self.passes:
                    mu = t.einsum("bski,bij->bskj", G - o[:, None, None], R) / 1000.0
                    sd = t.exp(ls) + self.SD_FLOOR_KM
                    ll = (-0.5 * ((mu - tc[:, :, None]) / sd) ** 2 - t.log(sd)).sum(-1)
                    g = -t.logsumexp(logp + ll, -1)[..., None]                 # (B, S, 1)
                    tot = tot + (g * present).sum() / (2 * present.sum()).clamp_min(1.0)
                return tot
            for G, ls in self.passes:
                mu = t.einsum("bsi,bij->bsj", G - o[:, None], R) / 1000.0
                sd = t.exp(ls) + self.SD_FLOOR_KM
                g = (0.5 * ((mu - tc) / sd) ** 2 + t.log(sd)).sum(-1, keepdim=True)
                tot = tot + (g * present).sum() / (2 * present.sum()).clamp_min(1.0)
            return tot


class ContextRegressor(nn.Module):
    def __init__(self, num_hidden, input_dim, output_dim, dropout=0.1, spatial_cfg=None):
        super().__init__()
        get = (spatial_cfg or {}).get
        if not get("enabled", False) or str(get("encoder", "legacy")).lower() != "set":
            raise ValueError("ctxreg needs model.spatial.enabled=true and spatial.encoder=set")
        S = int(get("n_sensors", 10))
        assert input_dim % S == 0, f"feat_dim {input_dim} not divisible by n_sensors {S}"
        self.n_sensors, self.tau, self.output_dim = S, input_dim // S, output_dim
        d = self.d_model = int(get("set_d_model", 256))
        layers, heads = int(get("set_layers", 6)), int(get("set_heads", 8))
        drop = float(get("set_dropout", 0.0))
        # Feed-forward width of the sensor-set and context layers, in units of d
        # (4, the default, is the standard transformer and every run before 18 Nov 2026).
        ffn = int(get("set_ffn_mult", 4))
        self.pos_scale = float(get("set_pos_scale", 100.0))
        self.bf16 = bool(get("set_bf16", True))
        self.ctx_gate = bool(get("ctx_gate", True))
        self.ctx_mode = str(get("ctx_mode", "summary")).lower()
        if self.ctx_mode not in ("summary", "attn", "both"):
            raise ValueError(f"spatial.ctx_mode must be summary|attn|both, got {self.ctx_mode}")
        # Training only: probability of hiding a sample's whole context, so the
        # model keeps working (as the plain regressor) when it has none.
        self.ctx_drop = float(get("ctx_drop", 0.0))
        # Lighter variants, see the module docstring.
        self.ctx_share = bool(get("ctx_share", False))
        pool_layers = int(get("ctx_pool_layers", 2))
        attn_layers = get("ctx_attn_layers", None)
        attn_layers = list(range(1, layers + 1)) if attn_layers is None else sorted(int(i) for i in attn_layers)
        if any(i < 1 or i > layers for i in attn_layers):
            raise ValueError(f"spatial.ctx_attn_layers must lie in 1..{layers}, got {attn_layers}")
        if pool_layers == 0 and self.ctx_gate and self.ctx_mode != "attn":
            raise ValueError("spatial.ctx_pool_layers=0 needs spatial.ctx_mode=attn "
                             "(the summary is the context transformer's readout)")
        # Context-attention kernel, see the module docstring (defaults = the configuration file's,
        # also for checkpoints written before these keys existed).
        self.ctx_kernel = str(get("ctx_kernel", "softmax")).lower()
        if self.ctx_kernel not in KERNELS:
            raise ValueError(f"spatial.ctx_kernel must be {'|'.join(KERNELS)}, got {self.ctx_kernel}")
        self.spectral = self.ctx_kernel in SPECTRAL_KERNELS
        if self.ctx_kernel != "softmax" and not (self.ctx_gate and self.ctx_mode in ("attn", "both")):
            raise ValueError(f"spatial.ctx_kernel={self.ctx_kernel} replaces the context attention: it needs "
                             "spatial.ctx_gate=true and spatial.ctx_mode=attn|both")
        self.spectral_kl_weight = float(get("spectral_kl_weight", 0.001))
        if self.spectral_kl_weight < 0:
            raise ValueError(f"spatial.spectral_kl_weight must be >= 0, got {self.spectral_kl_weight}")
        self.spectral_cfg = {
            "kernel": self.ctx_kernel, "pairs": int(get("spectral_pairs", 32)),
            "flow_depth": int(get("spectral_flow_depth", 3)), "flow_hidden": int(get("spectral_flow_hidden", 32)),
            "rho": float(get("spectral_rho", 0.9)), "prior_components": int(get("spectral_prior_components", 10)),
            "prior_trainable": bool(get("spectral_prior_trainable", True)),
            "prior_floor": float(get("spectral_prior_floor", 0.01)),
            "scale_bound": float(get("spectral_scale_bound", 2.0)),
            "eval_seed": int(get("spectral_eval_seed", 173)), "phase": str(get("spectral_phase", "sqrt_d")).lower(),
        } if self.spectral else None
        self.spectral_track = False                     # set_spectral_tracking
        self._attn_ref = False                          # set_attn_intervention(fix_uniform_pass): reference queries
        self._spec_log = []
        # Unknown sensor positions, see the module docstring.
        self.ctx_geometry = bool(get("ctx_geometry", False))
        if self.ctx_geometry and not self.ctx_gate:
            raise ValueError("spatial.ctx_geometry=true needs spatial.ctx_gate=true "
                             "(the positions come from the context)")
        pos_dim = 4 if self.ctx_geometry else 2
        if self.ctx_geometry:
            self.ctx_drop = 0.0
            self.geo_weight = float(get("geo_weight", 1.0))
            self.geo_env_weight = float(get("geo_env_weight", 0.0))
            self.geo_type = str(get("geo_type", "stage")).lower()
            if self.geo_type == "stage":
                self.geometry = GeometryStage(self.tau, int(get("geo_d_model", 128)), int(get("geo_layers", 2)),
                                              int(get("geo_sensor_layers", 1)), int(get("geo_heads", 4)),
                                              env=self.geo_env_weight > 0)
            elif self.geo_type == "pilot":
                if self.geo_env_weight > 0:
                    raise ValueError("spatial.geo_type=pilot has no environment head (set geo_env_weight=0)")
                if self.tau < 2:
                    raise ValueError("spatial.geo_type=pilot reads delay features 0 and 1 (first-arrival "
                                     f"and peak ranges); the records have tau={self.tau}")
                self.geometry = PilotGeometry(S, self.pos_scale, int(get("geo_pilot_d", 192)),
                                              int(get("geo_pilot_layers", 4)), int(get("geo_pilot_xlayers", 2)),
                                              int(get("geo_pilot_refine", 1)), int(get("geo_pilot_mix", 1)))
            else:
                raise ValueError(f"spatial.geo_type must be stage|pilot, got {self.geo_type}")
            # True: the localizer reads the estimates detached, so the geometry is trained by
            # its auxiliary loss only (opt-in 24 Nov 2026; default false = end to end).
            self.geo_detach = bool(get("geo_detach", False))
            if self.geo_env_weight > 0:   # standardization of (s, dz); from the config, not saved
                self.register_buffer("env_mean", t.tensor([float(v) for v in get("geo_env_mean", [0.9967, 72.0])]),
                                     persistent=False)
                self.register_buffer("env_std", t.tensor([float(v) for v in get("geo_env_std", [0.0134, 26.0])]),
                                     persistent=False)
            # Label normalization of the caller (set by the trainer); saved in the state_dict.
            self.register_buffer("y_mean", t.zeros(output_dim))
            self.register_buffer("y_std", t.ones(output_dim))

        # True-environment bound, see the module docstring.
        self.env_keys = [str(k) for k in (get("env_input", None) or [])]
        if self.env_keys:
            bad = [k for k in self.env_keys if k not in ENV_INPUT_PRIOR]
            if bad or self.ctx_gate or self.ctx_geometry:
                raise ValueError(f"spatial.env_input (keys {sorted(ENV_INPUT_PRIOR)}; got {self.env_keys}) is the "
                                 "true-environment bound: it needs ctx_gate=false and ctx_geometry=false")
        # Named spatial_encoder so the trainer sets the record statistics on it.
        self.spatial_encoder = SetBody(self.tau, d, layers, heads, drop, extra=len(self.env_keys),
                                       pos_dim=pos_dim, ffn_mult=ffn)
        if self.ctx_gate:
            self.ctx_encoder = SetBody(self.tau, d, 0 if self.ctx_share else int(get("ctx_layers", layers)),
                                       heads, drop, extra=output_dim, pos_dim=pos_dim, ffn_mult=ffn)
            self.ctx_readout = nn.Parameter(t.zeros(1, 1, d))
            self.ctx_pool = _encoder(d, heads, pool_layers, drop, ffn) if pool_layers > 0 else None
            self.ctx_norm = nn.LayerNorm(d)
            if self.ctx_mode in ("summary", "both"):
                self.gate = nn.Linear(d, d)
                nn.init.zeros_(self.gate.weight)
                nn.init.zeros_(self.gate.bias)
            if self.ctx_mode in ("attn", "both"):
                # Keyed by the 0-based layer index (the keys of the earlier ModuleList).
                blocks = {str(i - 1): ContextAttention(d, heads) for i in attn_layers}
                if self.spectral:
                    # The softmax blocks above drew from the global generator as in a softmax run; the
                    # spectral blocks copy their Q, K, V initialization and draw from their own generators.
                    blocks = {k: self._spectral_block(d, heads, int(k), b) for k, b in blocks.items()}
                elif self.ctx_kernel == "uniform":          # the same, with the value rows only
                    blocks = {k: self._uniform_block(d, heads, b) for k, b in blocks.items()}
                self.ctx_attn = nn.ModuleDict(blocks)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2 * output_dim))
        # Variance floor (see anp.set_var_floor), not saved in the state_dict.
        self.register_buffer("var_floor", t.tensor(DEFAULT_VAR_FLOOR), persistent=False)

    def _spectral_block(self, d, heads, index, softmax_block):
        """A SpectralContextAttention for layer key `index` with the Q, K, V initialization of
        `softmax_block`; its own generators are seeded from the global seed (the training seed)."""
        c = self.spectral_cfg
        blk = SpectralContextAttention(
            d, heads, c["kernel"], pairs=c["pairs"], flow_depth=c["flow_depth"], flow_hidden=c["flow_hidden"],
            rho=c["rho"], prior_components=c["prior_components"], prior_trainable=c["prior_trainable"],
            prior_floor=c["prior_floor"], scale_bound=c["scale_bound"], eval_seed=c["eval_seed"],
            phase=c["phase"], index=index, init_seed=t.initial_seed())
        blk.copy_projections(softmax_block)
        return blk

    @staticmethod
    def _uniform_block(d, heads, softmax_block):
        blk = UniformContextAttention(d, heads)
        blk.copy_projections(softmax_block)
        return blk

    def set_attn_intervention(self, mode=None, layers=None, token_const=None):
        """Evaluation-only rewrite of the context-attention weights (spectral_attn.intervene): mode
        fix_uniform | all_uniform | fix_uniform_pass | fix_uniform_pass_rest | fix_uniform_passdiag |
        fix_uniform_const | None (the
        trained weights), in the blocks before the given target-encoder layers (counted from 1, as
        spatial.ctx_attn_layers; None = every block). token_const (fix_uniform_const): {layer: H token
        weights} for every selected layer. fix_uniform_pass makes forward append the calibration records
        to the targets as reference queries (their outputs are dropped); fix_uniform_pass_rest appends
        forward's ref_x instead (other records of the calibration pass). Values, output maps, residuals
        and masks are unchanged."""
        if mode is not None and mode not in INTERVENTIONS:
            raise ValueError(f"attention intervention must be {'|'.join(INTERVENTIONS)} or None, got {mode!r}")
        blocks = getattr(self, "ctx_attn", None)
        if blocks is None:
            raise ValueError("set_attn_intervention needs context-attention blocks (ctx_mode attn|both)")
        have = sorted(int(k) + 1 for k in blocks)
        layers = have if layers is None else sorted(int(x) for x in layers)
        if not set(layers) <= set(have):
            raise ValueError(f"no context-attention block before layer(s) {sorted(set(layers) - set(have))} (have {have})")
        if mode == "fix_uniform_const":
            if token_const is None or not set(layers) <= {int(x) for x in token_const}:
                raise ValueError(f"fix_uniform_const needs token_const for layers {layers}")
        for k, blk in blocks.items():
            on = int(k) + 1 in layers
            blk.weight_mode = mode if on else None
            blk.ref = None
            blk.token_const = None
            if on and mode == "fix_uniform_const":
                c = t.as_tensor({int(x): v for x, v in token_const.items()}[int(k) + 1], dtype=t.float32)
                if c.numel() != getattr(blk, "H", None) and c.numel() != getattr(getattr(blk, "attn", None), "num_heads", None):
                    raise ValueError(f"token_const for layer {int(k) + 1}: {c.numel()} values, one per head expected")
                blk.token_const = c
        self._attn_ref = {"fix_uniform_pass": "calib", "fix_uniform_pass_rest": "rest"}.get(mode, False)
        return layers

    @property
    def attn_ref_source(self):
        """Reference queries the current intervention needs: "calib" (the calibration records, appended by
        forward), "rest" (ref_x, other records of the calibration pass, given by the caller) or None."""
        return self._attn_ref or None

    def set_spectral_tracking(self, on=True):
        """Record detached statistics of the spectral blocks at every forward (the trainer turns this
        on; read and reset with pop_spectral_stats). No effect with the softmax kernel."""
        self.spectral_track = bool(on) and self.spectral
        for b in (self.ctx_attn.values() if self.spectral else ()):
            b.track = self.spectral_track
        self._spec_log = []

    def pop_spectral_stats(self):
        """Statistics recorded since the last call: number of forwards n; kl, the mean spectral penalty R
        of the labelled training forwards (NaN in eval mode); den_min, the smallest raw attention
        denominator; clamp_frac, the mean fraction of denominators below the clamp; w_rms, the
        frequencies' root mean square; eval mode only: entropy (normalized, 1 = uniform weights) and
        peak (max weight x valid keys, 1 = uniform), averaged over the blocks. {} if none."""
        if not self._spec_log:
            return {}
        a = t.stack(self._spec_log).float().cpu()
        self._spec_log = []

        def red(col, op):
            v = a[:, col][~t.isnan(a[:, col])]
            return float(op(v)) if v.numel() else float("nan")
        return {"n": a.size(0), "kl": red(0, t.mean), "den_min": red(1, t.min), "clamp_frac": red(2, t.mean),
                "w_rms": red(3, t.mean), "entropy": red(4, t.mean), "peak": red(5, t.mean)}

    def _track_spectral(self, R):
        blocks = list(self.ctx_attn.values())
        last = lambda k: t.stack([b.last[k] for b in blocks])
        nan = blocks[0].last["den_min"].new_tensor(float("nan"))
        row = [nan if R is None else R.detach().float(), last("den_min").min(), last("clamped").mean(),
               last("w_rms").mean()]
        for k in ("entropy", "peak"):
            row.append(t.stack([b.last.get(k, nan) for b in blocks]).mean())
        self._spec_log.append(t.stack(row))

    def set_y_stats(self, y_mean=None, y_std=None):
        """Label normalization of the caller (geometry mode only)."""
        if y_mean is not None:
            self.y_mean.copy_(t.as_tensor(y_mean, dtype=t.float32))
        if y_std is not None:
            self.y_std.copy_(t.as_tensor(y_std, dtype=t.float32))

    def _geometry(self, context_x, context_y, context_mask, kpm):
        """Geometry mode: estimated sensor positions from the context.
        Returns (pos (B, S, 2) and var (B, S, 2) in pos_scale units relative to
        c_src, c_src (B, 2) the context points' centroid in normalized label units,
        env: the environment head's standardized (mean, var), or None)."""
        B, n, _ = context_x.shape
        km = (t.ones(B, n, dtype=t.bool, device=context_x.device) if context_mask is None
              else context_mask.to(t.bool))
        w = km.to(context_y.dtype)[..., None]
        c_src = (context_y[..., :2] * w).sum(1) / w.sum(1).clamp_min(1.0)             # (B, 2)
        if self.geo_type == "pilot":                    # raw ranges, positions in meters
            prel = (context_y[..., :2] - c_src[:, None]) * self.y_std[:2]
            pos, var, env = self.geometry(context_x, prel, km, kpm)
            return pos, var, c_src, env
        yrel = (context_y[..., :2] - c_src[:, None]) * self.y_std[:2] / self.pos_scale
        pos, var, env = self.geometry(self._tokens(context_x), yrel, km, kpm)
        return pos, var, c_src, env

    def load_geometry_pilot(self, path):
        """Load a pilot_geom.py --refine checkpoint into the estimator (geo_type=pilot):
        its first network and refinement network, strictly; the sizes must match."""
        if getattr(self, "geo_type", None) != "pilot":
            raise ValueError("load_geometry_pilot needs spatial.ctx_geometry=true and geo_type=pilot")
        ck = t.load(path, map_location="cpu", weights_only=False)
        a = ck["args"] if isinstance(ck["args"], dict) else vars(ck["args"])
        g = self.geometry
        want = {"d": g.est.inp[0].out_features, "layers": len(g.est.enc.layers),
                "xlayers": len(g.est.xenc.layers), "refine": g.refine, "mix": g.mix}
        got = {k: int(a.get(k, 1)) for k in want}       # checkpoints before 26 Nov 2026: no "mix" (= 1)
        if got != want or ck.get("ref") is None:
            raise ValueError(f"pilot checkpoint {path} has {got} (refinement network: "
                             f"{ck.get('ref') is not None}); the model has {want}")
        g.est.load_state_dict(ck["model"])
        g.ref.load_state_dict(ck["ref"])
        return sum(p.numel() for p in g.parameters())

    def estimate_geometry(self, context_x, context_y, context_mask=None, sensor_mask=None):
        """Estimated sensor positions and standard deviations in meters, absolute
        frame; context_y in normalized label units (as forward)."""
        kpm = None if sensor_mask is None else ~sensor_mask.to(t.bool)
        pos, var, c_src, _ = self._geometry(context_x, context_y, context_mask, kpm)
        ys = self.y_std[:2]
        return (c_src[:, None] * ys + self.y_mean[:2] + pos * self.pos_scale,
                var.sqrt() * self.pos_scale)

    def estimate_environment(self, context_x, context_y, context_mask=None, sensor_mask=None):
        """Environment head (spatial.geo_env_weight > 0): the deployment's estimated
        (s = 1500 / c, dz in meters) and their standard deviations, (B, 2) each;
        context_y in normalized label units (as forward)."""
        if getattr(self, "geometry", None) is None or self.geometry.env is None:
            raise ValueError("the model has no environment head (spatial.geo_env_weight = 0)")
        kpm = None if sensor_mask is None else ~sensor_mask.to(t.bool)
        _, _, _, (emu, evar) = self._geometry(context_x, context_y, context_mask, kpm)
        return emu * self.env_std + self.env_mean, evar.sqrt() * self.env_std

    def _tokens(self, x):
        """(..., tau * S) tau-major records -> standardized (..., S, tau)."""
        se = self.spatial_encoder
        tok = x.reshape(*x.shape[:-1], self.tau, self.n_sensors).transpose(-1, -2)
        return (tok - se.x_mean) / se.x_scale

    def embed_context(self, context_x, context_y, rel, kpm, context_mask=None):
        """Context tokens (B, 1 + n, d) and their padding mask (True = not a key)
        from the context points marked in context_mask. Token 0 is the deployment
        embedding (without a context transformer, a learned constant); it is
        always present, also with an empty context."""
        B, n, _ = context_x.shape
        dev = context_x.device
        km = (t.ones(B, n, dtype=t.bool, device=dev) if context_mask is None
              else context_mask.to(t.bool))
        if self.training and self.ctx_drop > 0:
            km = km & (t.rand(B, 1, device=dev) >= self.ctx_drop)
        c = t.zeros(B, 1 + n, self.d_model, device=dev, dtype=self.ctx_readout.dtype)
        c[:, 0] = self.ctx_readout[0, 0]
        if km.any():                                   # encode the valid points only
            b = km.nonzero(as_tuple=True)[0]
            enc = self.ctx_encoder(self._tokens(context_x[km]), rel[b],
                                   None if kpm is None else kpm[b], extra=context_y[km],
                                   layers=self.spatial_encoder.layers if self.ctx_share else None)
            c = c.to(enc.dtype)
            c[:, 1:][km] = enc
        pad = t.cat([t.zeros(B, 1, dtype=t.bool, device=dev), ~km], 1)
        if self.ctx_pool is not None:
            c = self.ctx_pool(c, src_key_padding_mask=pad)
        return self.ctx_norm(c), pad

    def forward(self, context_x, context_y, target_x, target_y=None,
                beta: float = 1.0, predict_with_prior: bool = False,
                sensor_pos=None, sensor_mask=None,
                context_mask=None, target_mask=None, env=None, env_in=None, ref_x=None):
        # beta and predict_with_prior keep the interface of the latent models
        # and have no effect. sensor_mask: optional bool (B, n_sensors), True for
        # present sensors, shared by the context and the targets. Geometry mode:
        # sensor_pos is optional and only enters the auxiliary loss; env
        # (B, 2), the deployments' true (s = 1500 / c, dz in meters), is optional
        # and only enters the environment head's auxiliary loss. env_in (B, E): the
        # true-environment bound's input (spatial.env_input), required for it, refused otherwise.
        m_out = None
        if self._attn_ref:                               # fix_uniform_pass: calibration records as reference queries
            if self.training or target_y is not None:
                raise ValueError("the fix_uniform_pass intervention is for unlabelled evaluation forwards only")
            if self._attn_ref == "rest":                 # the caller's reference records (ref_x)
                if ref_x is None or ref_x.size(1) == 0:
                    raise ValueError("fix_uniform_pass_rest needs ref_x: other records of the calibration pass")
                refs, ref_valid = ref_x, t.ones(ref_x.shape[:2], dtype=t.bool, device=ref_x.device)
            else:                                        # the calibration records themselves
                refs = context_x
                ref_valid = (t.ones(context_x.shape[:2], dtype=t.bool, device=context_x.device)
                             if context_mask is None else context_mask.to(t.bool))
            m_out, n_ref = target_x.size(1), refs.size(1)
            target_x = t.cat([target_x, refs.to(target_x.dtype)], 1)
            for blk in self.ctx_attn.values():
                blk.ref = (n_ref, ref_valid)
        B, m, _ = target_x.shape
        if bool(self.env_keys) != (env_in is not None):
            raise ValueError("env_in is the input of the true-environment bound (spatial.env_input): "
                             f"model env_input {self.env_keys or None}, env_in given: {env_in is not None}")
        extra = (None if env_in is None else
                 env_in.to(target_x.dtype)[:, None, :].expand(B, m, env_in.size(-1)).reshape(B * m, -1))
        S = self.n_sensors
        kpm = None if sensor_mask is None else ~sensor_mask.to(t.bool)    # True = absent
        bf16 = self.bf16 and self.training and target_x.is_cuda
        off = genv = None
        if self.ctx_geometry:
            with t.autocast("cuda", dtype=t.bfloat16, enabled=bf16):
                gpos, gvar, c_src, genv = self._geometry(context_x, context_y, context_mask, kpm)
            present = (t.ones(B, S, 1, device=gpos.device) if kpm is None
                       else (~kpm)[..., None].to(gpos.dtype))
            lpos, lvar = (gpos.detach(), gvar.detach()) if self.geo_detach else (gpos, gvar)
            c_hat = (lpos * present).sum(1) / present.sum(1).clamp_min(1.0)        # (B, 2)
            rel = t.cat([lpos - c_hat[:, None], 0.5 * lvar.log()], -1)             # (B, S, 4)
            off = c_src + c_hat * self.pos_scale / self.y_std[:2]                  # normalized units
            context_y = t.cat([context_y[..., :2] - off[:, None], context_y[..., 2:]], -1)
        else:
            if sensor_pos is None:
                raise ValueError("ctxreg needs sensor_pos")
            pos = sensor_pos[..., :2]
            rel = (pos - pos.mean(1, keepdim=True)) / self.pos_scale          # (B, S, 2)
        R = rel.size(-1)
        # Spectral penalties of the context-attention blocks (labelled training forwards only).
        sink = [] if (self.spectral and self.training and target_y is not None) else None
        with t.autocast("cuda", dtype=t.bfloat16, enabled=bf16):
            cond = cross = None
            if self.ctx_gate:
                c, pad = self.embed_context(context_x, context_y, rel, kpm, context_mask)
                if self.ctx_mode in ("summary", "both"):
                    cond = self.gate(c[:, 0])[:, None, :].expand(B, m, -1).reshape(B * m, -1)
                if self.ctx_mode in ("attn", "both"):
                    cross = (self.ctx_attn, c, pad) if sink is None else (self.ctx_attn, c, pad, sink)
            h = self.spatial_encoder(
                self._tokens(target_x).reshape(B * m, S, self.tau),
                rel[:, None].expand(B, m, S, R).reshape(B * m, S, R),
                None if kpm is None else kpm[:, None].expand(B, m, S).reshape(B * m, S),
                extra=extra, cond=cond, cross=cross)
        with t.autocast("cuda", enabled=False):          # float32 head, see the module docstring
            out = self.head(h.float())
        mean, raw = out.view(B, m, -1).chunk(2, dim=-1)
        var = self.var_floor + F.softplus(raw)
        if off is not None:                              # back to the caller's frame
            mean = t.cat([mean[..., :2] + off[:, None], mean[..., 2:]], -1)

        spec = None
        if target_y is not None:
            nll = reduce_nll(gaussian_nll(mean, var, None, target_y), target_mask)
            loss = nll
            if sink:
                spec = t.stack(sink).mean()             # R: mean over the blocks (each over draws and heads)
                if not bool(t.isfinite(spec)):
                    raise FloatingPointError(f"spectral penalty is not finite: per block {[float(s) for s in sink]}")
                if self.spectral_kl_weight > 0:
                    loss = loss + self.spectral_kl_weight * spec
        else:
            nll = None
            loss = None
        if self.spectral_track:
            self._track_spectral(spec)
        if self.ctx_geometry and sensor_pos is not None:
            # Auxiliary loss: Gaussian NLL of the estimated positions (present sensors).
            tgt = (sensor_pos[..., :2] - self.y_mean[:2] - c_src[:, None] * self.y_std[:2]) / self.pos_scale
            if self.geo_type == "pilot":                 # the pilot's own loss, every pass
                g_nll = self.geometry.aux_nll(tgt * self.pos_scale, present)
            else:
                g = 0.5 * (gvar.log() + (tgt - gpos) ** 2 / gvar)
                g_nll = (g * present).sum() / (2 * present.sum()).clamp_min(1.0)
            self.last_geo_err = (((tgt - gpos).norm(dim=-1, keepdim=True) * present).sum()
                                 / present.sum().clamp_min(1.0) * self.pos_scale).detach()
            if loss is not None:
                loss = loss + self.geo_weight * g_nll
        if env is not None:
            if genv is None:
                raise ValueError("env given but the model has no environment head "
                                 "(needs spatial.ctx_geometry=true and spatial.geo_env_weight > 0)")
            # Auxiliary loss: Gaussian NLL of the standardized environment estimate.
            emu, evar = genv
            tgt_e = (env.to(emu.dtype) - self.env_mean) / self.env_std
            e_nll = (0.5 * (evar.log() + (tgt_e - emu) ** 2 / evar)).mean()
            s_hat = emu[:, 0] * self.env_std[0] + self.env_mean[0]
            self.last_env_err = (1500.0 / s_hat - 1500.0 / env[:, 0]).abs().mean().detach()   # m/s
            if loss is not None:
                loss = loss + self.geo_env_weight * e_nll
        if m_out is not None:                                # drop the reference queries
            mean, var = mean[:, :m_out], var[:, :m_out]
        return mean, var, loss, None, nll                    # kl always None
