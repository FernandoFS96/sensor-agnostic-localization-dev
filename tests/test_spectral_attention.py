"""Correctness tests of the spectral context attention (src/models/spectral_attn.py) and of its
integration in ctxreg.ContextRegressor (model.spatial.ctx_kernel). Synthetic fixtures; CPU, plus a
CUDA bfloat16 smoke when a GPU is present. From the repository root:

    /home/fer/miniconda3/envs/torch/bin/python -m unittest tests.test_spectral_attention -v
"""
import copy
import math
import os
import sys
import tempfile
import unittest

import torch as t

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models import spectral_attn as SA                                   # noqa: E402
from src.models.anp import physical_var_floor, set_var_floor                  # noqa: E402
from src.models.ctxreg import ContextAttention                                # noqa: E402
from src.models.registry import build_model, model_from_checkpoint            # noqa: E402

SPECTRAL = SA.SPECTRAL_KERNELS
ALL = SA.KERNELS
S, TAU, D, HEADS = 5, 4, 32, 4                  # small model: 5 receivers, 4 samples per record
Y_MEAN, Y_STD = t.tensor([100.0, 200.0, -30.0]), t.tensor([50.0, 60.0, 1.0])


def small_cfg(kernel="softmax", **kw):
    cfg = dict(enabled=True, encoder="set", n_sensors=S, set_d_model=D, set_layers=3, set_heads=HEADS,
               set_ffn_mult=2, set_bf16=False, ctx_gate=True, ctx_mode="attn", ctx_share=True, ctx_pool_layers=0,
               ctx_attn_layers=[1, 3], ctx_drop=0.0, ctx_kernel=kernel, spectral_pairs=8, spectral_flow_hidden=8)
    cfg.update(kw)
    return cfg


def small_model(kernel="softmax", seed=0, **kw):
    t.manual_seed(seed)
    m, _ = build_model("ctxreg", 64, S * TAU, 3, spatial_cfg=small_cfg(kernel, **kw), dropout=0.0, frame="centroid")
    m.set_y_stats(Y_MEAN, Y_STD)
    return m


def activate(model, seed=1, scale=0.3):
    """Nonzero output maps (and, for spectral blocks, a non-identity flow), so every block matters."""
    g = t.Generator().manual_seed(seed)
    with t.no_grad():
        for blk in model.ctx_attn.values():
            if isinstance(blk, ContextAttention):
                ps = [blk.attn.out_proj.weight, blk.attn.out_proj.bias]
            elif isinstance(blk, SA.UniformContextAttention):
                ps = [blk.out_proj.weight, blk.out_proj.bias]
            else:
                ps = [blk.out_proj.weight, blk.out_proj.bias, blk.flow.s_w2, blk.flow.s_b2, blk.flow.t_w2, blk.flow.t_b2]
            for p in ps:
                p.copy_(t.randn(p.shape, generator=g) * scale)
    return model


def batch(B=3, n=6, P=7, seed=0):
    g = t.Generator().manual_seed(seed)
    r = lambda *s: t.randn(*s, generator=g)
    cm = t.zeros(B, n, dtype=t.bool)
    for b in range(B):                            # 3 fixes, 1 fix, 0 fixes, then cycling
        cm[b, :[3, 1, 0][b % 3]] = True
    return {"cx": r(B, n, S * TAU), "cy": r(B, n, 3), "tx": r(B, P, S * TAU), "ty": r(B, P, 3),
            "sp": r(B, S, 3) * 50 + t.tensor([100.0, 200.0, -30.0]), "cm": cm}


def run(model, b, **over):
    a = dict(b, **over)
    return model(a["cx"], a["cy"], a["tx"], a.get("ty"), sensor_pos=a["sp"], context_mask=a.get("cm"),
                 sensor_mask=a.get("smask"))


def close(x, y, atol=1e-5, rtol=1e-4):
    return t.allclose(x, y, atol=atol, rtol=rtol)


# --------------------------------------------------------------------------------------------- #
class TestFeatures(unittest.TestCase):
    def setUp(self):
        g = t.Generator().manual_seed(0)
        self.dh, self.m = 6, 16
        self.x = t.randn(2, 3, 5, self.dh, generator=g, dtype=t.float64)
        self.y = t.randn(2, 3, 4, self.dh, generator=g, dtype=t.float64)
        self.a = t.randn(3, self.m, self.dh, generator=g, dtype=t.float64)
        self.b = t.randn(3, self.m, self.dh, generator=g, dtype=t.float64)
        self.c = 2.0 * t.randn(2, 3, 1, self.dh, generator=g, dtype=t.float64)     # common shift

    def mean_cos(self, w):
        diff = self.x[:, :, :, None, :] - self.y[:, :, None, :, :]                 # (B, H, T, K, dh)
        u = t.einsum("bhtkd,hmd->bhtkm", diff, w) / math.sqrt(self.dh)
        return u.cos().mean(-1)

    def test_tied_paired_inner_product_is_mean_cosine(self):
        f = lambda z: SA.paired_fourier(z, self.a, self.a)
        self.assertTrue(t.allclose(f(self.x) @ f(self.y).transpose(-1, -2), self.mean_cos(self.a), atol=1e-12))

    def test_stationary_inner_product_and_shift_invariance(self):
        h = lambda z: SA.stationary_fourier(z, self.a, self.b)
        w = t.where(SA.stationary_pick(self.m)[:, None], self.a, self.b)
        K0 = h(self.x) @ h(self.y).transpose(-1, -2)
        self.assertTrue(t.allclose(K0, self.mean_cos(w), atol=1e-12))
        K1 = h(self.x + self.c) @ h(self.y + self.c).transpose(-1, -2)
        self.assertTrue(t.allclose(K0, K1, atol=1e-12))
        # The model's positive stationary kernel: 1 + rho h . h, also invariant
        g = lambda z: SA.spectral_features(z, self.a, self.b, "stationary_rff", 0.9)
        G0, G1 = g(self.x) @ g(self.y).transpose(-1, -2), g(self.x + self.c) @ g(self.y + self.c).transpose(-1, -2)
        self.assertTrue(t.allclose(G0, 1 + 0.9 * K0, atol=1e-12) and t.allclose(G0, G1, atol=1e-12))

    def test_unequal_pair_is_not_shift_invariant(self):
        f = lambda z: SA.paired_fourier(z, self.a, self.b)
        # q = k: the paired affinity |f(x)|^2 = 1/2 + mean_j cos((a_j - b_j) . x / sqrt(dh)) / 2 depends on x
        n0, n1 = (f(self.x) ** 2).sum(-1), (f(self.x + self.c) ** 2).sum(-1)
        self.assertGreater(float((n0 - n1).abs().max()), 1e-2)
        K0 = f(self.x) @ f(self.y).transpose(-1, -2)
        K1 = f(self.x + self.c) @ f(self.y + self.c).transpose(-1, -2)
        self.assertGreater(float((K0 - K1).abs().max()), 1e-2)

    def test_tied_elu_features_are_not_stationary(self):
        # The trap the stationary control avoids: a = b with ELU + 1 changes under a common shift
        g = lambda z: SA.spectral_features(z, self.a, self.a, "fska")
        K0 = g(self.x) @ g(self.y).transpose(-1, -2)
        K1 = g(self.x + self.c) @ g(self.y + self.c).transpose(-1, -2)
        self.assertGreater(float((K0 - K1).abs().max()), 1e-3)

    def test_bounds_and_positivity(self):
        big = 30.0 * self.x
        self.assertLessEqual(float(SA.paired_fourier(big, self.a, self.b).norm(dim=-1).max()), 1.0 + 1e-12)
        self.assertTrue(t.allclose(SA.stationary_fourier(big, self.a, self.b).norm(dim=-1),
                                   t.ones(2, 3, 5, dtype=t.float64), atol=1e-12))
        for k in SPECTRAL:
            A = SA.spectral_features(big, self.a, self.b, k) @ SA.spectral_features(self.y, self.a, self.b, k).transpose(-1, -2)
            self.assertGreater(float(A.min()), 0.0, k)
            if k != "fska":
                self.assertGreaterEqual(float(A.min()), 1 - 0.9 - 1e-12, k)
        self.assertGreater(float(SA.spectral_features(big, self.a, self.b, "fska").min()), 0.0)


# --------------------------------------------------------------------------------------------- #
def random_flow(heads=2, dim=6, depth=3, hidden=5, seed=0, dtype=t.float64):
    g = t.Generator().manual_seed(seed)
    fl = SA.HeadFlow(heads, dim, depth, hidden, generator=g).to(dtype)
    with t.no_grad():
        for p in (fl.s_w2, fl.s_b2, fl.t_w2, fl.t_b2):
            p.copy_(0.5 * t.randn(p.shape, generator=g, dtype=dtype))
    return fl


class TestFlowAndPrior(unittest.TestCase):
    def test_round_trip(self):
        fl = random_flow()
        z = t.randn(2, 7, 6, dtype=t.float64)
        w, ld = fl(z)
        z2, ld2 = fl.inverse(w)
        self.assertGreater(float((w - z).abs().max()), 1e-2)       # not the identity
        self.assertTrue(t.allclose(z2, z, atol=1e-10) and t.allclose(ld2, -ld, atol=1e-10))

    def test_logdet_matches_autograd_jacobian(self):
        fl = random_flow(heads=1, dim=4, depth=3, hidden=5, seed=3)
        for z0 in t.randn(5, 4, dtype=t.float64):
            J = t.autograd.functional.jacobian(lambda v: fl(v.view(1, 1, 4))[0].view(4), z0)
            ld = fl(z0.view(1, 1, 4))[1].view(())
            self.assertAlmostEqual(float(t.linalg.slogdet(J)[1]), float(ld), places=10)

    def test_identity_flow_and_unit_reference_give_zero(self):
        fl = SA.HeadFlow(3, 8, 3, 4)                                 # zero last layers: identity
        pr = SA.HeadMixture(3, 8, components=10)
        with t.no_grad():
            pr.loc.zero_()                                          # every component N(0, I)
        z = t.randn(3, 11, 8)
        w, ld = fl(z)
        self.assertTrue(t.equal(w, z) and t.equal(ld, t.zeros(3, 11)))
        diff = SA.std_normal_logprob(z) - ld - pr.log_prob(w)
        self.assertLess(float(diff.abs().max()), 1e-5)

    def test_gradients_reach_flow_and_reference(self):
        fl = random_flow(dtype=t.float32)
        pr = SA.HeadMixture(2, 6, components=4)
        z = t.randn(2, 9, 6)
        w, ld = fl(z)
        R = (SA.std_normal_logprob(z) - ld - pr.log_prob(w)).mean()
        R.backward()
        for name, p in list(fl.named_parameters()) + list(pr.named_parameters()):
            self.assertGreater(float(p.grad.abs().sum()), 0.0, name)

    def test_fixed_reference_and_scale_floor(self):
        pr = SA.HeadMixture(2, 6, components=3, trainable=False, floor=0.05)
        self.assertEqual(list(pr.parameters()), [])
        self.assertEqual(sorted(n for n, _ in pr.named_buffers()), sorted(["logits", "loc", "log_scale"]))
        with t.no_grad():
            pr.log_scale.fill_(-50.0)
        self.assertGreaterEqual(float(pr.scale().min()), 0.05)

    def test_block_leaves_global_rng_unchanged(self):
        before = t.random.get_rng_state()
        SA.SpectralContextAttention(D, HEADS, "fska", pairs=8, flow_hidden=8, index=1, init_seed=5)
        self.assertTrue(t.equal(before, t.random.get_rng_state()))


# --------------------------------------------------------------------------------------------- #
class TestAggregation(unittest.TestCase):
    B, H, T, K, dh, m = 2, 2, 5, 3, 4, 6

    def tensors(self, seed=0):
        g = t.Generator().manual_seed(seed)
        r = lambda *s: t.randn(*s, generator=g)
        Q, Kt, V = (r(self.B, self.H, n, self.dh).requires_grad_() for n in (self.T, self.K, self.K))
        a, b = r(self.H, self.m, self.dh), r(self.H, self.m, self.dh)
        pad = t.tensor([[False, True, False], [False, True, True]])      # mixed; row 1: one valid key
        return Q, Kt, V, a, b, pad

    def test_dense_and_factorized_agree_with_gradients(self):
        for kern in SPECTRAL:
            Q, Kt, V, a, b, pad = self.tensors()
            proj = t.randn(self.B, self.H, self.T, self.dh)
            outs, grads = [], []
            for fn in (lambda gq, gk, v: SA.kernel_attention(gq, gk, v, pad)[0], lambda gq, gk, v: SA.kernel_attention_dense(gq, gk, v, pad)):
                out = fn(SA.spectral_features(Q, a, b, kern), SA.spectral_features(Kt, a, b, kern), V)
                gr = t.autograd.grad((out * proj).sum(), (Q, Kt, V))
                outs.append(out); grads.append(gr)
            self.assertTrue(close(outs[0], outs[1]), kern)
            for g0, g1 in zip(*grads):
                self.assertTrue(close(g0, g1), kern)

    def test_one_valid_key_returns_its_value(self):
        for kern in SPECTRAL:
            Q, Kt, V, a, b, _ = self.tensors(1)
            pad = t.tensor([[True, False, True], [True, True, False]])
            out, den = SA.kernel_attention(SA.spectral_features(Q, a, b, kern), SA.spectral_features(Kt, a, b, kern), V, pad)
            want = t.stack([V[0, :, 1], V[1, :, 2]])[:, :, None, :].expand_as(out)
            self.assertTrue(close(out, want), kern)
            self.assertGreater(float(den.min()), SA.DEN_CLAMP)

    def test_padded_keys_do_not_matter(self):
        for kern in SPECTRAL:
            Q, Kt, V, a, b, pad = self.tensors(2)
            o1 = SA.kernel_attention(SA.spectral_features(Q, a, b, kern), SA.spectral_features(Kt, a, b, kern), V, pad)[0]
            K2, V2 = Kt.detach().clone(), V.detach().clone()
            K2[:, :, pad[0]] = 1e3; V2[pad[:, None, :, None].expand_as(V2)] = 1e6
            o2 = SA.kernel_attention(SA.spectral_features(Q, a, b, kern), SA.spectral_features(K2, a, b, kern), V2, pad)[0]
            self.assertTrue(t.equal(o1, o2) or close(o1, o2, atol=1e-6), kern)

    def test_block_forward_matches_dense_reference(self):
        for kern in SPECTRAL:
            blk = SA.SpectralContextAttention(D, HEADS, kern, pairs=8, flow_hidden=8, index=0).eval()
            with t.no_grad():
                blk.out_proj.weight.normal_(); blk.out_proj.bias.normal_()
            q, keys = t.randn(2, 5, D), t.randn(2, 4, D)
            pad = t.tensor([[False, False, True, True], [False, True, True, True]])
            got = blk(q, keys, pad)
            Q, Kp, V = blk.project(q, keys)
            _, w, _ = blk.frequencies()
            ref = SA.kernel_attention_dense(blk.features(Q, w), blk.features(Kp, w), V, pad)
            ref = blk.out_proj(ref.transpose(1, 2).reshape(2, 5, D))
            self.assertTrue(close(got, ref), kern)


# --------------------------------------------------------------------------------------------- #
class TestModel(unittest.TestCase):
    def test_default_is_softmax_with_unchanged_names(self):
        t.manual_seed(0)
        cfg = small_cfg(); del cfg["ctx_kernel"]
        m0, _ = build_model("ctxreg", 64, S * TAU, 3, spatial_cfg=cfg, dropout=0.0, frame="centroid")
        m0.set_y_stats(Y_MEAN, Y_STD)
        m1 = small_model("softmax")
        s0, s1 = m0.state_dict(), m1.state_dict()
        self.assertEqual(list(s0), list(s1))
        self.assertTrue(all(t.equal(s0[k], s1[k]) for k in s0))
        self.assertTrue(all(isinstance(b, ContextAttention) for b in m0.ctx_attn.values()))
        self.assertIn("inner.ctx_attn.0.attn.in_proj_weight", s0)
        self.assertFalse(m0.spectral)

    def test_spectral_needs_attention(self):
        with self.assertRaises(ValueError):
            small_model("fska", ctx_mode="summary", ctx_pool_layers=1)
        with self.assertRaises(ValueError):
            small_model("bogus")

    def test_zero_residual_at_initialization(self):
        b = batch()
        ref = small_model("softmax").eval()
        r0 = run(ref, b)
        for kern in SPECTRAL:
            m = small_model(kern).eval()
            outs = []
            hooks = [blk.register_forward_hook(lambda mod, i, o: outs.append(o)) for blk in m.ctx_attn.values()]
            r = run(m, b)
            for h in hooks:
                h.remove()
            self.assertEqual(len(outs), 2)
            self.assertTrue(all(float(o.abs().max()) == 0.0 for o in outs), kern)
            # Same seed: every shared tensor starts as the softmax run's, so the predictions are equal
            self.assertTrue(t.equal(r[0], r0[0]) and t.equal(r[1], r0[1]), kern)

    def test_localization_gradient_reaches_flow_after_first_update(self):
        b = batch(seed=4)
        for kern in SPECTRAL:
            m = small_model(kern, spectral_kl_weight=0.0).train()
            blk = m.ctx_attn["0"]
            for blk_ in m.ctx_attn.values():
                blk_.fixed_noise = True
            opt = t.optim.SGD(m.parameters(), lr=1e-2)
            loss = run(m, b)[2]
            opt.zero_grad(); loss.backward()
            g = lambda p: float(p.grad.abs().sum()) if p.grad is not None else 0.0
            self.assertGreater(g(blk.out_proj.weight), 0.0, kern)
            self.assertEqual(g(blk.in_proj.weight), 0.0, kern)
            self.assertEqual(sum(g(p) for p in blk.flow.parameters()), 0.0, kern)
            self.assertEqual(sum(g(p) for p in blk.prior.parameters()), 0.0, kern)    # KL disabled
            opt.step()
            loss = run(m, b)[2]
            opt.zero_grad(); loss.backward()
            self.assertGreater(g(blk.in_proj.weight), 0.0, kern)
            self.assertGreater(g(blk.flow.s_w2) + g(blk.flow.t_w2), 0.0, kern)
            self.assertEqual(sum(g(p) for p in blk.prior.parameters()), 0.0, kern)

    def test_penalty_enters_the_loss_only(self):
        b = batch(seed=5)
        for kern in SPECTRAL:
            m = activate(small_model(kern, spectral_kl_weight=0.5)).train()
            for blk in m.ctx_attn.values():
                blk.fixed_noise = True
            mean, var, loss, kl, nll = run(m, b)
            self.assertIsNone(kl)
            want = t.stack([blk.penalty(*blk.frequencies()) for blk in m.ctx_attn.values()]).mean()
            self.assertTrue(t.allclose(loss - nll, 0.5 * want, atol=1e-5), kern)
            m0 = activate(small_model(kern, spectral_kl_weight=0.0)).train()
            for blk in m0.ctx_attn.values():
                blk.fixed_noise = True
            out0 = run(m0, b)
            self.assertTrue(t.equal(out0[2], out0[4]) and t.equal(out0[0], mean), kern)
            pm, pv, pl, pk, pn = run(m.eval(), dict(b, ty=None))
            self.assertTrue(pl is None and pn is None and pk is None)

    def test_padded_fixes_are_ignored(self):
        b = batch(seed=6)
        for kern in ALL:
            m = activate(small_model(kern)).eval()
            r0 = run(m, b)
            cx, cy = b["cx"].clone(), b["cy"].clone()
            cx[~b["cm"]] = 1e3 * t.randn(int((~b["cm"]).sum()), S * TAU)
            cy[~b["cm"]] = -7e2
            r1 = run(m, b, cx=cx, cy=cy)
            self.assertTrue(t.equal(r0[0], r1[0]) and t.equal(r0[1], r1[1]), kern)

    def test_zero_one_and_mixed_fix_counts(self):
        b = batch(B=3, seed=7)
        for kern in ALL:
            m = activate(small_model(kern)).eval()
            mean, var = run(m, b)[:2]
            for i in range(3):
                k = int(b["cm"][i].sum())
                one = {key: v[i:i + 1] for key, v in b.items() if key != "cm"}
                one["cx"], one["cy"] = one["cx"][:, :k], one["cy"][:, :k]
                mi, vi = run(m, one)[:2]
                self.assertTrue(close(mi, mean[i:i + 1]) and close(vi, var[i:i + 1]), (kern, i))
            # zero fixes as an empty tensor and as an all-false mask agree
            e1 = run(m, {k_: v[2:3] for k_, v in b.items()})
            e2 = run(m, dict({k_: v[2:3] for k_, v in b.items()}, cx=b["cx"][2:3, :0], cy=b["cy"][2:3, :0], cm=None))
            self.assertTrue(close(e1[0], e2[0]) and close(e1[1], e2[1]), kern)

    def test_three_receivers(self):
        b = batch(seed=8)
        smask = t.zeros(3, S, dtype=t.bool); smask[:, [0, 2, 4]] = True
        for kern in ALL:
            m = activate(small_model(kern)).eval()
            r0 = run(m, b, smask=smask)
            self.assertTrue(bool(t.isfinite(r0[0]).all() and t.isfinite(r0[1]).all()), kern)
            tx, cx = b["tx"].clone().view(3, 7, TAU, S), b["cx"].clone().view(3, 6, TAU, S)
            tx[..., [1, 3]] = 99.0; cx[..., [1, 3]] = -99.0          # records of absent receivers
            r1 = run(m, b, smask=smask, tx=tx.view(3, 7, -1), cx=cx.view(3, 6, -1))
            self.assertTrue(t.equal(r0[0], r1[0]) and t.equal(r0[1], r1[1]), kern)

    def test_receiver_permutation(self):
        b = batch(seed=9)
        perm = t.tensor([3, 0, 4, 1, 2])
        smask = t.ones(3, S, dtype=t.bool); smask[0, 1] = False; smask[2, 4] = False
        sens = lambda x: x.view(*x.shape[:-1], TAU, S)[..., perm].reshape(x.shape)
        for kern in ALL:
            m = activate(small_model(kern)).eval()
            r0 = run(m, b, smask=smask)
            r1 = run(m, b, smask=smask[:, perm], tx=sens(b["tx"]), cx=sens(b["cx"]), sp=b["sp"][:, perm])
            self.assertTrue(close(r0[0], r1[0]) and close(r0[1], r1[1]), kern)

    def test_fix_permutation(self):
        b = batch(seed=10)
        g = t.Generator().manual_seed(0)
        P = t.stack([t.randperm(6, generator=g) for _ in range(3)])
        r = t.arange(3)[:, None]
        for kern in ALL:
            m = activate(small_model(kern)).eval()
            r0 = run(m, b)
            r1 = run(m, b, cx=b["cx"][r, P], cy=b["cy"][r, P], cm=b["cm"][r, P])
            self.assertTrue(close(r0[0], r1[0]) and close(r0[1], r1[1]), kern)

    def test_targets_are_independent(self):
        b = batch(seed=11)
        perm = t.randperm(7, generator=t.Generator().manual_seed(1))
        for kern in ALL:
            m = activate(small_model(kern)).eval()
            mean, var, loss = run(m, b)[:3]
            mp, vp = run(m, b, tx=b["tx"][:, perm], ty=b["ty"][:, perm])[:2]
            inv = t.argsort(perm)
            self.assertTrue(close(mp[:, inv], mean) and close(vp[:, inv], var), kern)
            j = 4
            m1, v1 = run(m, b, tx=b["tx"][:, j:j + 1], ty=None)[:2]
            self.assertTrue(close(m1[:, 0], mean[:, j]) and close(v1[:, 0], var[:, j]), kern)
            tx2 = b["tx"].clone(); tx2[:, [i for i in range(7) if i != j]] = 5 * t.randn(3, 6, S * TAU)
            m2, v2 = run(m, b, tx=tx2)[:2]
            self.assertTrue(close(m2[:, j], mean[:, j]) and close(v2[:, j], var[:, j]), kern)
            m3, v3, l3 = run(m, b, ty=b["ty"] + 3.0)[:3]
            self.assertTrue(t.equal(m3, mean) and t.equal(v3, var) and not t.equal(l3, loss), kern)

    def test_draws_fixed_in_eval_fresh_in_training(self):
        b = batch(seed=12)
        for kern in SPECTRAL:
            m = activate(small_model(kern))
            m.eval()
            e1, e2 = run(m, b)[0], run(m, b)[0]
            self.assertTrue(t.equal(e1, e2), kern)
            parts = t.cat([run(m, {k: v[i:i + 1] for k, v in b.items()})[0] for i in range(3)])
            self.assertTrue(close(parts, e1), kern)                 # chunking the batch: same frequencies
            m.train()
            t1, t2 = run(m, b)[0], run(m, b)[0]
            self.assertFalse(close(t1, t2, atol=1e-7, rtol=0), kern)   # fresh draws
            for blk in m.ctx_attn.values():
                blk.fixed_noise = True
            self.assertTrue(close(run(m, b)[0], e1), kern)           # ctx_drop 0: train = eval with the fixed draw

    def test_checkpoint_round_trip_via_registry(self):
        b = batch(seed=13)
        for kern in SPECTRAL:
            m = activate(small_model(kern))
            floor = physical_var_floor(0.01, Y_STD)
            set_var_floor(m, floor)
            cfg = {"model": "ctxreg", "num_hidden": 64, "dropout": 0.0, "spatial": small_cfg(kern),
                   "frame": "centroid", "var_floor_phys": 0.01, "normalize_y": True}
            ck = {"model": m.state_dict(), "config": cfg, "model_name": "ctxreg", "convention": "split",
                  "feat_dim": S * TAU, "out_dim": 3, "epoch": 1, "y_mean": Y_MEAN, "y_std": Y_STD}
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "best.pt")
                t.save(ck, p)
                m2, conv = model_from_checkpoint(t.load(p, map_location="cpu", weights_only=False))
            self.assertEqual(conv, "split")
            self.assertFalse(m2.training)
            self.assertEqual(m2.ctx_kernel, kern)
            m.eval()
            r1, r2 = run(m, b), run(m2, b)
            self.assertTrue(t.equal(r1[0], r2[0]) and t.equal(r1[1], r2[1]), kern)
            self.assertTrue(t.equal(m2.inner.var_floor, floor.to(m2.inner.var_floor)))
            for k_ in m.ctx_attn:
                self.assertTrue(t.equal(m.ctx_attn[k_].eval_noise, m2.ctx_attn[k_].eval_noise))
            m2.train()
            self.assertFalse(close(run(m2, b)[0], run(m2, b)[0], atol=1e-7, rtol=0), kern)

    def test_tracking_statistics(self):
        b = batch(seed=14)
        for kern in SPECTRAL:
            m = activate(small_model(kern))
            m.set_spectral_tracking(True)
            m.train(); run(m, b); m.eval(); run(m, b)
            st = m.pop_spectral_stats()
            self.assertEqual(st["n"], 2)
            self.assertTrue(math.isfinite(st["kl"]) and st["den_min"] > SA.DEN_CLAMP and st["clamp_frac"] == 0.0)
            self.assertTrue(0.0 < st["entropy"] <= 1.0 + 1e-6 and st["peak"] >= 1.0 - 1e-6, (kern, st))
            self.assertEqual(m.pop_spectral_stats(), {})
            ref = small_model("softmax")
            ref.set_spectral_tracking(True)
            run(ref.train(), b)
            self.assertEqual(ref.pop_spectral_stats(), {})

    @unittest.skipUnless(t.cuda.is_available(), "no CUDA device")
    def test_cuda_bf16_training_smoke(self):
        b = {k: (v.cuda() if v is not None else None) for k, v in batch(seed=15).items()}
        for kern in SPECTRAL:
            m = activate(small_model(kern, set_bf16=True)).cuda().train()
            m.set_spectral_tracking(True)
            mean, var, loss, _, nll = run(m, b)
            loss.backward()
            self.assertTrue(bool(t.isfinite(mean).all() and t.isfinite(var).all() and t.isfinite(loss)), kern)
            for name, p in m.named_parameters():
                if p.grad is not None:
                    self.assertTrue(bool(t.isfinite(p.grad).all()), (kern, name))
            st = m.pop_spectral_stats()
            self.assertTrue(math.isfinite(st["kl"]) and st["den_min"] > SA.DEN_CLAMP, (kern, st))
            for blk in m.ctx_attn.values():                      # spectral part in float32 under autocast
                self.assertEqual(blk.last["den_min"].dtype, t.float32)
            m.eval()                                             # evaluation: no autocast (float32)
            with t.no_grad():
                me, ve = run(m, b)[:2]
            self.assertEqual(me.dtype, t.float32)
            self.assertTrue(bool(t.isfinite(me).all() and t.isfinite(ve).all()), kern)


if __name__ == "__main__":
    unittest.main()
