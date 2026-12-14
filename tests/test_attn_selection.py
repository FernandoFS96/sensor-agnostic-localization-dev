"""Tests of the fix-selection milestone (notes/fska_pfn/selection_b2_results.md): evaluation-only attention
interventions (spectral_attn.intervene_weights, ctxreg set_attn_intervention, eval_calibration ::mode specs),
the uniform control and the fska_scaled kernel, masking, fixed evaluation draws and loading of the earlier
checkpoints. Synthetic fixtures first; the last class needs the tone B2 data and the pilot checkpoints.

    /home/fer/miniconda3/envs/torch/bin/python -m unittest tests.test_attn_selection -v
"""
import math
import os
import sys
import tempfile
import unittest

import numpy as np
import torch as t
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
from src.models import spectral_attn as SA                                   # noqa: E402
from src.models.ctxreg import ContextAttention                                # noqa: E402
from src.models.registry import model_from_checkpoint                         # noqa: E402
from test_spectral_attention import (D, HEADS, S, TAU, Y_MEAN, Y_STD, activate, batch, close, run,  # noqa: E402
                                     small_cfg, small_model)

INTERV = ("fix_uniform", "all_uniform")
TRAINED_KERNELS = ("softmax", "stationary_rff", "fska", "paired_offset", "fska_scaled")


def rows(B=4, H=2, T=3, K=6, seed=0):
    """Random attention weights and a pad mask: 3, 1, 0 and 5 valid fixes (token 0 always valid)."""
    g = t.Generator().manual_seed(seed)
    pad = t.ones(B, K, dtype=t.bool)
    pad[:, 0] = False
    for b, n in enumerate((3, 1, 0, 5)[:B]):
        pad[b, 1:1 + n] = False
    s = t.randn(B, H, T, K, generator=g, dtype=t.float64).masked_fill(pad[:, None, None, :], float("-inf"))
    return s.softmax(-1), pad


class TestInterveneWeights(unittest.TestCase):
    def test_fix_uniform(self):
        A, pad = rows()
        W = SA.intervene_weights(A, pad, "fix_uniform")
        self.assertTrue(t.allclose(W.sum(-1), t.ones_like(W[..., 0])))
        self.assertTrue(bool((W.masked_select(pad[:, None, None, :].expand_as(W)) == 0).all()))
        self.assertTrue(t.equal(W[0, ..., 0], A[0, ..., 0]))                      # token weight kept
        self.assertTrue(t.allclose(W[0, ..., 1:4], ((1 - A[0, ..., :1]) / 3).expand(-1, -1, 3)))
        self.assertTrue(t.allclose(W[1], A[1]))                                   # one fix: unchanged
        self.assertTrue(t.equal(W[2], A[2]))                                      # no fix: all on the token
        self.assertTrue(bool((W[2, ..., 0] == 1).all()))
        self.assertTrue(t.allclose(W[3, ..., 1:6].std(-1), t.zeros_like(W[3, ..., 0]), atol=1e-12))

    def test_all_uniform(self):
        A, pad = rows()
        W = SA.intervene_weights(A, pad, "all_uniform")
        for b, n in enumerate((3, 1, 0, 5)):
            want = t.zeros(6, dtype=t.float64)
            want[:n + 1] = 1.0 / (n + 1)
            self.assertTrue(t.allclose(W[b], want.expand_as(W[b])), b)
        self.assertTrue(t.equal(W[2], A[2]))                                      # no fix: unchanged

    def test_no_pad_and_errors(self):
        A, _ = rows()
        W = SA.intervene_weights(A[3:], None, "all_uniform")
        self.assertTrue(t.allclose(W, t.full_like(W, 1 / 6)))
        with self.assertRaises(ValueError):
            SA.intervene_weights(A, None, "bogus")
        bad = t.zeros(4, 6, dtype=t.bool)
        bad[0, 0] = True
        with self.assertRaises(ValueError):
            SA.intervene_weights(A, bad, "fix_uniform")


class TestSoftmaxBlock(unittest.TestCase):
    def setUp(self):
        t.manual_seed(3)
        self.blk = ContextAttention(D, HEADS).eval()
        with t.no_grad():
            self.blk.attn.out_proj.weight.normal_(0, 0.3)
            self.blk.attn.out_proj.bias.normal_(0, 0.3)
        g = t.Generator().manual_seed(4)
        self.q, self.k = t.randn(4, 5, D, generator=g), t.randn(4, 6, D, generator=g)
        _, self.pad = rows()

    def test_recomputed_weights_match_multihead_attention(self):
        A, V = self.blk.weights(self.q, self.k, self.pad)
        ref = self.blk.attn(self.blk.norm(self.q), self.k, self.k, key_padding_mask=self.pad, need_weights=True,
                            average_attn_weights=False)
        self.assertTrue(close(A, ref[1], atol=1e-6))
        out = self.blk.attn.out_proj((A @ V).transpose(1, 2).reshape(4, 5, D))
        self.assertTrue(close(out, ref[0], atol=1e-6))

    def test_keep_weights_leaves_the_output_and_interventions_follow_the_formula(self):
        o0 = self.blk(self.q, self.k, self.pad)
        self.blk.keep_weights = True
        o1 = self.blk(self.q, self.k, self.pad)
        self.assertTrue(t.equal(o0, o1))                                          # native path kept
        A = self.blk.last["weights"]
        for mode in INTERV:
            self.blk.weight_mode = mode
            o = self.blk(self.q, self.k, self.pad)
            W = SA.intervene_weights(A, self.pad, mode)
            self.assertTrue(t.allclose(self.blk.last["weights"], W, atol=1e-7))
            V = self.blk.weights(self.q, self.k, self.pad)[1]
            self.assertTrue(close(o, self.blk.attn.out_proj((W @ V).transpose(1, 2).reshape(4, 5, D))))
            self.assertTrue(close(o[2], o0[2]))                                   # no fix
            self.assertEqual(close(o[1], o0[1]), mode == "fix_uniform")          # one fix
            self.assertFalse(close(o[0], o0[0]))                                  # three fixes


class TestModelInterventions(unittest.TestCase):
    def test_rows_without_choice_are_unchanged(self):
        b = batch(seed=21)                                                        # rows: 3, 1, 0 fixes
        for kern in TRAINED_KERNELS:
            m = activate(small_model(kern)).eval()
            r0 = run(m, b)[0]
            for mode in INTERV:
                m.set_attn_intervention(mode)
                r = run(m, b)[0]
                self.assertTrue(close(r[2], r0[2]), (kern, mode))
                self.assertEqual(close(r[1], r0[1]), mode == "fix_uniform", (kern, mode))
                self.assertFalse(close(r[0], r0[0], atol=1e-6, rtol=0), (kern, mode))
            m.set_attn_intervention(None)
            self.assertTrue(t.equal(run(m, b)[0], r0), kern)                     # switched off: exact

    def test_padded_fixes_are_ignored_under_interventions(self):
        b = batch(seed=22)
        junk = b["cx"].clone()
        junk[~b["cm"]] = 1e3 * t.randn_like(junk[~b["cm"]])
        for kern in TRAINED_KERNELS:
            m = activate(small_model(kern)).eval()
            for mode in INTERV:
                m.set_attn_intervention(mode)
                self.assertTrue(close(run(m, b)[0], run(m, b, cx=junk)[0]), (kern, mode))

    def test_block_selection(self):
        m = small_model("softmax")
        self.assertEqual(m.set_attn_intervention("all_uniform", [3]), [3])
        self.assertEqual({k: blk.weight_mode for k, blk in m.ctx_attn.items()}, {"0": None, "2": "all_uniform"})
        self.assertEqual(m.set_attn_intervention("fix_uniform"), [1, 3])
        with self.assertRaises(ValueError):
            m.set_attn_intervention("fix_uniform", [2])
        with self.assertRaises(ValueError):
            m.set_attn_intervention("bogus")
        sd = m.state_dict()
        m.set_attn_intervention(None)
        self.assertEqual(list(sd), list(m.state_dict()))                          # no new state

    def test_all_uniform_on_softmax_equals_the_uniform_arm(self):
        """Intervention c on a softmax model = the uniform arm with the same value and output maps."""
        b = batch(seed=23)
        sm = activate(small_model("softmax")).eval()
        um = small_model("uniform").eval()
        ss, su = sm.state_dict(), um.state_dict()
        new = {}
        for k in su:
            if ".v_proj." in k:
                src = k.replace("v_proj.weight", "attn.in_proj_weight").replace("v_proj.bias", "attn.in_proj_bias")
                new[k] = ss[src][2 * D:]
            elif ".out_proj." in k and ".ctx_attn." in k:
                new[k] = ss[k.replace(".out_proj.", ".attn.out_proj.")]
            else:
                new[k] = ss[k]
        um.load_state_dict(new, strict=True)
        sm.set_attn_intervention("all_uniform")
        self.assertTrue(close(run(sm, b)[0], run(um, b)[0]))
        self.assertTrue(close(run(sm, b)[1], run(um, b)[1]))

    def test_intervened_spectral_predictions_are_reproducible_after_reload(self):
        b = batch(seed=24)
        for kern in ("fska", "fska_scaled"):
            m = activate(small_model(kern)).eval()
            m.set_attn_intervention("fix_uniform", [1])
            r1, r2 = run(m, b)[0], run(m, b)[0]
            self.assertTrue(t.equal(r1, r2), kern)
            m2 = reload(m, kern)
            m2.set_attn_intervention("fix_uniform", [1])
            self.assertTrue(t.equal(run(m2, b)[0], r1), kern)


def reload(m, kern):
    cfg = {"model": "ctxreg", "num_hidden": 64, "dropout": 0.0, "spatial": small_cfg(kern), "frame": "centroid",
           "normalize_y": True}
    ck = {"model": m.state_dict(), "config": cfg, "model_name": "ctxreg", "convention": "split",
          "feat_dim": S * TAU, "out_dim": 3, "epoch": 1, "y_mean": Y_MEAN, "y_std": Y_STD}
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "best.pt")
        t.save(ck, p)
        return model_from_checkpoint(t.load(p, map_location="cpu", weights_only=False))[0]


class TestTokenWeightInterventions(unittest.TestCase):
    """fix_uniform_pass / _passdiag / _const (notes/fska_pfn/token_weight_b2_results.md)."""

    def test_intervene_token_rules(self):
        A, pad = rows(T=5)                                       # rows: 3, 1, 0, 5 valid fixes
        ref = (2, t.tensor([[True, True], [True, False], [False, False], [True, True]]))
        W = SA.intervene(A, pad, "fix_uniform_passdiag", ref)
        self.assertTrue(t.allclose(W[0, :, :, 0], A[0, :, :3, 0].mean(-1, keepdim=True).expand(-1, 5)))
        W = SA.intervene(A, pad, "fix_uniform_pass", ref)
        self.assertTrue(t.allclose(W[0, :, :, 0], A[0, :, 3:, 0].mean(-1, keepdim=True).expand(-1, 5)))
        self.assertTrue(t.allclose(W[1, :, :, 0], A[1, :, 3:4, 0].expand(-1, 5)))     # one valid reference
        self.assertTrue(bool((W[2, ..., 0] == 1).all()))                            # no fix
        c = t.tensor([0.3, 0.6], dtype=t.float64)
        W = SA.intervene(A, pad, "fix_uniform_const", const=c)
        self.assertTrue(t.allclose(W[3, :, :, 0], c[:, None].expand(-1, 5)))
        self.assertTrue(t.allclose(W[3, :, :, 1:6], ((1 - c) / 5)[:, None, None].expand(-1, 5, 5)))
        self.assertTrue(t.allclose(W.sum(-1), t.ones_like(W[..., 0])))
        for mode, kw in (("fix_uniform_pass", {}), ("fix_uniform_const", {})):
            with self.assertRaises(ValueError):
                SA.intervene(A, pad, mode, **kw)

    def test_block_1_rules_coincide(self):
        """Before layer 1 every query is the learned readout: per-target, per-pass (references or targets)
        token weights are the same."""
        b = batch(seed=31)
        m = activate(small_model("softmax")).eval()
        out = {}
        for mode in ("fix_uniform", "fix_uniform_pass", "fix_uniform_passdiag"):
            m.set_attn_intervention(mode, [1])
            out[mode] = run(m, b, ty=None)[0]
        self.assertTrue(close(out["fix_uniform_pass"], out["fix_uniform"]))
        self.assertTrue(close(out["fix_uniform_passdiag"], out["fix_uniform"]))
        m.set_attn_intervention("fix_uniform_pass", [3])
        self.assertFalse(close(run(m, b, ty=None)[0], out["fix_uniform"], atol=1e-6, rtol=0))

    def test_pass_rule_is_deployable_and_the_diagnostic_is_not(self):
        b = batch(seed=32)
        other = b["tx"].clone()
        other[:, 1:] = t.randn_like(other[:, 1:])                    # change every target but the first
        m = activate(small_model("softmax")).eval()
        m.set_attn_intervention("fix_uniform_pass")
        r = run(m, b, ty=None)[0]
        self.assertEqual(tuple(r.shape), tuple(b["ty"].shape))       # reference outputs dropped
        self.assertTrue(close(run(m, b, ty=None, tx=other)[0][:, 0], r[:, 0]))   # independent of the other targets
        m.set_attn_intervention("fix_uniform_passdiag")
        r = run(m, b, ty=None)[0]
        self.assertFalse(close(run(m, b, ty=None, tx=other)[0][:2, 0], r[:2, 0], atol=1e-6, rtol=0))
        m.set_attn_intervention("fix_uniform_pass")
        with self.assertRaises(ValueError):
            run(m, b)                                                # labelled forward
        m.set_attn_intervention(None)
        self.assertFalse(getattr(m, "inner", m)._attn_ref)
        self.assertTrue(all(blk.ref is None for blk in m.ctx_attn.values()))

    def test_rest_references(self):
        b = batch(seed=35)
        m = activate(small_model("softmax")).eval()
        g = t.Generator().manual_seed(36)
        ref_x = t.randn(3, 4, S * TAU, generator=g)
        m.set_attn_intervention("fix_uniform_pass_rest", [1])
        self.assertEqual(m.attn_ref_source, "rest")
        with self.assertRaises(ValueError):
            run(m, b, ty=None)                                       # needs ref_x
        r1 = m(b["cx"], b["cy"], b["tx"], None, sensor_pos=b["sp"], context_mask=b["cm"], ref_x=ref_x)[0]
        m.set_attn_intervention("fix_uniform", [1])
        self.assertIsNone(m.attn_ref_source)
        self.assertTrue(close(r1, run(m, b, ty=None)[0]))            # block 1: every query alike
        m.set_attn_intervention("fix_uniform_pass_rest")
        other = b["tx"].clone()
        other[:, 1:] = t.randn_like(other[:, 1:])
        r = m(b["cx"], b["cy"], b["tx"], None, sensor_pos=b["sp"], context_mask=b["cm"], ref_x=ref_x)[0]
        r2 = m(b["cx"], b["cy"], other, None, sensor_pos=b["sp"], context_mask=b["cm"], ref_x=ref_x)[0]
        self.assertEqual(tuple(r.shape), tuple(b["ty"].shape))
        self.assertTrue(close(r2[:, 0], r[:, 0]))                    # independent of the other targets
        r3 = m(b["cx"], b["cy"], b["tx"], None, sensor_pos=b["sp"], context_mask=b["cm"], ref_x=2 * ref_x)[0]
        self.assertFalse(close(r3[:2], r[:2], atol=1e-6, rtol=0))    # depends on the references

    def test_pass_weight_is_the_reference_mean(self):
        b = batch(seed=33)
        m = activate(small_model("softmax")).eval()
        m.set_attn_intervention("fix_uniform_pass")
        seen = {}

        def hook(k):
            def f(mod, inp, out):
                q, keys, pad = inp[:3]
                A0 = mod.weights(q, keys, pad)[0][..., 0]               # the trained weights in this forward
                seen[k] = (A0, mod.ref, mod.last["weights"])
            return f
        hs = [blk.register_forward_hook(hook(k)) for k, blk in m.ctx_attn.items()]
        for blk in m.ctx_attn.values():
            blk.keep_weights = True
        run(m, b, ty=None)
        for h in hs:
            h.remove()
        for k, (A0, (n_ref, rv), W) in seen.items():
            P = b["tx"].size(1)
            self.assertEqual(W.size(2), P + n_ref)
            for row in range(3):
                nf = int(b["cm"][row].sum())
                if nf == 0:
                    self.assertTrue(bool((W[row, ..., 0] == 1).all()))
                    continue
                want = A0[row, :, P:][:, rv[row]].mean(-1)              # (H,): mean over the valid references
                self.assertTrue(close(W[row, :, :, 0], want[:, None].expand(-1, P + n_ref), atol=1e-6), (k, row))
                fixw = W[row, :, :, 1:][..., b["cm"][row]]
                self.assertTrue(close(fixw, ((1 - want) / nf)[:, None, None].expand_as(fixw), atol=1e-6), (k, row))

    def test_const_rule_and_padded_fixes(self):
        b = batch(seed=34)
        m = activate(small_model("softmax")).eval()
        with self.assertRaises(ValueError):
            m.set_attn_intervention("fix_uniform_const")
        m.set_attn_intervention("fix_uniform_const", token_const={1: [0.2, 0.3, 0.4, 0.5], 3: [0.1] * 4})
        for blk in m.ctx_attn.values():
            blk.keep_weights = True
        r = run(m, b, ty=None)[0]
        W = m.ctx_attn["0"].last["weights"]
        self.assertTrue(close(W[0, :, :, 0], t.tensor([0.2, 0.3, 0.4, 0.5])[:, None].expand(-1, W.size(2))))
        self.assertTrue(bool((W[2, ..., 0] == 1).all()))
        junk = b["cx"].clone()
        junk[~b["cm"]] = 1e3 * t.randn_like(junk[~b["cm"]])
        self.assertTrue(close(run(m, b, ty=None, cx=junk)[0], r))
        m.set_attn_intervention("fix_uniform_pass")
        self.assertTrue(close(run(m, b, ty=None, cx=junk)[0], run(m, b, ty=None)[0]))


class TestUniformArm(unittest.TestCase):
    def test_matched_initialization_and_random_state(self):
        states = {}
        for kern in SA.KERNELS:
            t.manual_seed(0)
            m = small_model(kern)
            states[kern] = (t.get_rng_state(), m.state_dict())
        rng0, s0 = states["softmax"]
        for kern, (rng, sd) in states.items():
            self.assertTrue(t.equal(rng, rng0), kern)                             # same data order and dropout draws
            shared = [k for k in sd if k in s0]
            self.assertTrue(all(t.equal(sd[k], s0[k]) for k in shared), kern)
            self.assertTrue(all(".ctx_attn." in k for k in s0 if k not in sd), kern)
        su = states["uniform"][1]
        for k in ("0", "2"):
            self.assertTrue(t.equal(su[f"inner.ctx_attn.{k}.v_proj.weight"], s0[f"inner.ctx_attn.{k}.attn.in_proj_weight"][2 * D:]))
            self.assertTrue(t.equal(su[f"inner.ctx_attn.{k}.v_proj.bias"], s0[f"inner.ctx_attn.{k}.attn.in_proj_bias"][2 * D:]))
            self.assertEqual(float(su[f"inner.ctx_attn.{k}.out_proj.weight"].abs().max()), 0.0)
        b = batch(seed=25)
        self.assertTrue(t.equal(run(small_model("uniform").eval(), b)[0], run(small_model("softmax").eval(), b)[0]))

    def test_block_output_is_the_mean_value_for_every_target(self):
        t.manual_seed(5)
        blk = SA.UniformContextAttention(D, HEADS)
        with t.no_grad():
            blk.out_proj.weight.normal_(0, 0.3)
        g = t.Generator().manual_seed(6)
        q, k = t.randn(4, 5, D, generator=g), t.randn(4, 6, D, generator=g)
        _, pad = rows()
        out = blk(q, k, pad)
        for b in range(4):
            v = blk.v_proj(k[b][~pad[b]]).mean(0)
            self.assertTrue(close(out[b], blk.out_proj(v).expand(5, D)), b)
        self.assertTrue(t.equal(out, blk(t.randn(4, 5, D, generator=g), k, pad)))   # queries unused
        blk.weight_mode = "fix_uniform"                                            # already uniform: no effect
        self.assertTrue(t.equal(out, blk(q, k, pad)))


class TestScaledFeatures(unittest.TestCase):
    def test_scaled_features_and_bounds(self):
        g = t.Generator().manual_seed(7)
        x = 3.0 * t.randn(2, 3, 9, 6, generator=g, dtype=t.float64)
        a, b = t.randn(3, 32, 6, generator=g, dtype=t.float64), t.randn(3, 32, 6, generator=g, dtype=t.float64)
        f = SA.paired_fourier(x, a, b)
        self.assertTrue(t.equal(SA.spectral_features(x, a, b, "fska"), F.elu(f) + 1))     # original unchanged
        gs = SA.spectral_features(x, a, b, "fska_scaled")
        self.assertTrue(t.equal(gs, F.elu(math.sqrt(32) * f) + 1))
        self.assertTrue(bool((gs >= math.exp(-1) - 1e-12).all() and (gs <= 2 + 1e-12).all()))
        q, k = x[:, :, :1], x[:, :, 1:]
        bounds = {"fska": (1 + 32 ** -0.5) / math.exp(-32 ** -0.5), "fska_scaled": 2 * math.e}   # 1.40, 5.44
        for kern, bound in bounds.items():
            gq, gk = SA.spectral_features(q, a, b, kern), SA.spectral_features(k, a, b, kern)
            A = SA.kernel_weights(gq, gk)
            self.assertLessEqual(float((A.amax(-1) / A.amin(-1)).max()), bound + 1e-9, kern)
        # Constructed case: head width 1, unit frequencies, query at phase 0, keys at phases 0 and pi.
        # fska: (2.385 / 1.986) = 1.20; fska_scaled: 5 / (1 + 2 / e) = 2.88, beyond fska's bound
        one = t.ones(1, 32, 1, dtype=t.float64)
        q1, k1 = t.zeros(1, 1, 1, 1, dtype=t.float64), t.tensor([0.0, math.pi], dtype=t.float64).view(1, 1, 2, 1)
        ratio = {}
        for kern in bounds:
            A = SA.kernel_weights(SA.spectral_features(q1, one, one, kern), SA.spectral_features(k1, one, one, kern))
            ratio[kern] = float(A[..., 0] / A[..., 1])
        self.assertAlmostEqual(ratio["fska_scaled"], 5 / (1 + 2 / math.e), places=9)
        self.assertLess(ratio["fska"], bounds["fska"])
        self.assertGreater(ratio["fska_scaled"], bounds["fska"])


PILOT = os.path.join(ROOT, "output/fska_pfn/b2_v1/pilot")
B2 = os.path.join(ROOT, "data/pathD/hermite_distinct/processed/geometry_split")
HAVE_PILOT = os.path.exists(os.path.join(PILOT, "val/nominal/per_transit.npz")) and os.path.exists(os.path.join(B2, "val_data.pkl"))


@unittest.skipUnless(HAVE_PILOT, "pilot checkpoints or tone B2 data missing")
class TestPilotCheckpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import eval_calibration as EC
        import eval_suite as E
        cls.EC, cls.E = EC, E
        cls.dev = "cuda" if t.cuda.is_available() else "cpu"
        cls.pr = EC.pairs(EC.load_pool(B2, 18, "val"), 6, 0)[:64]                # the pilot's first batch, draw 0
        cls.Z = np.load(os.path.join(PILOT, "val/nominal/per_transit.npz"))

    def inputs(self):
        T = lambda key, j: t.tensor(np.stack([c[j][key] for c in self.pr]), device=self.dev)
        return T("X", 1), T("y", 1), T("X", 2), T("y", 2), T("sp", 1)

    def mae_h(self, b):
        Xt, yt, Xd, yd, sp = self.inputs()
        mean, _ = self.EC.predict(b, Xt, Xd, yd, sp, 10)
        return (mean[..., :2] - yt[..., :2]).double().norm(dim=-1).mean(-1).cpu().numpy()

    def test_old_checkpoints_load_strictly_and_reproduce_the_pilot(self):
        Z = self.Z
        for arm in ("softmax", "stationary_rff", "fska"):
            path = os.path.join(PILOT, f"train/{arm}/seed_0/best.pt")
            ck = t.load(path, map_location="cpu", weights_only=False)
            b = self.E.load_model(path, self.dev)
            res = b["model"].load_state_dict(ck["model"], strict=True)
            self.assertEqual((res.missing_keys, res.unexpected_keys), ([], []))
            self.assertEqual(b["model"].ctx_kernel, arm)
            got = self.mae_h(b)
            sel = (Z["model"] == arm) & (Z["eval_seed"] == 0)
            ref = {(int(g), int(tr)): v for g, tr, v in zip(Z["gid"][sel], Z["traj"][sel], Z["mae_h"][sel])}
            want = np.array([ref[(c[0], int(c[1]["traj"]))] for c in self.pr])
            self.assertLess(float(np.abs(got - want).max()), 1e-4, arm)

    def test_interventions_on_the_pilot_softmax(self):
        path = os.path.join(PILOT, "train/softmax/seed_0/best.pt")
        b = self.E.load_model(path, self.dev)
        m = b["model"]
        base = self.mae_h(b)
        for blk in m.ctx_attn.values():
            blk.keep_weights = True
        self.assertTrue(np.array_equal(self.mae_h(b), base))                     # diagnostics only
        A1 = m.ctx_attn["0"].last["weights"]                                     # block 1: (B, H, 50, 11)
        # The query of block 1 is the learned readout, before any target record: the same for every target
        self.assertLess(float((A1 - A1[:, :, :1]).abs().max()), 1e-5)
        A2 = m.ctx_attn["1"].last["weights"]
        self.assertGreater(float((A2 - A2[:, :, :1]).abs().max()), 1e-3)          # later blocks see the target
        for blk in m.ctx_attn.values():
            blk.keep_weights = False
        for mode in INTERV:
            m.set_attn_intervention(mode)
            self.assertGreater(float(np.abs(self.mae_h(b) - base).max()), 1e-3, mode)
        m.set_attn_intervention(None)
        self.assertTrue(np.array_equal(self.mae_h(b), base))


if __name__ == "__main__":
    unittest.main()
