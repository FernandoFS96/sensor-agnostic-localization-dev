"""Tests for the B1 80k receiver follow-up (notes/fska_pfn/receiver_b1_80k.md): the inner feed-forward width option
of the sensor-set regressor (scripts/eval/acoustic_regressor.py --ffn-width), the compact flow count of the parameter
audit (src/models/receiver_attn.py flow_dead_entries), and the matched data stream across arms.

    /home/fer/miniconda3/envs/torch/bin/python -m unittest tests.test_receiver_ffn_width -v
"""
import argparse
import os
import sys
import tempfile
import unittest

import torch as t

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import acoustic_regressor as AR                                              # noqa: E402
from src.models.receiver_attn import ReceiverAttention, flow_dead_entries, parameter_audit  # noqa: E402

FIN, S = 201, 10


def full_args(attn="softmax", proj="learned", ffn_width=None, seed=0, **kw):
    """The pilot's full-size B1 configuration (width 256, 6 layers, 8 heads, FSKA defaults)."""
    a = dict(encoder="set", pos_code="raw", d=256, layers=6, loss="euclid", tokenizer="mlp", no_ffn=False,
             summary="readout", attn=attn, proj=proj, spectral_pairs=32, spectral_flow_depth=3,
             spectral_flow_hidden=32, spectral_eval_seed=173, value_seed=0, seed=seed, ffn_width=ffn_width)
    a.update(kw)
    return argparse.Namespace(**a)


def small_args(attn="softmax", proj="learned", ffn_width=None, seed=0):
    return full_args(attn, proj, ffn_width, seed, d=32, layers=2, spectral_pairs=4, spectral_flow_depth=2,
                     spectral_flow_hidden=8)


def build(A):
    t.manual_seed(A.seed)
    return AR.Net(A, FIN, S)


def inputs(B=6, seed=0):
    g = t.Generator().manual_seed(seed)
    pos = t.randn(B, S, 2, generator=g) * 80
    feat = t.randn(B, S, FIN, generator=g)
    mask = t.ones(B, S, dtype=t.bool)
    mask[1, 4:] = False
    return pos, feat, mask


ARM_A = ("fska", "fixed", None)          # simplified FSKA (pilot architecture)
ARM_B = ("softmax", "fixed", None)       # simplified softmax
ARM_C = ("softmax", "learned", 857)      # standard softmax, inner feed-forward width 857


class TestWidthOption(unittest.TestCase):
    def test_default_model_is_unchanged(self):
        for attn, proj in (("softmax", "learned"), ("fska", "fixed")):
            ref = build(full_args(attn, proj))
            for w in (1024, "absent"):
                A = full_args(attn, proj, 1024)
                if w == "absent":                       # scripts that build their own Namespace without the field
                    del A.ffn_width
                m = build(A)
                sr, sm = ref.state_dict(), m.state_dict()
                self.assertEqual(list(sr), list(sm), (attn, proj, w))
                for k in sr:
                    self.assertTrue(t.equal(sr[k], sm[k]), (attn, proj, w, k))
        self.assertIsInstance(build(full_args()).body.enc, t.nn.TransformerEncoder)

    def test_width_in_every_layer_only(self):
        for attn, proj in (("softmax", "learned"), ("softmax", "fixed"), ("fska", "fixed")):
            ref = build(full_args(attn, proj)).state_dict()
            sm = build(full_args(attn, proj, 857)).state_dict()
            self.assertEqual(list(ref), list(sm))
            pre = "body.enc.layers." if attn == "softmax" and proj == "learned" else "body.enc."
            changed = {k for k in sm if sm[k].shape != ref[k].shape}
            expect = {f"{pre}{i}.{n}" for i in range(6)
                      for n in ("linear1.weight", "linear1.bias", "linear2.weight")}
            self.assertEqual(changed, expect, (attn, proj))
            for i in range(6):
                self.assertEqual(tuple(sm[f"{pre}{i}.linear1.weight"].shape), (857, 256))
                self.assertEqual(tuple(sm[f"{pre}{i}.linear2.weight"].shape), (256, 857))

    def test_no_ffn_rejects_a_width(self):
        with self.assertRaises(SystemExit):
            build(full_args(no_ffn=True, ffn_width=857))


class TestParameterCounts(unittest.TestCase):
    def test_follow_up_arm_counts(self):
        a = parameter_audit(build(full_args(*ARM_A[:2])))
        b = parameter_audit(build(full_args(*ARM_B[:2])))
        c = parameter_audit(build(full_args(*ARM_C)))
        std = parameter_audit(build(full_args()))
        self.assertEqual(a["model"], 5_008_610)
        self.assertEqual(a["model_compact"], 4_409_570)
        self.assertEqual(a["flows"] - a["flows_compact"], 599_040)
        self.assertEqual(b["model"], 3_739_394)
        self.assertEqual(c["model"], 4_409_624)
        self.assertEqual(std["model"], 4_923_650)
        self.assertEqual(c["model"] - a["model_compact"], 54)
        for x in (b, c, std):
            self.assertEqual(x["model_compact"], x["model"])
        # the audit stage reconstructs the intended architecture from the command-line flags
        self.assertEqual(AR.audit(full_args(*ARM_C))["model"], 4_409_624)

    def test_dead_flow_entries_cannot_matter(self):
        m = build(small_args("fska", "fixed"))
        g = t.Generator().manual_seed(3)
        flows = [mod.flow for mod in m.modules() if isinstance(mod, ReceiverAttention)]
        with t.no_grad():                                # move away from the identity initialization
            for f in flows:
                for p in f.parameters():
                    p.add_(t.randn(p.shape, generator=g) * 0.3)
        pos, feat, mask = inputs()
        m.train()
        sink = []
        loss = m(pos, feat, mask, sink).square().sum() + t.stack(sink).mean()
        loss.backward()
        masks = []
        for f in flows:
            keep = f.keep.bool()                         # (depth, D)
            L, H, D, hid = f.s_w1.shape
            dead = {n: t.zeros_like(getattr(f, n), dtype=t.bool) for n in ("s_w1", "t_w1", "s_w2", "t_w2", "s_b2", "t_b2")}
            for k in range(L):
                for n in ("s_w1", "t_w1"):
                    dead[n][k][:, ~keep[k], :] = True
                for n in ("s_w2", "t_w2"):
                    dead[n][k][:, :, keep[k]] = True
                for n in ("s_b2", "t_b2"):
                    dead[n][k][:, keep[k]] = True
            self.assertEqual(sum(int(v.sum()) for v in dead.values()), flow_dead_entries(f))
            for n, d in dead.items():
                gr = getattr(f, n).grad
                self.assertTrue(bool((gr[d] == 0).all()), n)
                self.assertTrue(bool((gr[~d] != 0).any()), n)       # the live entries do get gradient
            masks.append(dead)
        m.eval()
        with t.no_grad():
            before = m(pos, feat, mask)
            for f, dead in zip(flows, masks):
                for n, d in dead.items():
                    p = getattr(f, n)
                    p[d] = t.randn(int(d.sum()), generator=g) * 5
            self.assertTrue(t.equal(before, m(pos, feat, mask)))


class TestCheckpointLoading(unittest.TestCase):
    def test_round_trip_and_width_from_the_checkpoint(self):
        pos, feat, mask = inputs(seed=4)
        for attn, proj in (("softmax", "learned"), ("fska", "fixed")):
            m = build(small_args(attn, proj, 27)).eval()
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "m.pt")
                t.save(m.state_dict(), p)
                sd = t.load(p)
            self.assertEqual(AR.ffn_width_of(sd), 27)
            A = AR.match_ffn_width(small_args(attn, proj, None, seed=5), sd)     # eval path, width omitted
            self.assertEqual(A.ffn_width, 27)
            m2 = build(A)
            res = m2.load_state_dict(sd, strict=True)
            self.assertEqual((res.missing_keys, res.unexpected_keys), ([], []))
            m2.eval()
            with t.no_grad():
                self.assertTrue(t.equal(m(pos, feat, mask), m2(pos, feat, mask)), (attn, proj))
            with self.assertRaises(SystemExit):
                AR.match_ffn_width(small_args(attn, proj, 32), sd)
            sd_default = build(small_args(attn, proj)).state_dict()
            self.assertIsNone(AR.match_ffn_width(small_args(attn, proj), sd_default).ffn_width)

    def test_archived_layout_keys(self):
        sd = {k[len("body."):]: v for k, v in build(small_args()).state_dict().items()}   # no "body." prefix
        self.assertEqual(AR.ffn_width_of(sd), 4 * 32)


@unittest.skipUnless(t.cuda.is_available(), "needs CUDA")
class TestMatchedDataStream(unittest.TestCase):
    def test_arms_leave_the_cuda_stream_identical(self):
        """Minibatch indices and augmentations come from the default CUDA generator. Building any arm on the CPU
        must leave it at the seeded state, and training steps (bf16 forward, backward, AdamW) must draw nothing
        from it, whatever the arm's tensor shapes."""
        dev = t.device("cuda")
        states = []
        for attn, proj, w in (ARM_A, ARM_B, ARM_C):
            m = build(full_args(attn, proj, w)).to(dev).train()
            s0 = t.cuda.get_rng_state(dev)
            states.append(s0)
            pos, feat, mask = (x.to(dev) for x in inputs(B=64, seed=9))
            opt = t.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
            for _ in range(2):
                sink = [] if attn == "fska" else None
                with t.autocast("cuda", dtype=t.bfloat16):
                    out = m(pos, feat, None, sink).float()
                loss = out.norm(dim=-1).mean() + (1e-3 * t.stack(sink).mean() if sink else 0.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                t.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            with t.no_grad():
                m(pos, feat)
            self.assertTrue(t.equal(t.cuda.get_rng_state(dev), s0), (attn, proj, w))
        for s in states[1:]:
            self.assertTrue(t.equal(s, states[0]))


if __name__ == "__main__":
    unittest.main()
