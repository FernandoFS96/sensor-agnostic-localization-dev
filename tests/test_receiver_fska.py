"""Tests of the receiver-attention variants of the B1 sensor-set regressor (src/models/receiver_attn.py,
scripts/eval/acoustic_regressor.py --attn/--proj; FSKA receiver pilot, notes/fska_pfn/receiver_b1_pilot.md).
Synthetic fixtures; the last class needs the B1 validation cache and the archived B1 checkpoint.

    /home/fer/miniconda3/envs/torch/bin/python -m unittest tests.test_receiver_fska -v
"""
import argparse
import copy
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch as t
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import acoustic_regressor as AR                                              # noqa: E402
from src.models import spectral_attn as SA                                    # noqa: E402
from src.models.receiver_attn import (ReceiverAttention, ReceiverLayer, fixed_orthogonal,  # noqa: E402
                                      parameter_audit)

ARMS = [("softmax", "learned"), ("softmax", "fixed"), ("fska", "learned"), ("fska", "fixed")]
D, LAYERS, S, FIN = 32, 2, 6, 7                 # 8 heads of width 4 (SensorSetRegressor's fixed head count)


def args(attn="softmax", proj="learned", **kw):
    a = dict(encoder="set", pos_code="raw", d=D, layers=LAYERS, loss="euclid", tokenizer="mlp", no_ffn=False,
             summary="readout", attn=attn, proj=proj, spectral_pairs=4, spectral_flow_depth=2,
             spectral_flow_hidden=8, spectral_eval_seed=173, value_seed=0, seed=0)
    a.update(kw)
    return argparse.Namespace(**a)


def net(attn="softmax", proj="learned", seed=0, **kw):
    t.manual_seed(seed)
    return AR.Net(args(attn, proj, seed=seed, **kw), FIN, S)


def inputs(B=5, seed=0):
    g = t.Generator().manual_seed(seed)
    pos = t.randn(B, S, 2, generator=g) * 80
    feat = t.randn(B, S, FIN, generator=g)
    mask = t.ones(B, S, dtype=t.bool)
    mask[1, 4:] = False
    mask[2, 0] = False
    return pos, feat, mask


def activate(m, seed=1):
    """Nonzero flow outputs so the spectral layers are not at their identity initialization."""
    g = t.Generator().manual_seed(seed)
    with t.no_grad():
        for mod in m.modules():
            if isinstance(mod, ReceiverAttention) and mod.kernel == "fska":
                for p in (mod.flow.s_w2, mod.flow.t_w2, mod.flow.s_b2, mod.flow.t_b2):
                    p.copy_(t.randn(p.shape, generator=g) * 0.3)
    return m


def close(a, b, atol=1e-5, rtol=1e-4):
    return t.allclose(a, b, atol=atol, rtol=rtol)


class TestLayerAndInit(unittest.TestCase):
    def test_custom_layer_matches_the_torch_layer(self):
        t.manual_seed(3)
        ref = nn.TransformerEncoderLayer(D, 8, 4 * D, dropout=0.0, activation="gelu", batch_first=True,
                                         norm_first=True)
        lay = ReceiverLayer(D, 4 * D, ReceiverAttention(D, 8, "softmax", "learned")).copy_from(ref)
        h = t.randn(4, S + 1, D)
        kpm = t.zeros(4, S + 1, dtype=t.bool)
        kpm[1, 3:] = True
        for mode in (True, False):
            ref.train(mode); lay.train(mode)
            self.assertTrue(close(lay(h, kpm), ref(h, src_key_padding_mask=kpm)), mode)

    def test_default_arm_is_the_original_encoder(self):
        m = net()
        self.assertIsInstance(m.body.enc, nn.TransformerEncoder)
        self.assertIn("body.enc.layers.0.self_attn.in_proj_weight", m.state_dict())

    def test_matched_initialization_and_random_state(self):
        base = net()
        rng0 = t.get_rng_state()
        sb = base.state_dict()
        maps = {"norm1": "norm1", "norm2": "norm2", "linear1": "linear1", "linear2": "linear2",
                "attn.out_proj": "self_attn.out_proj"}
        for attn, proj in ARMS[1:]:
            m = net(attn, proj)
            self.assertTrue(t.equal(t.get_rng_state(), rng0), (attn, proj))
            sm = m.state_dict()
            for k in sb:                                  # tokenizer, readout, head
                if not k.startswith("body.enc."):
                    self.assertTrue(t.equal(sm[k], sb[k]), (attn, proj, k))
            for i in range(LAYERS):
                for new, old in maps.items():
                    for suf in ("weight", "bias"):
                        self.assertTrue(t.equal(sm[f"body.enc.{i}.{new}.{suf}"], sb[f"body.enc.layers.{i}.{old}.{suf}"]))
                if proj == "learned":
                    self.assertTrue(t.equal(sm[f"body.enc.{i}.attn.in_proj.weight"],
                                            sb[f"body.enc.layers.{i}.self_attn.in_proj_weight"]))
        wa, wb = net("softmax", "fixed").state_dict(), net("fska", "fixed").state_dict()
        for i in range(LAYERS):
            self.assertTrue(t.equal(wa[f"body.enc.{i}.attn.w_value"], wb[f"body.enc.{i}.attn.w_value"]))
        self.assertFalse(t.equal(wa["body.enc.0.attn.w_value"], wa["body.enc.1.attn.w_value"]))

    def test_parameter_audit_adds_up(self):
        for attn, proj in ARMS:
            a = parameter_audit(net(attn, proj))
            self.assertEqual(a["model"], a["receiver_encoder"] + a["head"], (attn, proj))
            self.assertEqual(a["attention"], a["qkv"] + a["out_proj"] + a["flows"] + a["priors"], (attn, proj))
            self.assertEqual(a["qkv"] == 0, proj == "fixed")
            self.assertEqual(a["fixed_value_buffers"] > 0, proj == "fixed")


class TestSetBehaviour(unittest.TestCase):
    def test_joint_receiver_permutation(self):
        pos, feat, mask = inputs()
        perm = t.tensor([3, 0, 5, 1, 4, 2])
        for attn, proj in ARMS:
            m = activate(net(attn, proj)).eval()
            with t.no_grad():
                a = m(pos, feat, mask)
                b = m(pos[:, perm], feat[:, perm], mask[:, perm])
            self.assertTrue(close(a, b), (attn, proj))

    def test_missing_receivers_are_ignored(self):
        pos, feat, mask = inputs(seed=1)
        pos2, feat2 = pos.clone(), feat.clone()
        pos2[~mask] = 1e3 * t.randn_like(pos2[~mask])
        feat2[~mask] = 1e3 * t.randn_like(feat2[~mask])
        for attn, proj in ARMS:
            m = activate(net(attn, proj)).eval()
            with t.no_grad():
                self.assertTrue(close(m(pos, feat, mask), m(pos2, feat2, mask)), (attn, proj))

    def test_readout_is_always_a_valid_key(self):
        pos, feat, _ = inputs(seed=2)
        none = t.zeros(pos.shape[:2], dtype=t.bool)
        for attn, proj in ARMS:
            m = activate(net(attn, proj)).eval()
            with t.no_grad():
                a = m(pos, feat, none)
                b = m(pos * 3, feat * 2, none)
            self.assertTrue(bool(t.isfinite(a).all()) and close(a, b), (attn, proj))
            self.assertTrue(close(a[0], a[1]), (attn, proj))   # nothing but the readout: same for every row


class TestFixedValues(unittest.TestCase):
    def test_orthogonal_and_immutable(self):
        q = fixed_orthogonal(D, 5)
        self.assertTrue(t.allclose(q.T @ q, t.eye(D), atol=1e-5))
        for attn in ("softmax", "fska"):
            m = net(attn, "fixed")
            names = {n for n, _ in m.named_parameters()}
            self.assertFalse(any("w_value" in n for n in names), attn)
            w0 = {n: b.clone() for n, b in m.named_buffers() if n.endswith("w_value")}
            self.assertEqual(len(w0), LAYERS)
            for b in w0.values():
                self.assertTrue(t.allclose(b.T @ b, t.eye(D), atol=1e-5))
                blocks = b.view(D, 8, D // 8)
                self.assertTrue(t.allclose(t.einsum("dh,de->he", blocks[:, 0], blocks[:, 1]), t.zeros(4, 4), atol=1e-5))
            opt = t.optim.AdamW(m.parameters(), 1e-2)
            pos, feat, mask = inputs(seed=3)
            for _ in range(3):
                loss = m(pos, feat, mask).pow(2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            for n, b in m.named_buffers():
                if n in w0:
                    self.assertTrue(t.equal(b, w0[n]), (attn, n))


def dense_reference(att, x, kpm):
    """The spectral block computed with dense normalized affinities (test oracle)."""
    B, Sx, Dx = x.shape
    Q, K, V = att.heads(x)
    w, _ = att.flow(att.eval_noise.to(Q.dtype))
    a, b = w[..., :att.dh], w[..., att.dh:]
    A = SA.kernel_weights(SA.spectral_features(Q, a, b, "fska"), SA.spectral_features(K, a, b, "fska"), kpm)
    return att.out_proj((A @ V).transpose(1, 2).reshape(B, Sx, Dx))


class TestSpectralBlock(unittest.TestCase):
    def test_dense_and_factorized_agree_with_gradients(self):
        for proj in ("learned", "fixed"):
            t.manual_seed(4)
            att = activate(nn.Sequential(ReceiverAttention(D, 8, "fska", proj, pairs=4, flow_depth=2,
                                                           flow_hidden=8)))[0].double().eval()
            x = t.randn(3, S + 1, D, dtype=t.float64, requires_grad=True)
            kpm = t.zeros(3, S + 1, dtype=t.bool)
            kpm[1, 2:] = True
            o1 = att(x, kpm)
            g1 = t.autograd.grad(o1.pow(2).sum(), [x] + [p for p in att.parameters()], allow_unused=True)
            o2 = dense_reference(att, x, kpm)
            g2 = t.autograd.grad(o2.pow(2).sum(), [x] + [p for p in att.parameters()], allow_unused=True)
            self.assertTrue(t.allclose(o1, o2, atol=1e-10), proj)
            for a, b in zip(g1, g2):
                if a is not None or b is not None:
                    self.assertTrue(t.allclose(a, b, atol=1e-9), proj)

    def test_fixed_evaluation_draws(self):
        pos, feat, mask = inputs(seed=5)
        for proj in ("learned", "fixed"):
            m = activate(net("fska", proj))
            m.eval()
            with t.no_grad():
                e1, e2 = m(pos, feat, mask), m(pos, feat, mask)
                parts = t.cat([m(pos[i:i + 1], feat[i:i + 1], mask[i:i + 1]) for i in range(len(pos))])
            self.assertTrue(t.equal(e1, e2), proj)
            self.assertTrue(close(parts, e1), proj)          # one draw shared by the whole batch
            m.train()
            with t.no_grad():
                t1, t2 = m(pos, feat, mask), m(pos, feat, mask)
            self.assertFalse(close(t1, t2, atol=1e-7, rtol=0), proj)

    def test_checkpoint_round_trip(self):
        pos, feat, mask = inputs(seed=6)
        for attn, proj in ARMS:
            m = activate(net(attn, proj)).eval()
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "m.pt")
                t.save(m.state_dict(), p)
                m2 = net(attn, proj, seed=7)               # different initialization, then strict load
                res = m2.load_state_dict(t.load(p), strict=True)
            self.assertEqual((res.missing_keys, res.unexpected_keys), ([], []))
            m2.eval()
            with t.no_grad():
                self.assertTrue(t.equal(m(pos, feat, mask), m2(pos, feat, mask)), (attn, proj))

    def test_localization_loss_reaches_the_flow_without_penalty(self):
        pos, feat, mask = inputs(B=16, seed=8)
        tgt = t.randn(16, 2)
        for proj in ("learned", "fixed"):
            m = net("fska", proj).train()
            flow = [mod.flow for mod in m.modules() if isinstance(mod, ReceiverAttention)][0]
            opt = t.optim.Adam(m.parameters(), 3e-3)
            losses = []
            for step in range(60):
                sink = []
                loss = (m(pos, feat, mask, sink) - tgt).norm(dim=-1).mean()   # penalty weight 0: not added
                self.assertEqual(len(sink), LAYERS)
                opt.zero_grad(); loss.backward()
                if step == 0:                               # identity flow: the last layers get the gradient
                    self.assertGreater(float(flow.s_w2.grad.abs().sum() + flow.t_w2.grad.abs().sum()), 0.0)
                if step == 1:                               # after one update, the first layers too
                    self.assertGreater(float(flow.s_w1.grad.abs().sum() + flow.t_w1.grad.abs().sum()), 0.0)
                opt.step()
                losses.append(float(loss))
            self.assertLess(np.mean(losses[-10:]), 0.7 * np.mean(losses[:10]), proj)


CACHE = os.path.join(ROOT, "output/fska_pfn/b1_receiver_v1/raw_cache")
B1OUT = os.path.join(ROOT, "output/eval_paper/baselines/b1")
# acoustic_raw_s1.pt: the standard recipe (seed 1, 80k steps), saved in the current Net layout.
# acoustic_raw.pt (seed 0, the published 3.01 m run) predates the Net wrapper: its keys lack the "body." prefix.
OLD = [(os.path.join(B1OUT, "acoustic_raw_s1.pt"), ""), (os.path.join(B1OUT, "acoustic_raw.pt"), "body.")]
HAVE = os.path.exists(os.path.join(CACHE, "val.npz")) and os.path.exists(os.path.join(CACHE, "val_raw.npy")) \
    and all(os.path.exists(p) for p, _ in OLD)
HEAD_SCRIPT = r"""
import argparse, sys, numpy as np, torch as t
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1] + "/scripts/eval")
import acoustic_regressor as AR
A = argparse.Namespace(encoder="set", pos_code="raw", d=256, layers=6, loss="euclid", tokenizer="mlp",
                       no_ffn=False, summary="readout")
net = AR.Net(A, 201, 10)
sd = {sys.argv[4] + k: v for k, v in t.load(sys.argv[2], map_location="cpu").items()}
net.load_state_dict(sd); net.eval()
z = np.load(sys.argv[3])
with t.no_grad():
    out = net(t.tensor(z["pos"]), t.tensor(z["feat"]))
np.save(sys.argv[3].replace(".npz", "_out.npy"), out.numpy())
"""


@unittest.skipUnless(HAVE, "B1 validation cache or archived checkpoint missing")
class TestArchivedCheckpoint(unittest.TestCase):
    def test_default_path_reproduces_the_archived_b1_checkpoint(self):
        A = args(d=256, layers=6)
        D_ = AR.load_pool(CACHE, "val", "raw", t.device("cpu"))
        idx = t.arange(0, 2048)
        pos, feat, _, _ = AR.batch(D_, idx, argparse.Namespace(pos_err=0.0, frame="centroid", aug="rot"), train=False)
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(f"git -C {ROOT} archive HEAD scripts/eval/acoustic_regressor.py src | tar -x -C {d}",
                           shell=True, check=True)
            with open(os.path.join(d, "head.py"), "w") as f:
                f.write(HEAD_SCRIPT)
            p = os.path.join(d, "in.npz")
            np.savez(p, pos=pos.contiguous().numpy(), feat=feat.contiguous().numpy())
            for path, prefix in OLD:
                m = AR.Net(A, 201, 10)
                sd = {prefix + k: v for k, v in t.load(path, map_location="cpu").items()}
                res = m.load_state_dict(sd, strict=True)
                self.assertEqual((res.missing_keys, res.unexpected_keys), ([], []))
                self.assertIsInstance(m.body.enc, nn.TransformerEncoder)
                m.eval()
                with t.no_grad():
                    out = m(pos.contiguous(), feat.contiguous()).numpy()
                subprocess.run([sys.executable, "-I", os.path.join(d, "head.py"), d, path, p, prefix], check=True)
                ref = np.load(p.replace(".npz", "_out.npy"))
                self.assertTrue(np.array_equal(out, ref), (path, np.abs(out - ref).max()))


if __name__ == "__main__":
    unittest.main()
