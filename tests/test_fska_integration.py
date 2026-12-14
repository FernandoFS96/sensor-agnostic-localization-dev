"""Integration checks of the spectral context attention on the tone B2 data and checkpoints
(notes/fska_pfn). Needs the B2 split under data/ and the archived softmax checkpoint; the
optimization smoke uses a small cached subset of training deployments (written on the first run,
which reads train_data.pkl once, about 30 s and 8 GB). From the repository root:

    /home/fer/miniconda3/envs/torch/bin/python -m unittest tests.test_fska_integration -v
"""
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch as t

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import eval_calibration as EC                                                 # noqa: E402
import eval_suite as E                                                        # noqa: E402
from src.models.registry import build_model                                  # noqa: E402

B2 = os.path.join(ROOT, "data/pathD/hermite_distinct/processed/geometry_split")
H1 = os.path.join(ROOT, "data/drift/pathD_h1/hermite_distinct/processed/geometry_split")
ARCHIVE = os.path.join(ROOT, "output/hydra/training/2026-11-27/PD_B_lean_win_d192_l6_f2_r320k_ln5/seed_0/best.pt")
SUBSET = os.path.join(ROOT, "output/fska_pfn/cache/train_subset_8dep.pkl")
DEV = "cuda" if t.cuda.is_available() else "cpu"
HAVE_DATA = os.path.exists(os.path.join(B2, "val_data.pkl")) and os.path.exists(ARCHIVE)

_POOLS = {}


def pool(split, data_dir=B2):
    key = (split, data_dir)
    if key not in _POOLS:
        _POOLS[key] = EC.load_pool(data_dir, 18, split)
    return _POOLS[key]


def batch_inputs(b, pr, n_ctx=10):
    """eval_calibration-style tensors for pairs pr (normalized calibration labels), contiguous: the
    stored sensor positions are column-major, and the memory layout changes the float summation
    order (about 1e-6), so the compared runs must get the same layout."""
    cy = t.tensor(np.stack([c[2]["y"][:n_ctx] for c in pr]), device=DEV)
    z = {"cx": t.tensor(np.stack([c[2]["X"][:n_ctx] for c in pr]), device=DEV), "cy": (cy - b["ym"]) / b["ys"],
         "tx": t.tensor(np.stack([c[1]["X"] for c in pr]), device=DEV),
         "sp": t.tensor(np.stack([c[1]["sp"] for c in pr]), device=DEV)}
    return {k: v.contiguous() for k, v in z.items()}


HEAD_SCRIPT = r"""
import sys, numpy as np, torch as t
sys.path.insert(0, sys.argv[1])
from src.models.registry import model_from_checkpoint
dev = sys.argv[4]
ck = t.load(sys.argv[2], map_location=dev, weights_only=False)
m, _ = model_from_checkpoint(ck, dev)
for mod in m.modules():
    if hasattr(mod, "bf16"):
        mod.bf16 = False
z = np.load(sys.argv[3])
with t.no_grad():
    mean, var = m(*(t.tensor(z[k], device=dev) for k in ("cx", "cy", "tx")), None, sensor_pos=t.tensor(z["sp"], device=dev))[:2]
np.savez(sys.argv[3].replace(".npz", "_out.npz"), mean=mean.cpu().numpy(), var=var.cpu().numpy())
"""


@unittest.skipUnless(HAVE_DATA, "tone B2 data or archived checkpoint missing")
class TestArchiveAndSplits(unittest.TestCase):
    def test_archived_softmax_loads_strictly_and_matches_head_code(self):
        b = E.load_model(ARCHIVE, DEV)                 # current code; model_from_checkpoint loads strictly
        model = b["model"]
        ck = t.load(ARCHIVE, map_location="cpu", weights_only=False)
        self.assertNotIn("ctx_kernel", ck["config"]["spatial"])        # written before the option existed
        self.assertEqual(model.ctx_kernel, "softmax")
        res = model.load_state_dict(ck["model"], strict=True)
        self.assertEqual((res.missing_keys, res.unexpected_keys), ([], []))
        pr = EC.pairs(pool("pooled"), 6, 0)[:64]
        z = batch_inputs(b, pr)
        with t.no_grad():
            mean, var = model(z["cx"], z["cy"], z["tx"], None, sensor_pos=z["sp"])[:2]
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(f"git -C {ROOT} archive HEAD src | tar -x -C {d}", shell=True, check=True)
            with open(os.path.join(d, "head_predict.py"), "w") as f:
                f.write(HEAD_SCRIPT)
            p = os.path.join(d, "inputs.npz")
            np.savez(p, **{k: v.cpu().numpy() for k, v in z.items()})
            subprocess.run([sys.executable, "-I", os.path.join(d, "head_predict.py"), d, ARCHIVE, p, DEV], check=True)
            ref = np.load(p.replace(".npz", "_out.npz"))
        self.assertTrue(np.array_equal(ref["mean"], mean.cpu().numpy()), np.abs(ref["mean"] - mean.cpu().numpy()).max())
        self.assertTrue(np.array_equal(ref["var"], var.cpu().numpy()), np.abs(ref["var"] - var.cpu().numpy()).max())

    def test_split_selection(self):
        sp = json.load(open(os.path.join(B2, "splits.json")))
        val, test, both = (set(pool(s)) for s in ("val", "test", "pooled"))
        self.assertEqual((len(val), len(test)), (400, 400))
        self.assertFalse(val & test)
        self.assertEqual(both, val | test)
        self.assertEqual(val, set(sp["val"]))
        self.assertEqual(test, set(sp["test"]))
        self.assertFalse((val | test) & set(sp["train"]))
        for split, gids in (("val", val), ("test", test)):
            self.assertTrue(all(it["pool"] == split and it["gid"] == g for g, its in pool(split).items() for it in its))
            pr = EC.pairs(pool(split), 6, 0)
            self.assertEqual(len(pr), 6 * len(gids))
            self.assertEqual({g for g, _, _ in pr}, gids)
            self.assertTrue(all(dn["gid"] == g and dn["traj"] != tg["traj"] and dn["th"] == tg["th"] for g, tg, dn in pr))
            fr = EC.pairs(pool(split), 6, 0, foreign_donor=True)
            self.assertTrue(all(dn["gid"] != g and dn["gid"] in gids for g, _, dn in fr))

    @unittest.skipUnless(os.path.exists(os.path.join(H1, "val_data.pkl")), "drift copy pathD_h1 missing")
    def test_drift_donors_follow_the_split(self):
        o, d = pool("val"), pool("val", H1)
        self.assertEqual(set(o), set(d))
        g = sorted(o)[0]
        a = {(it["traj"], it["th"]): it for it in o[g]}
        for it in d[g]:
            ref = a[(it["traj"], it["th"])]
            self.assertTrue(np.allclose(it["y"][:, :2], ref["y"][:, :2], atol=1e-3)
                            and np.allclose(it["sp"][:, :2], ref["sp"][:, :2], atol=1e-3))
            self.assertFalse(np.allclose(it["X"], ref["X"]))         # perturbed acoustics, same geometry


B2_SPATIAL = dict(enabled=True, encoder="set", set_d_model=192, set_layers=6, set_heads=8, set_ffn_mult=2,
                  set_bf16=False, ctx_gate=True, ctx_mode="attn", ctx_share=True, ctx_pool_layers=0,
                  ctx_attn_layers=[1, 2, 5, 6], ctx_drop=0.0)


def training_subset():
    if not os.path.exists(SUBSET):
        S = pickle.load(open(os.path.join(B2, "train_data.pkl"), "rb"))
        gids = sorted({int(s["geometry_id"]) for s in S})[:8]
        os.makedirs(os.path.dirname(SUBSET), exist_ok=True)
        pickle.dump([s for s in S if int(s["geometry_id"]) in set(gids)], open(SUBSET, "wb"))
    return pickle.load(open(SUBSET, "rb"))


@unittest.skipUnless(os.path.exists(SUBSET) or os.path.exists(os.path.join(B2, "train_data.pkl")), "no training data")
class TestOptimizationSmoke(unittest.TestCase):
    def test_overfit_training_deployments(self):
        S = training_subset()
        train_ids = set(json.load(open(os.path.join(B2, "splits.json")))["train"])
        self.assertTrue({int(s["geometry_id"]) for s in S} <= train_ids)
        X = np.stack([s["X"] for s in S]).astype(np.float32)
        Y = np.stack([s["y"] for s in S]).astype(np.float32)
        SP = np.stack([s["sensor_pos"] for s in S]).astype(np.float32)
        # donor: the next transit of the same deployment and channel option (fixed); context = its first 10 fixes
        key = [(int(s["geometry_id"]), round(float(s["theta"]), 6)) for s in S]
        donor = [next(j for j in list(range(i + 1, len(S))) + list(range(i)) if key[j] == key[i]) for i in range(len(S))]
        ym, ys = Y.reshape(-1, 3).mean(0), Y.reshape(-1, 3).std(0) + 1e-6
        Yn = (Y - ym) / ys
        dev = DEV
        T = lambda a: t.tensor(a, device=dev)
        for kern in ("fska",):
            t.manual_seed(0)
            m, _ = build_model("ctxreg", 256, X.shape[-1], 3, dropout=0.0, frame="centroid",
                               spatial_cfg=dict(B2_SPATIAL, n_sensors=SP.shape[1], ctx_kernel=kern))
            m = m.to(dev)
            m.set_y_stats(T(ym), T(ys))
            m.spatial_encoder.set_acoustic_stats(float(X.mean()), float(X.std()))
            for blk in m.ctx_attn.values():
                blk.fixed_noise = True                 # fixed draws for the diagnosis
            flow0 = {k: v.detach().clone() for k, v in m.named_parameters() if ".flow." in k}
            opt = t.optim.Adam(m.parameters(), lr=3e-4)
            idx = np.arange(len(S))
            cx, cy = T(X[donor][:, :10]), T(Yn[donor][:, :10])
            hist = []
            m.train()
            for step in range(300):
                bi = idx[(step * 16) % len(S):(step * 16) % len(S) + 16]
                out = m(cx[bi], cy[bi], T(X[bi]), T(Yn[bi]), sensor_pos=T(SP[bi]))
                opt.zero_grad(); out[2].backward(); opt.step()
                hist.append(float(out[4]))
            first, last = np.mean(hist[:15]), np.mean(hist[-15:])
            print(f"\n[{kern}] overfit: localization NLL {first:.3f} -> {last:.3f} (per normalized coordinate)")
            self.assertLess(last, first - 1.0)
            # The localization loss alone reaches the output map and the flow
            out = m(cx[:16], cy[:16], T(X[:16]), T(Yn[:16]), sensor_pos=T(SP[:16]))
            opt.zero_grad(); out[4].backward()
            blk = m.ctx_attn["0"]
            self.assertGreater(float(blk.out_proj.weight.abs().sum()), 0.0)
            self.assertGreater(float(blk.out_proj.weight.grad.abs().sum()), 0.0)
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in blk.flow.parameters()), 0.0)
            moved = max(float((v - flow0[k]).abs().max()) for k, v in m.named_parameters() if ".flow." in k)
            self.assertGreater(moved, 0.0)
            m.eval()
            with t.no_grad():
                mean = m(cx[:8], cy[:8], T(X[:8]), None, sensor_pos=T(SP[:8]))[0] * T(ys) + T(ym)
            spread = float(mean[..., :2].std(1).mean())     # m, along each transit
            print(f"[{kern}] predictions vary along the transits: mean sd {spread:.1f} m; flow moved by up to {moved:.2e}")
            self.assertGreater(spread, 5.0)


if __name__ == "__main__":
    unittest.main()
