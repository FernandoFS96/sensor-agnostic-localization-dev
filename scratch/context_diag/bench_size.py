"""CPU inference time of ctxreg sizes (random weights; timing does not depend on them).

One deployment: a calibration context of n points and a target transit of 50 points,
B2 tone input size; float32; median of repeated calls. Usage: bench_size.py [--threads 1]
"""
import argparse, sys, time
import torch as t
sys.path.insert(0, ".")
from src.models.ctxreg import ContextRegressor

ap = argparse.ArgumentParser(); ap.add_argument("--threads", type=int, default=1); ap.add_argument("--n", type=int, default=10)
A = ap.parse_args(); t.set_num_threads(A.threads)
ck = t.load("output/hydra/training/2026-11-16/PD_B_ctxreg_attn_lean_r80k/seed_0/best.pt", map_location="cpu", weights_only=False)
cfg0, fd = dict(ck["config"]["spatial"]), ck["feat_dim"]
sizes = [("d256 l6 f4 (C)", {}), ("d256 l6 f2", dict(set_ffn_mult=2)), ("d256 l4 f4", dict(set_layers=4, ctx_attn_layers=[1, 2, 3, 4])),
         ("d192 l6 f4", dict(set_d_model=192)), ("d192 l6 f2", dict(set_d_model=192, set_ffn_mult=2)), ("d128 l6 f4", dict(set_d_model=128)),
         ("gate closed d256 l6 f4", dict(ctx_gate=False))]
S = cfg0.get("n_sensors", 10)
cx, cy, tx = t.randn(1, A.n, fd), t.randn(1, A.n, 3), t.randn(1, 50, fd)
sp = t.randn(1, S, 3) * 100
print(f"[bench_size] CPU, {A.threads} thread(s), {A.n} calibration points + 50 target points per call")
for lbl, kw in sizes:
    c = dict(cfg0); c.update(kw)
    m = ContextRegressor(256, fd, 3, spatial_cfg=c).eval()
    for mod in m.modules():
        if hasattr(mod, "bf16"): mod.bf16 = False
    npar = sum(p.numel() for p in {id(p): p for p in m.parameters()}.values()) / 1e6
    with t.inference_mode():
        for _ in range(3): m(cx, cy, tx, None, sensor_pos=sp)
        ts = []
        for _ in range(15):
            a = time.perf_counter(); m(cx, cy, tx, None, sensor_pos=sp); ts.append(time.perf_counter() - a)
    ts.sort(); ms = ts[len(ts) // 2] * 1e3
    print(f"  {lbl:24s} {npar:5.2f} M   {ms:7.1f} ms per transit   {ms / 50 * 1e3:7.0f} us per position")
