"""Inference timing, learned model vs strong-search MFP, tone B2 (30 Nov 2026, user request: argument 1's cost claim).
Run ONLY on an idle machine (user condition: no other GPU job, low CPU load); the script records the machine state at
the start and at the end and prints VALID / INVALID accordingly.

Unit = one deployment as used in the paper: 10 calibration points of one transit + the 50 points of another transit.
  learned  the final tone B2 model (320k, seed 0), float32, one deployment per call:
           GPU latency (batch 1), one CPU core latency (batch 1), GPU throughput (batch 64, time per deployment)
  MFP      the strong search of the paired tests (b2_focal.py: random 400 + Nelder-Mead 200 evals x 4 starts), one
           environment fit from the 10 calibration points + its replica table (one CPU core each, as in b2_focal's
           workers), then the position search of the 50 points (b2_mfp.py's grid + refinement, on the GPU as in the paper)
Usage: timing_inference.py [--n-mfp 3] [--smoke]   (--smoke: tiny settings, CPU only, to test the code; not a measurement)
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # one core for the CPU parts
    os.environ[v] = "1"
import argparse, contextlib, glob, io, subprocess, sys, time
import numpy as np
import torch as t
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, os.path.join(REPO, "scripts", "eval", "mfp"))
import eval_suite as E  # noqa: E402
from eval_calibration import load_pool, pairs, predict  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data/pathD/hermite_distinct/processed/geometry_split")
ap.add_argument("--model", default=None, help="checkpoint (default: PD_B_lean_win_d192_l6_f2_r320k_ln5 seed 0)")
ap.add_argument("--n-mfp", type=int, default=3); ap.add_argument("--smoke", action="store_true")
A = ap.parse_args()
os.chdir(REPO); t.set_num_threads(1)
GPU = t.device("cpu" if A.smoke or not t.cuda.is_available() else "cuda")


def machine_state():
    """Other GPU compute processes, GPU utilization, 1-min load average."""
    try:
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                              text=True).stdout.split()
        util = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        apps, util = [], "n/a"
    others = [p for p in apps if p != str(os.getpid())]
    return {"other_gpu_procs": len(others), "gpu_util": util, "load1": os.getloadavg()[0]}


def bench(fn, sync, warm, n):
    for _ in range(warm):
        fn()
    sync(); ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t0)
    ts = np.array(ts) * 1000
    return f"median {np.median(ts):8.2f} ms (p10 {np.percentile(ts, 10):.2f}, p90 {np.percentile(ts, 90):.2f}, n {n})"


s0 = machine_state(); T0 = time.time()
print(f"[timing] start {time.strftime('%F %T')}  machine: {s0}  {'SMOKE TEST, not a measurement' if A.smoke else ''}",
      flush=True)
gsync = (lambda: t.cuda.synchronize()) if GPU.type == "cuda" else (lambda: None)

# ---- learned ----
ck = A.model or sorted(glob.glob("output/hydra/training/*/PD_B_lean_win_d192_l6_f2_r320k_ln5/seed_0/best.pt"))[-1]
by_gid = load_pool(A.data_dir, 18); pr = pairs(by_gid, 6, 0)
def batch(chunk, dev):
    st = lambda k, i: t.tensor(np.stack([c[i][k] for c in chunk]), device=dev)
    return st("X", 1), st("X", 2), st("y", 2), st("sp", 1)
print(f"[timing] learned: {ck}", flush=True)
for dev, lab, warm, n, nb in ((GPU, "GPU, batch 1", 20, 200, 1), (t.device("cpu"), "1 CPU core, batch 1", 5, 30, 1),
                              (GPU, "GPU, batch 64", 5, 50, 64)):
    if A.smoke:
        warm, n = 1, 3
    b = E.load_model(ck, dev); Xt, Xd, yd, sp = batch(pr[:nb], dev)
    sync = gsync if dev.type == "cuda" else (lambda: None)
    r = bench(lambda: predict(b, Xt, Xd, yd, sp, 10), sync, warm, n)
    mu, _ = predict(b, Xt, Xd, yd, sp, 10); yt = t.tensor(np.stack([c[1]["y"] for c in pr[:nb]]), device=dev)
    err = (mu - yt).norm(dim=-1).mean().item()
    print(f"  learned {lab:20s} {r}{'  -> per deployment / 64' if nb > 1 else ''}  (check: MAE {err:.2f} m)", flush=True)
    del b

# ---- MFP (strong search) ----
import b2_focal as BF, b2_tables as TB, forward as F  # noqa: E402
n_rand, n_nm, n_starts = (4, 4, 1) if A.smoke else (400, 200, 4)
data = E.load_data(A.data_dir, t.device("cpu"), load_cap=18)
items = E.subsample_test(data["by_gid"], 6, 0); by = {}
for X, y, g, spt in items:
    by.setdefault(g, []).append((X, y, spt))
HG = np.arange(0.0, 1300.0, 0.05); SIG = 0.05; w0 = np.pi / 20; nn_ = np.arange(201)
CS = t.tensor(np.stack([np.cos(w0 * nn_), np.sin(w0 * nn_)]), dtype=t.float32, device=GPU)
g1 = t.arange(-1100, 1100.01, 2.0 if not A.smoke else 50.0, device=GPU); loc = t.arange(-3, 3.01, 0.25, device=GPU)
LX, LY = t.meshgrid(loc, loc, indexing="ij"); LOC = t.stack([LX.ravel(), LY.ravel()], -1)
tone_t = lambda X: t.complex(t.einsum("pns,n->ps", X.view(-1, 201, 10), CS[0]), -t.einsum("pns,n->ps", X.view(-1, 201, 10), CS[1])) * 2 / 201
def replica_t(tab, h):
    i = (h / 0.05).clamp(0, len(HG) - 2); i0 = i.floor().long(); f = (i - i0).to(t.float32)
    return tab[i0] * (1 - f) + tab[i0 + 1] * f
def misfit_t(z, r):
    e2 = (t.log(r.abs() + 1e-12) - t.log(z.abs() + 1e-12)) ** 2 + t.angle(r * z.conj()) ** 2
    return t.log1p(e2 / SIG ** 2).sum(-1)
def localize(tab, X, sp):   # b2_mfp.py's search, one transit
    c = sp[:, :2].mean(0); GX, GY = t.meshgrid(c[0] + g1, c[1] + g1, indexing="ij"); G = t.stack([GX.ravel(), GY.ravel()], -1)
    R = replica_t(tab, (G[:, None, :] - sp[None, :, :2]).norm(dim=-1))[None]; z = tone_t(X)
    p0 = G[t.cat([misfit_t(zb[:, None, :], R).argmin(1) for zb in z.split(8)])]
    Pc = p0[:, None, :] + LOC[None]
    m = misfit_t(z[:, None, :], replica_t(tab, (Pc[:, :, None, :] - sp[None, None, :, :2]).norm(dim=-1)))
    return Pc[t.arange(len(z)), m.argmin(1)]
print(f"[timing] MFP: random {n_rand} + Nelder-Mead {n_nm} x {n_starts} starts, {A.n_mfp if not A.smoke else 1} deployments",
      flush=True)
for g in sorted(by)[:(1 if A.smoke else A.n_mfp)]:
    (Xa, ya, spa), (Xb, yb, _) = by[g][0], by[g][1]           # calibration transit a, target transit b
    Xa, ya, sp_np = Xa[0].numpy(), ya[0].numpy(), spa[0].numpy()
    w0c, c0 = time.perf_counter(), time.process_time()
    v, f, nev = BF.fit(ya[:10, :2], sp_np[:, :2], BF.tone(Xa[:10]), n_rand, n_nm, seed=g * 2, n_starts=n_starts)
    w1c, c1 = time.perf_counter(), time.process_time()
    F.base.generate_params = F._ORIG_GP
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        h, zt = TB.table(F.env_of(v), nproc=1)
    w2c, c2 = time.perf_counter(), time.process_time()
    tab = t.tensor(np.interp(HG, h, zt.real) + 1j * np.interp(HG, h, zt.imag), dtype=t.complex64, device=GPU)
    spg = spa[0].to(GPU); Xg = Xb[0].to(GPU)
    localize(tab, Xg, spg); gsync()                            # warm-up
    w3c = time.perf_counter(); est = localize(tab, Xg, spg); gsync(); w4c = time.perf_counter()
    err = (est - yb[0, :, :2].to(GPU)).norm(dim=-1).mean().item()
    print(f"  MFP g{g}: environment fit {w1c - w0c:7.1f} s wall / {c1 - c0:7.1f} s CPU ({nev} forward-model runs, "
          f"{1000 * (w1c - w0c) / nev:.0f} ms each); replica table {w2c - w1c:6.1f} s wall / {c2 - c1:6.1f} s CPU; "
          f"position search, 50 points, {GPU.type} {1000 * (w4c - w3c):8.1f} ms  (check: MAE {err:.2f} m)", flush=True)

s1 = machine_state()
ok = all(s["other_gpu_procs"] == 0 and s["load1"] < 4.0 for s in (s0, s1)) and not A.smoke
print(f"[timing] end {time.strftime('%F %T')} ({time.time() - T0:.0f} s)  machine: {s1}", flush=True)
print(f"[timing] {'VALID' if ok else 'INVALID'}: other GPU processes and 1-min load average < 4 at start and end"
      + (" (smoke test)" if A.smoke else ""), flush=True)
