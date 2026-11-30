"""Why the learned chirp model fails at low SNR (25 Nov 2026, notes 13.32). (a) Dose response on the nominal copy: add a
constant to the delay spread (feature 3) of the targets, of the calibration context, or of both. (b) On the 0 dB copy:
restore the nominal delay spread in the targets only or in the context only. Also the mean radial bias of the
estimates (distance to the array centroid, estimate minus truth). 3 final chirp seeds averaged; eval seed 0.
Usage: mismatch_spread_dose.py"""
import glob, os, sys
import numpy as np, torch as t
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "eval"))
import eval_suite as E  # noqa: E402
from eval_calibration import load_pool, pairs, predict  # noqa: E402
dev = t.device("cuda"); F = 3
ck = lambda n, s: sorted(glob.glob(f"output/hydra/training/*/{n}/seed_{s}"))[-1] + "/best.pt"
models = [E.load_model(ck("PD_B_lean_win_d192_l6_f2_chirp_r160k_ln5", s), dev) for s in range(3)]
dd = lambda tag: f"data/mismatch/pathD_chirp_{tag}/hermite_distinct/processed_delay/geometry_split"
REF = {(g, it["traj"]): it["X"] for g, its in load_pool(dd("n0"), 18).items() for it in its}


def score(pr, edit):
    S = pr[0][1]["sp"].shape[0]; mae, rad = [], []
    for k in range(0, len(pr), 64):
        ch = pr[k:k + 64]
        Xt = np.stack([c[1]["X"] for c in ch]).copy(); Xd = np.stack([c[2]["X"] for c in ch]).copy()
        edit(ch, Xt, Xd, slice(F * S, (F + 1) * S))
        T = lambda a: t.tensor(a, device=dev)
        yt = T(np.stack([c[1]["y"] for c in ch])); yd = T(np.stack([c[2]["y"] for c in ch])); sp = T(np.stack([c[1]["sp"] for c in ch]))
        cen = sp[..., :2].mean(1, keepdim=True)
        mus = [predict(m, T(Xt), T(Xd), yd, sp, 10)[0] for m in models]
        for mu in mus:
            mae.append((mu - yt).norm(dim=-1).mean(1)); rad.append(((mu[..., :2] - cen).norm(dim=-1) - (yt[..., :2] - cen).norm(dim=-1)).mean(1))
    return t.cat(mae).mean().item(), t.cat(rad).mean().item()


p0 = pairs(load_pool(dd("n0"), 18), 6, 0)
print("(a) nominal copy, constant added to the delay spread [km] (training sd 0.049; 0 dB shifts the mean by +0.31)")
for d in (0.0, 0.05, 0.1, 0.2, 0.31):
    row = []
    for where in ("targets", "context", "both"):
        def edit(ch, Xt, Xd, sl, d=d, where=where):
            if where in ("targets", "both"): Xt[..., sl] += d
            if where in ("context", "both"): Xd[..., sl] += d
        m, r = score(p0, edit); row.append(f"{where} {m:6.2f} (radial {r:+6.2f})")
        if d == 0.0: break
    print(f"  +{d:.2f}: " + " | ".join(row), flush=True)
p4 = pairs(load_pool(dd("f4b"), 18), 6, 0)
print("(b) 0 dB copy, nominal delay spread restored in:")
for where in ("nothing", "targets", "context", "both"):
    def edit(ch, Xt, Xd, sl, where=where):
        if where in ("targets", "both"): Xt[..., sl] = np.stack([REF[(g, tg["traj"])][..., sl] for g, tg, _ in ch])
        if where in ("context", "both"): Xd[..., sl] = np.stack([REF[(g, dn["traj"])][..., sl] for g, _, dn in ch])
    m, r = score(p4, edit); print(f"  {where:8s} {m:6.2f} m (radial bias {r:+6.2f} m)", flush=True)
