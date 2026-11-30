"""Mismatch diagnostic (25 Nov 2026, notes 13.32): is the learned chirp model's low-SNR failure caused by the delay-spread
feature? On a mismatch copy, replace feature 3 (delay spread, columns 3S..4S) of targets and donors by the nominal copy's
values for the same transits (identical paths, layouts and environments), keep everything else, and re-score.
Usage: mismatch_spread_swap.py --tags f4a f4b f1b --features 3"""
import argparse, os, sys
import numpy as np, torch as t
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "eval"))
import eval_suite as E  # noqa: E402
from eval_calibration import load_pool, pairs, predict  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--tags", nargs="+", default=["f4a", "f4b", "f1b"])
ap.add_argument("--features", type=int, nargs="+", default=[3]); ap.add_argument("--batch", type=int, default=64)
A = ap.parse_args(); dev = t.device("cuda")
ck = lambda n, s: sorted(__import__("glob").glob(f"output/hydra/training/*/{n}/seed_{s}"))[-1] + "/best.pt"
models = [E.load_model(ck("PD_B_lean_win_d192_l6_f2_chirp_r160k_ln5", s), dev) for s in range(3)]
dd = lambda tag: f"data/mismatch/pathD_chirp_{tag}/hermite_distinct/processed_delay/geometry_split"
ref = load_pool(dd("n0"), 18); RX = {(g, it["traj"]): it["X"] for g, its in ref.items() for it in its}
for tag in A.tags:
    by = load_pool(dd(tag), 18); pr = pairs(by, 6, 0); S = pr[0][1]["sp"].shape[0]
    out = {"as is": [], "nominal " + "+".join(map(str, A.features)): []}
    for k in range(0, len(pr), A.batch):
        ch = pr[k:k + A.batch]
        for mode in out:
            Xt = np.stack([c[1]["X"] for c in ch]); Xd = np.stack([c[2]["X"] for c in ch])
            if mode != "as is":
                for f in A.features:
                    Xt[..., f * S:(f + 1) * S] = np.stack([RX[(g, tg["traj"])][..., f * S:(f + 1) * S] for g, tg, _ in ch])
                    Xd[..., f * S:(f + 1) * S] = np.stack([RX[(g, dn["traj"])][..., f * S:(f + 1) * S] for g, _, dn in ch])
            T = lambda a: t.tensor(a, device=dev)
            yt = T(np.stack([c[1]["y"] for c in ch])); yd = T(np.stack([c[2]["y"] for c in ch])); sp = T(np.stack([c[1]["sp"] for c in ch]))
            e = [(predict(m, T(Xt), T(Xd), yd, sp, 10)[0] - yt).norm(dim=-1).mean(1) for m in models]
            out[mode] += t.stack(e).mean(0).tolist()
    print(f"  {tag}: " + " | ".join(f"{m} {np.mean(v):.2f} m" for m, v in out.items()), flush=True)
