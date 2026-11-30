"""Two-candidate test, geometry only (26 Nov 2026, user-approved; notes 26 Nov "two-candidate test"): standalone
estimators (pilot_geom.py checkpoints, single candidate or --mix K) on exactly the finals' transits and donors
(eval_calibration.py load_pool + pairs, eval seed 0, the donor's first n points, exact labels), through the model's own
code path (src.models.ctxreg.PilotGeometry). Per benchmark, n and estimator: sensor error median / mean / p90, the share
of transits with a failed sensor estimate (any sensor > 10 m) overall, on the straightest 20% of calibration tracks (Q1,
minor / major sd of the n points) and on the rest; the AUC of the largest predicted sd for those failures; for --mix
also the best candidate's (oracle) failure share, i.e. how often the right answer is among the candidates.
Usage: pilot_mix_eval.py --pilots label=ckpt [...] [--benches b3,b3e] [--ns 20,30,40] [--out <npz>]
"""
import argparse, os, sys
import numpy as np
import torch as t
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, REPO)
from eval_calibration import load_pool, pairs  # noqa: E402
from src.models.ctxreg import PilotGeometry  # noqa: E402

DATA = {"b3": "data/calib_10k/hermite_distinct/processed_delay/geometry_split",
        "b3e": "data/calib_env/hermite_distinct/processed_delay/geometry_split"}
ap = argparse.ArgumentParser()
ap.add_argument("--pilots", nargs="+", required=True, help="label=pilot_geom.py checkpoint")
ap.add_argument("--benches", default="b3,b3e"); ap.add_argument("--ns", default="20,30,40")
ap.add_argument("--batch", type=int, default=512); ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--out", default=None)
A = ap.parse_args(); t.set_num_threads(A.threads)
dev = t.device("cuda" if t.cuda.is_available() else "cpu")


def auc(score, lab):
    if lab.all() or not lab.any():
        return np.nan
    r = rankdata(score); n1 = lab.sum(); n0 = len(lab) - n1
    return (r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def load(path):
    ck = t.load(path, map_location="cpu", weights_only=False)
    a = ck["args"] if isinstance(ck["args"], dict) else vars(ck["args"])
    g = PilotGeometry(10, 1000.0, int(a["d"]), int(a["layers"]), int(a["xlayers"]), int(a["refine"]), int(a.get("mix", 1)))
    g.est.load_state_dict(ck["model"]); g.ref.load_state_dict(ck["ref"])
    return g.to(dev).eval()


SAVE = {}
print(f"[pilot_mix_eval] device {dev}; failed sensor estimate = error > 10 m; Q1 = straightest 20% of calibration tracks")
for bench in A.benches.split(","):
    PR = pairs(load_pool(os.path.join(REPO, DATA[bench]), 18), 6, 0)
    X = t.tensor(np.stack([dn["X"] for _, _, dn in PR])); Yd = np.stack([dn["y"][:, :2] for _, _, dn in PR]).astype(np.float64)
    SP = np.stack([tg["sp"][:, :2] for _, tg, _ in PR]).astype(np.float64); N = len(PR)
    print(f"\n=== {bench}: {N} transits, {len(set(g for g, _, _ in PR))} deployments")
    for n in (int(z) for z in A.ns.split(",")):
        P = Yd[:, :n]; c = P.mean(1, keepdims=True)
        w = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", P - c, P - c)); st = np.sqrt(np.maximum(w[:, 0], 0) / w[:, 1])
        q1 = st < np.percentile(st, 20)
        for spec in A.pilots:
            lbl, path = spec.split("=", 1); g = load(path)
            G, SD, GO = [], [], []
            with t.no_grad():
                for a in range(0, N, A.batch):
                    cx = X[a:a + A.batch, :n].to(dev)
                    prel = t.tensor(P[a:a + A.batch] - c[a:a + A.batch], dtype=t.float32, device=dev)
                    km = t.ones(cx.shape[:2], dtype=t.bool, device=dev)
                    pos, var, _ = g(cx, prel, km)
                    G.append(pos.cpu().numpy() * 1000.0 + c[a:a + A.batch]); SD.append(var.sqrt().cpu().numpy() * 1000.0)
                    if g.mix > 1:   # best candidate (oracle), last pass
                        Gk = g.passes[-1][0].cpu().numpy() + c[a:a + A.batch][:, :, None]
                        GO.append(np.linalg.norm(Gk - SP[a:a + A.batch][:, :, None], axis=-1).min(-1))
            e = np.linalg.norm(np.concatenate(G) - SP, axis=-1); sdm = np.linalg.norm(np.concatenate(SD), axis=-1).max(-1)
            f = e.max(-1) > 10
            line = (f"  n={n} {lbl:10s} sensor error median {np.median(e):5.2f} mean {e.mean():6.2f} p90 {np.percentile(e, 90):6.2f} m | "
                    f"failed transits {f.mean():6.2%} (Q1 {f[q1].mean():6.2%}, rest {f[~q1].mean():6.2%}) | sd-flag AUC {auc(sdm, f):.2f}")
            if GO:
                eo = np.concatenate(GO); fo = eo.max(-1) > 10
                line += f" | oracle failed {fo.mean():6.2%} (Q1 {fo[q1].mean():6.2%})"
            print(line, flush=True)
            SAVE[f"{bench}_n{n}_{lbl}_err"] = e.astype(np.float32); SAVE[f"{bench}_n{n}_{lbl}_sdmax"] = sdm.astype(np.float32)
            SAVE[f"{bench}_n{n}_q1"] = q1
if A.out:
    np.savez_compressed(A.out, **SAVE); print(f"saved {A.out}")
