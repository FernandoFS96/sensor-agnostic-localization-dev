"""Does the synthetic pilot's estimator transfer to the REAL data with no training? (23 Nov 2026, notes 13.29.)

The 160k pilot (pilot_geom.py --refine 1, est_fresh_ref1_160k.pt) learned sensor calibration on synthetic tasks
(training geometries, slant-range model with noise fitted on training data) and matches least squares there. Here
it reads the real records of the calibration windows: first-arrival ranges = X[..., :S] x 1000 m, peak ranges =
X[..., S:2S] x 1000 m (as physics_check_train.py). Scored on identical windows (the donor transits of
geo_eval.py / geo_window_diag.py, first n points; each donor window once):
  pilot first pass, pilot refined, the real model's geometry stage (--real), least squares (classical_lm.calibrate,
  peak ranges, the matched classical's solver).
Evaluation only, CPU. Usage: pilot_transfer.py --data-dir <split> --real ckpt [--pools val] [--ns 20,30,40,50]
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch as t
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, REPO)
import ctx_controls as C  # noqa: E402
from classical_lm import calibrate  # noqa: E402


# ---- the pilot's estimator (copied from pilot_geom.py, which trains at import) ---------------------------- #
def canon(P):
    o = P.mean(1); X = P - o[:, None]
    Cxx = (X[..., 0] ** 2).sum(1); Cyy = (X[..., 1] ** 2).sum(1); Cxy = (X[..., 0] * X[..., 1]).sum(1)
    th = 0.5 * t.atan2(2 * Cxy, Cxx - Cyy)
    u = t.stack([t.cos(th), t.sin(th)], -1)
    sgn = t.sign(((X[:, -1] - X[:, 0]) * u).sum(-1)); sgn[sgn == 0] = 1; u = u * sgn[:, None]
    R = t.stack([u, t.stack([-u[:, 1], u[:, 0]], -1)], -1)
    return o, R


class Est(nn.Module):
    def __init__(self, d, L, LX, nin=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(nin, d), nn.GELU(), nn.Linear(d, d))
        mk = lambda: nn.TransformerEncoderLayer(d, 6, 2 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(mk(), L); self.q = nn.Parameter(t.randn(1, 1, d) / math.sqrt(d))
        self.pool = nn.MultiheadAttention(d, 6, batch_first=True)
        self.xenc = nn.TransformerEncoder(mk(), LX)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 4))
        self.env = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))

    def forward(self, Xc, pk, fs):
        B, n, S = pk.shape
        f = t.cat([Xc[:, :, None].expand(B, n, S, 2), pk[..., None], fs[..., None]], -1)
        return self.tokens(f)

    def tokens(self, f):
        B, n, S, nin = f.shape
        h = self.inp(f.permute(0, 2, 1, 3).reshape(B * S, n, nin))
        h = self.enc(h)
        h = self.pool(self.q.expand(B * S, 1, -1), h, h, need_weights=False)[0].reshape(B, S, -1)
        h = self.xenc(h)
        o = self.head(h)
        return o[..., :2], o[..., 2:].clamp(-9, 3), self.env(h.mean(1))


def predict(model, P, pk, fs):
    o, R = canon(P)
    Xc = t.einsum("bni,bij->bnj", P - o[:, None], R) / 1000.0
    mu, ls, env = model(Xc, pk / 1000.0, fs / 1000.0)
    G = t.einsum("bsj,bij->bsi", mu * 1000.0, R) + o[:, None]
    return G, ls, env, o, R


def refine(ref, P, pk, fs, G, R):
    rel = P[:, :, None] - G[:, None]
    relc = t.einsum("bnsi,bij->bnsj", rel, R)
    dist = rel.norm(dim=-1)
    f = t.cat([relc / 1000.0, dist[..., None] / 1000.0, pk[..., None] / 1000.0, fs[..., None] / 1000.0,
               (pk - dist)[..., None] / 10.0], -1)
    dmu, ls, _ = ref.tokens(f)
    return G + t.einsum("bsj,bij->bsi", dmu * 10.0, R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True); ap.add_argument("--real", required=True, help="real model checkpoint")
    ap.add_argument("--pilot", default=os.path.join(REPO, "output/eval_paper/context_diag/pilot/est_fresh_ref1_160k.pt"))
    ap.add_argument("--pools", default="val"); ap.add_argument("--max-gids", type=int, default=200)
    ap.add_argument("--ns", default="20,30,40,50"); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--skip-ls", action="store_true", help="no least squares (same windows as an earlier run: same numbers)")
    A = ap.parse_args()
    t.set_num_threads(A.threads); dev = t.device("cpu")
    D = C.load(A.data_dir, A.pools.split(","), A.max_gids)
    own, _ = C.donors(D); keep = own >= 0
    don = np.unique(own[keep])                                         # each donor window once
    S = D["SP"].shape[1]
    X = D["X"][don].float(); Y = D["Y"][don][..., :2].float(); SP = D["SP"][don][..., :2].numpy()
    ck = t.load(A.pilot, map_location="cpu", weights_only=False); a = ck["args"]
    gd, gl, gx = (a.get(k) if isinstance(a, dict) else getattr(a, k) for k in ("d", "layers", "xlayers"))
    est = Est(gd, gl, gx); est.load_state_dict(ck["model"]); est.eval()
    ref = Est(gd, gl, gx, nin=6); ref.load_state_dict(ck["ref"]); ref.eval()
    b = C.E.load_model(A.real, dev); real, ym, ys = b["model"], b["ym"], b["ys"]
    print(f"[pilot_transfer {A.tag}] {A.pools}: {len(don)} donor windows, {len(set(np.asarray(D['gid'])[don].tolist()))} "
          f"deployments; pilot d {gd} x {gl} + {gx} layers, refine 1 pass; real stage {A.real.split('/')[-3]}", flush=True)
    s = lambda e: f"median {np.median(e):6.2f} mean {e.mean():7.2f} p90 {np.percentile(e, 90):7.2f}"
    for n in (int(v) for v in A.ns.split(",")):
        P = Y[:, :n]; pk = X[:, :n, S:2 * S] * 1000.0; fs = X[:, :n, :S] * 1000.0
        out = {k: np.empty((len(don), S, 2), np.float64) for k in ("first", "refined", "real")}
        t0 = time.time()
        with t.no_grad():
            for i in range(0, len(don), 256):
                sl = slice(i, i + 256)
                G1, _, _, _, R = predict(est, P[sl], pk[sl], fs[sl])
                out["first"][sl] = G1.numpy(); out["refined"][sl] = refine(ref, P[sl], pk[sl], fs[sl], G1, R).numpy()
                g, _ = real.estimate_geometry(X[sl, :n], (D["Y"][don][sl, :n] - ym) / ys)
                out["real"][sl] = g.numpy()
        t1 = time.time()
        if not A.skip_ls:
            _, _, Gls = calibrate(P.double().numpy(), pk.double().numpy())
            out["least squares"] = Gls
        print(f"  n={n} (learned {t1 - t0:.0f} s, least squares {time.time() - t1:.0f} s), sensor error [m]:", flush=True)
        for k, G in out.items():
            e = np.linalg.norm(G - SP, axis=-1)
            print(f"    {k:14s} {s(e)}   per-window mean: {s(e.mean(1))}", flush=True)


if __name__ == "__main__":
    main()
