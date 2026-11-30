"""Physics classical baseline on chirp B2 with lost sensors, on the model's exact protocol.

Same transits, donors and lost sensors as eval_calibration.py --n-ctx 10 --drop k (eval seeds
0,1,2, cap_traj 6, batch 64: the masks are drawn from the same generator, so every transit
loses the same sensors as in the model evaluation). The layout is pinned on B2, so the
sensor positions are given (as the model effectively knows them); the environment is not:
s = 1500 / c and dz = depth - receiver height are fitted by robust LM (Huber 3 m) from the
donor's first n points on the kept sensors, R = s * sqrt(h^2 + dz^2) (geo_classical_env.py).
Targets are trilaterated point by point on the kept sensors with the slant model.
Opt-in (20 Nov 2026): --self-donor (same-transit fallback: calibrate on the target's own first n points,
score the points after them) and --ctx-data-dir (drift test: the same donor read from a copy recorded
under a perturbed environment), both as in eval_calibration.py.
Opt-in (21 Nov 2026): --eiv (with --label-noise): errors-in-variables calibration, the calibration positions
as unknowns with a N(GPS reading, label_noise^2) prior, sensors fixed (classical_lm.calib_lm_eiv fix_G),
started from the least-squares environment; both are reported. --save-per-transit <file.npz>: per-transit
MAE of every variant (gid, traj, eval seed) for paired comparisons with eval_calibration.py --save-per-transit.
Opt-in (24 Nov 2026, notes 13.31): --box <prm.json> quantization-aware variants (quant_lik.py: the peak ranges are
matched-filter tap indices on a 4.99 m grid, so the error is uniform over one cell, not Gaussian; noise model
fitted on training data): box_loc = least-squares environment + box-likelihood localization (posterior mean on a
grid); box = environment by box-likelihood posterior mean from the calibration points + box localization; with
--eiv also eiv_box_loc (EIV environment + box localization) and eiv_box (box errors-in-variables: --box-iters
rounds of environment posterior given the calibration positions, then each calibration position's posterior
under the box likelihood and the N(GPS reading, label_noise^2) prior). --raw <hermite_distinct> prints the
environment errors. Workers: QL_PROCS environment variable.
Usage: classical_drop_b2.py --data-dir <chirp B2 geometry_split> [--drops 0 3 5 7] [--n-ctx 10]
"""
import argparse, os, sys, time
import numpy as np
import torch as t
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "eval"))
from eval_calibration import load_pool, pairs  # noqa: E402
from b3_classical import trilaterate  # noqa: E402
sys.path.insert(0, HERE)
from classical_lm import calib_lm_eiv  # noqa: E402
from quant_lik import Table, load_prm, box_localize, box_env  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True); ap.add_argument("--drops", type=int, nargs="+", default=[0, 3, 5, 7])
ap.add_argument("--n-ctx", type=int, default=10); ap.add_argument("--eval-seeds", default="0,1,2")
ap.add_argument("--cap-traj", type=int, default=6); ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--huber", type=float, default=3.0)
ap.add_argument("--self-donor", action="store_true"); ap.add_argument("--ctx-data-dir", default=None)
ap.add_argument("--label-noise", type=float, default=0.0, help="sd [m] per axis on the calibration labels, same draws as eval_calibration.py --label-noise")
ap.add_argument("--eiv", action="store_true", help="also the errors-in-variables calibration (needs --label-noise)")
ap.add_argument("--save-per-transit", default=None)
ap.add_argument("--box", default=None, help="quant_lik noise parameters (json): add the quantization-aware variants")
ap.add_argument("--box-iters", type=int, default=3); ap.add_argument("--raw", default=None)
ap.add_argument("--max-pairs", type=int, default=0, help="debug: only the first N transits per eval seed")
A = ap.parse_args(); HB = A.huber
EXTRAS = np.round(np.r_[np.arange(0.0, 3.0, 0.05), np.arange(3.0, 8.001, 0.25)], 3)
LIK = Table(load_prm(A.box), EXTRAS) if A.box else None
ENVS = {}
if A.raw:
    import glob, pickle
    for f in sorted(glob.glob(os.path.join(A.raw, "_manifest_*.pkl"))):
        ENVS.update(pickle.load(open(f, "rb"))["environments"])
if A.eiv and A.label_noise <= 0:
    raise SystemExit("--eiv needs --label-noise > 0")
SAVE = {"variant": [], "drop": [], "eval_seed": [], "gid": [], "traj": [], "mae": []}
BOXACC, BOXLAST = {}, [None]


def rho(e, d=HB):
    a = np.abs(e); return np.where(a <= d, 0.5 * e ** 2, d * (a - 0.5 * d))


def fit_env(Pc, Rc, G, W, iters=60):
    """Pc (M, n, 2), Rc (M, n, S), G (M, S, 2), W (M, S) 0/1 -> s, dz (M,). Three scale x two depth starts."""
    M = len(Pc); h2 = ((Pc[:, :, None] - G[:, None]) ** 2).sum(-1)                  # (M, n, S)
    Wm = np.broadcast_to(W[:, None, :], Rc.shape)
    best = None
    for s0 in (1500 / 1475, 1500 / 1505, 1500 / 1535):
        for dz0 in (40.0, 90.0):
            s, dz, lam = np.full(M, s0), np.full(M, dz0), np.full(M, 1e-2)

            def cost(s, dz):
                Dd = np.sqrt(h2 + dz[:, None, None] ** 2); e = s[:, None, None] * Dd - Rc
                return (Wm * rho(e)).sum((1, 2)), Dd, e
            f, Dd, e = cost(s, dz)
            for _ in range(iters):
                J = np.stack([Dd, s[:, None, None] * dz[:, None, None] / Dd], -1).reshape(M, -1, 2)
                ee = e.reshape(M, -1); w = Wm.reshape(M, -1) * np.minimum(1.0, HB / np.maximum(np.abs(ee), 1e-9))
                H = np.einsum("mr,mri,mrj->mij", w, J, J); g = np.einsum("mr,mri,mr->mi", w, J, ee)
                H = H + lam[:, None, None] * (np.diagonal(H, axis1=1, axis2=2)[:, :, None] * np.eye(2) + 1e-9 * np.eye(2))
                st = -np.linalg.solve(H, g[..., None])[..., 0]
                sn = np.clip(s + st[:, 0], 1500 / 1560, 1500 / 1450); dzn = np.clip(dz + st[:, 1], 0.0, 150.0)
                fn, Dn, en = cost(sn, dzn); b = fn < f
                s = np.where(b, sn, s); dz = np.where(b, dzn, dz); f = np.where(b, fn, f)
                Dd = np.where(b[:, None, None], Dn, Dd); e = np.where(b[:, None, None], en, e)
                lam = np.where(b, lam * 0.3, lam * 10.0).clip(1e-7, 1e7)
            if best is None:
                best = [s, dz, f]
            else:
                k = f < best[2]; best = [np.where(k, s, best[0]), np.where(k, dz, best[1]), np.where(k, f, best[2])]
    return best[0], best[1]


def localize(G, W, R, s, dz, iters=40):
    """G (M, S, 2), W (M, S), R (M, P, S), s/dz (M,) -> estimates (M, P, 2)."""
    M, P, S = R.shape
    Gm = np.repeat(G[:, None], P, 1).reshape(M * P, S, 2); Wm = np.repeat(W[:, None], P, 1).reshape(M * P, S)
    Rm = R.reshape(M * P, S); sm = np.repeat(s, P); dzm = np.repeat(dz, P)
    hr = np.sqrt(np.maximum((R / s[:, None, None]) ** 2 - dz[:, None, None] ** 2, 1.0))
    lin = np.concatenate([trilaterate(G[i][W[i] > 0], hr[i][:, W[i] > 0]) for i in range(M)])
    cen = (Gm * Wm[..., None]).sum(1) / Wm.sum(1, keepdims=True)
    best, bf = None, None
    for x0 in (lin, cen):
        x = x0.copy(); lam = np.full(len(x), 1e-2)

        def cost(x):
            df = x[:, None] - Gm; Dd = np.sqrt((df ** 2).sum(-1) + dzm[:, None] ** 2) + 1e-9
            e = sm[:, None] * Dd - Rm
            return (Wm * rho(e)).sum(1), df, Dd, e
        f, df, Dd, e = cost(x)
        for _ in range(iters):
            J = sm[:, None, None] * df / Dd[..., None]
            w = Wm * np.minimum(1.0, HB / np.maximum(np.abs(e), 1e-9))
            H = np.einsum("mk,mki,mkj->mij", w, J, J); g = np.einsum("mk,mki,mk->mi", w, J, e)
            H = H + lam[:, None, None] * (np.trace(H, axis1=1, axis2=2)[:, None, None] / 2 * np.eye(2) + 1e-6 * np.eye(2))
            xn = x - np.linalg.solve(H, g[..., None])[..., 0]
            fn, dfn, Dn, en = cost(xn); b = fn < f
            x = np.where(b[:, None], xn, x); f = np.where(b, fn, f); df = np.where(b[:, None, None], dfn, df)
            Dd = np.where(b[:, None], Dn, Dd); e = np.where(b[:, None], en, e)
            lam = np.where(b, lam * 0.3, lam * 10.0).clip(1e-6, 1e6)
        if best is None:
            best, bf = x, f
        else:
            k = f < bf; best = np.where(k[:, None], x, best); bf = np.where(k, f, bf)
    return best.reshape(M, P, 2)


t0 = time.time()
by_gid = load_pool(A.data_dir, max(15, A.cap_traj * 3))
ctx_pool = load_pool(A.ctx_data_dir, max(15, A.cap_traj * 3)) if A.ctx_data_dir else None
print(f"[classical_drop_b2] {A.data_dir}: {len(by_gid)} deployments, {A.n_ctx} calibration points, Huber {HB} m, label noise {A.label_noise} m", flush=True)
for drop in A.drops:
    res = []
    for es in (int(z) for z in A.eval_seeds.split(",")):
        pr = pairs(by_gid, A.cap_traj, es, self_donor=A.self_donor)
        if A.max_pairs:
            pr = pr[:A.max_pairs]
        if ctx_pool is not None:
            pr = [(g, tg, next(it for it in ctx_pool[g] if it["traj"] == dn["traj"] and it["th"] == dn["th"])) for g, tg, dn in pr]
            assert all(np.allclose(dn["y"][:, :2], next(it for it in by_gid[g] if it["traj"] == dn["traj"])["y"][:, :2], atol=1e-3) for g, _, dn in pr)
        Wall, NZ, errs, late = [], [], [], []
        for k in range(0, len(pr), A.batch):
            chunk = pr[k:k + A.batch]
            gen = t.Generator().manual_seed(1000 * es + k)                 # eval_calibration's draw (pos_err 0)
            S = chunk[0][1]["sp"].shape[0]
            keep = (t.rand(len(chunk), S, generator=gen).argsort(1) >= drop).numpy() if drop > 0 else np.ones((len(chunk), S), bool)
            Wall.append(keep.astype(np.float64))
            NZ.append(np.random.default_rng([es, 7777, k]).normal(0.0, A.label_noise, (len(chunk), A.n_ctx, 2)) if A.label_noise > 0 else np.zeros((len(chunk), A.n_ctx, 2)))
        W = np.concatenate(Wall)
        G = np.stack([c[1]["sp"][:, :2] for c in pr]).astype(np.float64)
        X = np.stack([c[1]["X"] for c in pr]).astype(np.float64); Y = np.stack([c[1]["y"][:, :2] for c in pr]).astype(np.float64)
        Xd = np.stack([c[2]["X"] for c in pr]).astype(np.float64); Yd = np.stack([c[2]["y"][:, :2] for c in pr]).astype(np.float64)
        R = X[..., S:2 * S] * 1000; Rd = Xd[:, :A.n_ctx, S:2 * S] * 1000
        Pobs = Yd[:, :A.n_ctx] + np.concatenate(NZ)
        s, dz = fit_env(Pobs, Rd, G, W)
        xl = localize(G, W, R, s, dz); e = np.linalg.norm(xl - Y, axis=-1)  # (M, P)
        res.append((e.mean(), e[:, 10:].mean(), np.median(e), e[:, A.n_ctx:].mean()))
        print(f"  drop {drop}  eval seed {es}: {len(pr)} transits  MAE {e.mean():7.2f}  late40 {e[:, 10:].mean():7.2f}  "
              f"median point {np.median(e):5.2f}" + (f"  after-ctx {e[:, A.n_ctx:].mean():7.2f}" if A.self_donor else "")
              + f"  ({time.time() - t0:.0f} s)", flush=True)
        var = [("ls", e)]
        if A.eiv:
            se, dze = s.copy(), dz.copy()
            for a in range(0, len(pr), 1000):
                sl = slice(a, min(a + 1000, len(pr)))
                r = calib_lm_eiv(Pobs[sl], Rd[sl], s[sl].copy(), dz[sl].copy(), G[sl], A.label_noise, fix_G=True, W=W[sl], d=HB)
                se[sl], dze[sl] = r[0], r[1]
                if A.box:
                    Qe = r[3] if a == 0 else np.concatenate([Qe, r[3]])
            xe = localize(G, W, R, se, dze); ee = np.linalg.norm(xe - Y, axis=-1)
            var.append(("eiv", ee))
            print(f"  drop {drop}  eval seed {es}: EIV MAE {ee.mean():7.2f}  late40 {ee[:, 10:].mean():7.2f}  median point "
                  f"{np.median(ee):5.2f}  ({time.time() - t0:.0f} s)", flush=True)
            res[-1] = res[-1] + (ee.mean(), ee[:, 10:].mean(), np.median(ee))
        if A.box:
            M_, P_, _ = R.shape; n_ = Rd.shape[1]
            s_t = np.array([1500.0 / ENVS[int(c[0])]["c"] for c in pr]) if ENVS else None
            dz_t = np.array([ENVS[int(c[0])]["h0"] - ENVS[int(c[0])]["hr0"] for c in pr]) if ENVS else None

            def bx(s_, dz_, x0):
                xb, _ = box_localize(np.repeat(G[:, None], P_, 1).reshape(-1, S, 2), np.repeat(W[:, None], P_, 1).reshape(-1, S),
                                     R.reshape(-1, S), np.repeat(s_, P_), np.repeat(dz_, P_), x0.reshape(-1, 2), LIK)
                return np.linalg.norm(xb.reshape(M_, P_, 2) - Y, axis=-1)

            def show(vn, ev_, s_=None, dz_=None):
                envs = (f"  c error median {np.median(np.abs(1500 / s_ - 1500 / s_t)):5.2f} m/s, dz error median "
                        f"{np.median(np.abs(dz_ - dz_t)):5.2f} m") if (ENVS and s_ is not None) else ""
                print(f"  drop {drop}  eval seed {es}: {vn:12s} MAE {ev_.mean():7.2f}  late40 {ev_[:, 10:].mean():7.2f}  median point "
                      f"{np.median(ev_):5.2f}{envs}  ({time.time() - t0:.0f} s)", flush=True)
                BOXACC.setdefault((drop, vn), []).append((ev_.mean(), ev_[:, 10:].mean(), np.median(ev_)))
                BOXLAST[0] = ev_
            if ENVS:
                show("ls (env)", e, s, dz)
            show("box_loc", bx(s, dz, xl), s, dz); var.append(("box_loc", BOXLAST[0]))
            cb, dzb, _, _ = box_env(Pobs, Rd, G, W, 1500 / s, dz, LIK); sb = 1500 / cb
            show("box", bx(sb, dzb, localize(G, W, R, sb, dzb)), sb, dzb); var.append(("box", BOXLAST[0]))
            if A.eiv:
                if ENVS:
                    show("eiv (env)", ee, se, dze)
                show("eiv_box_loc", bx(se, dze, xe), se, dze); var.append(("eiv_box_loc", BOXLAST[0]))
                Q, cq, dq = Qe.copy(), 1500 / se, dze.copy(); sq = se
                for _ in range(A.box_iters):   # calibration positions | environment, then environment | positions
                    Q, vQ = box_localize(np.repeat(G[:, None], n_, 1).reshape(-1, S, 2), np.repeat(W[:, None], n_, 1).reshape(-1, S),
                                         Rd.reshape(-1, S), np.repeat(sq, n_), np.repeat(dq, n_), Q.reshape(-1, 2), LIK,
                                         prior=(Pobs.reshape(-1, 2), np.full(M_ * n_, A.label_noise)))
                    Q = Q.reshape(M_, n_, 2); vQ = vQ.reshape(M_, n_)
                    kq = LIK.nearest(np.clip(sq[:, None] * np.sqrt(vQ / 2), 0.0, EXTRAS[-1]))       # (M, n) per calibration point
                    cq, dq, _, _ = box_env(Q, Rd, G, W, cq, dq, LIK, k=np.repeat(kq[:, :, None], S, 2)); sq = 1500 / cq
                show("eiv_box", bx(sq, dq, localize(G, W, R, sq, dq)), sq, dq); var.append(("eiv_box", BOXLAST[0]))
        for vn, ev_ in var:
            SAVE["variant"] += [vn] * len(pr); SAVE["drop"] += [drop] * len(pr); SAVE["eval_seed"] += [es] * len(pr)
            SAVE["gid"] += [int(c[0]) for c in pr]; SAVE["traj"] += [int(c[1]["traj"]) for c in pr]; SAVE["mae"] += ev_.mean(1).tolist()
    for (dr, vn), v in BOXACC.items():
        if dr == drop:
            v = np.array(v).mean(0); print(f"  == drop {drop} {vn:12s}: MAE {v[0]:.2f}  late40 {v[1]:.2f}  median point {v[2]:.2f}", flush=True)
    r = np.array(res).mean(0)
    print(f"  == drop {drop}: MAE {r[0]:.2f}  late40 {r[1]:.2f}  median point {r[2]:.2f}"
          + (f"  after-ctx {r[3]:.2f}" if A.self_donor else "")
          + (f"  | EIV MAE {r[4]:.2f}  late40 {r[5]:.2f}  median point {r[6]:.2f}" if A.eiv else ""), flush=True)
if A.save_per_transit:
    np.savez_compressed(A.save_per_transit, **{k: np.array(v) for k, v in SAVE.items()}); print("saved", A.save_per_transit, flush=True)
