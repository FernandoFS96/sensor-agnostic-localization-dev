"""Synthetic calibration pilot (19 November 2026, notes 13.19): can a network learn sensor calibration
to least-squares precision if it sees enough tasks?

Training tasks are generated on the fly on the GPU (nothing stored): a real TRAINING geometry (layout +
transit, B3 or B3-env, pilot_geom_pool.py), n consecutive points from a random start (n ~ U{10..50}),
an environment from the B2 prior, and peak / first-arrival ranges from the slant-range model with the
training-data noise (pilot_tasks.ranges). --pool N fixes the training set to N tasks (reused); --pool 0
draws fresh tasks every step (steps x batch distinct tasks). Same steps and batch in every regime.

Estimator (pure learning, no solver): canonical frame from the calibration points only (centroid,
principal axis, direction of travel; km), per-sensor transformer over the n (point, ranges) tokens,
attention pooling, a cross-sensor transformer (shared environment), Gaussian head per sensor and an
auxiliary environment head. Scored on the fixed test tasks of pilot_tasks.py against least squares.
--label-noise sd (20 Nov 2026, opt-in): GPS-like noise N(0, sd) per axis on the calibration positions the
estimator sees (ranges from the true positions), in training and on the matching noisy test sets
(pilot_tasks.py --label-noise); --test-noise adds noisy test sets; --eval-only scores a saved estimator.
--refine K (20 Nov 2026, opt-in, notes 13.27): coarse-to-fine, no physics: after the first estimate G1, a second
network (shared over the K passes) sees every calibration point relative to the current estimate of each sensor
(offset in the canonical frame, horizontal distance, the two measured ranges, range minus distance) and predicts a
correction; every pass is supervised (Gaussian NLL), the input estimate is detached.
--outliers <npz> (23 Nov 2026, opt-in, fresh tasks only, notes 13.29): the outliers of the real TRAINING records
(first_outlier_check.py): per record, an outlier with the measured rate for its horizontal range, its value drawn
from the training outliers (a negative value is a missing-detection code, about -250 m, used as is; otherwise the
residual is added to the model range). Applies to both first-arrival and peak ranges and replaces the U(-60, 60) m
peak outliers. --init <ckpt> starts from a saved estimator (fine-tuning), with the same warm-up and cosine schedule.
--mix K (26 Nov 2026, opt-in, notes 26 Nov "two-candidate test"; default 1 = the single Gaussian above): K candidate
positions per sensor with mixture weights. On a nearly straight calibration track a sensor and its mirror image across
the track line fit the ranges almost equally well; a single Gaussian head averages them onto the line. The first network
outputs K means, log sds and weight logits per sensor; each refinement pass refines every candidate separately (shared
network, detached input) and adds its own logit to the detached input log-weights; every pass is supervised with the
mixture NLL. Read-out: the highest-weight candidate (MAP); its sd for the localizer is the mixture's second moment about
it (large when the candidates disagree). With --init of a single-candidate checkpoint, candidate 0 starts as the old head
and candidate 1 as its mirror image across the canonical x axis (the calibration points' principal axis), weights equal.
Usage: pilot_geom.py --pool 0|100000|1000000 [--steps 40000] [--tag name] [--label-noise 2] [--refine 1]
       [--outliers f.npz] [--init est.pt]
"""
import argparse, math, os, time
import numpy as np
import torch as t
import torch.nn as nn

OUT = os.environ.get("PILOT_OUT", "output/eval_paper/context_diag/pilot")   # override for smoke tests
ap = argparse.ArgumentParser()
ap.add_argument("--pool", type=int, default=0); ap.add_argument("--steps", type=int, default=40000)
ap.add_argument("--batch", type=int, default=256); ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--d", type=int, default=192); ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--xlayers", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--eval-every", type=int, default=10000); ap.add_argument("--tag", default=None)
ap.add_argument("--log-every", type=int, default=1000)
ap.add_argument("--label-noise", type=float, default=0.0, help="sd (m per axis) of the noise on the calibration positions")
ap.add_argument("--test-noise", type=float, nargs="*", default=None, help="noisy test sets to score (default: the training noise)")
ap.add_argument("--eval-only", default=None, help="score this saved estimator and exit")
ap.add_argument("--refine", type=int, default=0, help="coarse-to-fine refinement passes (0: off)")
ap.add_argument("--outliers", default=None, help="npz of real training outliers (first_outlier_check.py --save)")
ap.add_argument("--init", default=None, help="start from this saved estimator (model and refinement weights)")
ap.add_argument("--amp", action="store_true", help="fp16 autocast for the transformer layers only (input layer and head stay fp32)")
ap.add_argument("--mix", type=int, default=1, help="candidate positions per sensor (1: single Gaussian, the default)")
ap.add_argument("--tf32", action="store_true", help="TF32 matmuls (input rounding about 0.14 m sd at 700 m, far below the 1.85 m range noise)")
A = ap.parse_args()
t.backends.cuda.matmul.allow_tf32 = A.tf32; t.backends.cudnn.allow_tf32 = A.tf32
tag = A.tag or ((f"fresh" if A.pool == 0 else f"pool{A.pool}") + (f"_ln{A.label_noise:g}" if A.label_noise > 0 else "")
              + (f"_ref{A.refine}" if A.refine > 0 else ""))
if A.test_noise is None:
    A.test_noise = [A.label_noise] if A.label_noise > 0 else []
dev = t.device("cuda"); t.manual_seed(A.seed); np.random.seed(A.seed)
Z = np.load(os.path.join(OUT, "geom_pool.npz"))
PP = t.tensor(Z["train_P"], device=dev); GG = t.tensor(Z["train_G"], device=dev)    # (Ng, 50, 2), (Ng, 10, 2)
NG, PPT, S = PP.shape[0], PP.shape[1], GG.shape[1]
gen = t.Generator(device=dev); gen.manual_seed(A.seed)


def U(shape, lo, hi, g=gen):
    return lo + (hi - lo) * t.rand(shape, generator=g, device=dev)


OUTL = None
if A.outliers:
    if A.pool > 0:
        raise SystemExit("--outliers needs fresh tasks (--pool 0)")
    _z = np.load(A.outliers)
    OUTL = {k: t.tensor(_z[k], dtype=t.float32, device=dev) for k in
            ("bins", "first_rate_by_bin", "first_value", "first_resid", "peak_rate_by_bin", "peak_value", "peak_resid")}


def add_outliers(rec, clean, h, kind):
    """Real-data outliers (--outliers) on the records rec (B, n, S); clean = the model range without noise."""
    b = t.bucketize(h, OUTL["bins"][1:-1], right=True)                         # [a, b) bins as np.digitize
    m = t.rand(rec.shape, generator=gen, device=dev) < OUTL[f"{kind}_rate_by_bin"][b]
    k = t.randint(0, OUTL[f"{kind}_value"].numel(), rec.shape, generator=gen, device=dev)
    v = OUTL[f"{kind}_value"][k]
    return t.where(m, t.where(v < 0, v, clean + OUTL[f"{kind}_resid"][k]), rec)


if A.pool > 0:   # a fixed training set of A.pool tasks: geometry, window start, environment, noise
    g0 = t.Generator(device=dev); g0.manual_seed(1000 + A.seed)
    T_geo = t.randint(0, NG, (A.pool,), generator=g0, device=dev); T_u = U((A.pool,), 0, 1, g0)
    T_c = U((A.pool,), 1470, 1540, g0); T_dz = U((A.pool,), 30, 120, g0) - U((A.pool,), 1, 5, g0)
    NB = min(A.pool, 100000)
    bank = t.empty((NB, PPT, S, 2), dtype=t.float16, device=dev)
    for a in range(0, NB, 10000):
        b = min(a + 10000, NB); z = t.randn((b - a, PPT, S, 2), generator=g0, device=dev)
        z[..., 0] *= 1.85; z[..., 1] *= 3.5
        out = t.rand((b - a, PPT, S), generator=g0, device=dev) < 2e-4
        z[..., 0] += out * U((b - a, PPT, S), -60, 60, g0)
        bank[a:b] = z.half()


def batch(B, n, test=None):
    """-> pts (B, n, 2) m, peak/first (B, n, S) m, sensors (B, S, 2) m, s, dz (B,)."""
    if test is not None:
        P, G, pk, fs, s, dz = test
        return P[:, :n], pk[:, :n], fs[:, :n], G, s, dz
    if A.pool > 0:
        k = t.randint(0, A.pool, (B,), generator=gen, device=dev)
        geo, u, c, dz = T_geo[k], T_u[k], T_c[k], T_dz[k]; noise_id = k % NB
    else:
        geo = t.randint(0, NG, (B,), generator=gen, device=dev); u = U((B,), 0, 1)
        c = U((B,), 1470, 1540); dz = U((B,), 30, 120) - U((B,), 1, 5)
    st = (u * (PPT - n + 1)).floor().long().clamp(max=PPT - n)
    ar = st[:, None] + t.arange(n, device=dev)[None]
    P = PP[geo[:, None], ar]; G = GG[geo]; s = 1500.0 / c
    h = (P[:, :, None] - G[:, None]).norm(dim=-1)
    sl = s[:, None, None] * t.sqrt(h ** 2 + dz[:, None, None] ** 2)
    if A.pool > 0:
        z = bank[noise_id[:, None], ar].float()                               # (B, n, S, 2)
    else:
        z = t.randn((B, n, S, 2), generator=gen, device=dev); z[..., 0] *= 1.85; z[..., 1] *= 3.5
        if OUTL is None:
            out = t.rand((B, n, S), generator=gen, device=dev) < 2e-4
            z[..., 0] += out * U((B, n, S), -60, 60)
    pk, fs = sl + z[..., 0], sl - 6.6 + z[..., 1]
    if OUTL is not None:
        pk = add_outliers(pk, sl, h, "peak"); fs = add_outliers(fs, sl - 6.6, h, "first")
    if A.label_noise > 0:                                                       # the estimator sees noisy positions
        P = P + A.label_noise * t.randn(P.shape, generator=gen, device=dev)
    return P, pk, fs, G, s, dz


def canon(P):
    """Frame from the calibration points only: origin at their centroid, x along the principal axis
    in the direction of travel. Returns (origin (B, 2), rotation (B, 2, 2)); x_c = (x - o) @ R."""
    o = P.mean(1); X = P - o[:, None]
    Cxx = (X[..., 0] ** 2).sum(1); Cyy = (X[..., 1] ** 2).sum(1); Cxy = (X[..., 0] * X[..., 1]).sum(1)
    th = 0.5 * t.atan2(2 * Cxy, Cxx - Cyy)                                     # principal axis, closed form
    u = t.stack([t.cos(th), t.sin(th)], -1)                                    # (B, 2); batched SVD is slow beyond 32 rows
    sgn = t.sign(((X[:, -1] - X[:, 0]) * u).sum(-1)); sgn[sgn == 0] = 1; u = u * sgn[:, None]
    R = t.stack([u, t.stack([-u[:, 1], u[:, 0]], -1)], -1)                        # columns u, perp(u)
    return o, R


class Est(nn.Module):
    def __init__(self, d, L, LX, nin=4, nout=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(nin, d), nn.GELU(), nn.Linear(d, d))
        mk = lambda: nn.TransformerEncoderLayer(d, 6, 2 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(mk(), L); self.q = nn.Parameter(t.randn(1, 1, d) / math.sqrt(d))
        self.pool = nn.MultiheadAttention(d, 6, batch_first=True)
        self.xenc = nn.TransformerEncoder(mk(), LX)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, nout))
        self.env = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))

    def forward(self, Xc, pk, fs):            # Xc (B, n, 2) km, pk / fs (B, n, S) km
        B, n, _ = Xc.shape
        f = t.cat([Xc[:, :, None].expand(B, n, S, 2), pk[..., None], fs[..., None]], -1)   # (B, n, S, 4)
        return self.tokens(f)

    def tokens(self, f):                      # f (B, n, S, nin) -> per-sensor (mu 2, log sd 2), environment (2)
        o, env = self.raw(f)
        return o[..., :2], o[..., 2:4].clamp(-9, 3), env

    def raw(self, f):                         # f (B, n, S, nin) -> head output (B, S, nout), environment (2)
        B, n, _, nin = f.shape
        h = self.inp(f.permute(0, 2, 1, 3).reshape(B * S, n, nin))
        with t.autocast("cuda", dtype=t.float16, enabled=A.amp):
            h = self.enc(h)
            h = self.pool(self.q.expand(B * S, 1, -1), h, h, need_weights=False)[0].reshape(B, S, -1)
            h = self.xenc(h)
        h = h.float()
        return self.head(h), self.env(h.mean(1))


def predict(model, P, pk, fs):
    o, R = canon(P)
    Xc = t.einsum("bni,bij->bnj", P - o[:, None], R) / 1000.0
    mu, ls, env = model(Xc, pk / 1000.0, fs / 1000.0)
    G = t.einsum("bsj,bij->bsi", mu * 1000.0, R) + o[:, None]                 # back to metres
    return G, ls, env, o, R


def refine_passes(ref, P, pk, fs, G, R, K):
    """Coarse-to-fine: K passes of the refinement network from the estimate G (metres). Each pass sees, per
    sensor, every calibration point relative to the current estimate (canonical-frame offset in km, horizontal
    distance in km, the two ranges in km, range minus distance in units of 10 m) and outputs a correction in
    units of 10 m (canonical frame) and a log-sd. Returns a list of (G_k, ls_k)."""
    out = []
    for _ in range(K):
        G = G.detach()
        rel = P[:, :, None] - G[:, None]                                        # (B, n, S, 2) m
        relc = t.einsum("bnsi,bij->bnsj", rel, R)
        dist = rel.norm(dim=-1)
        f = t.cat([relc / 1000.0, dist[..., None] / 1000.0, pk[..., None] / 1000.0, fs[..., None] / 1000.0,
                   (pk - dist)[..., None] / 10.0], -1)
        dmu, ls, _ = ref.tokens(f)
        G = G + t.einsum("bsj,bij->bsi", dmu * 10.0, R)
        out.append((G, ls))
    return out


K = A.mix


def predict_mix(model, P, pk, fs):
    """--mix K: -> candidates G (B, S, K, 2) m, log sd (B, S, K, 2) canonical, log weights (B, S, K), env, o, R."""
    o, R = canon(P)
    B, n, _ = P.shape
    Xc = t.einsum("bni,bij->bnj", P - o[:, None], R) / 1000.0
    f = t.cat([Xc[:, :, None].expand(B, n, S, 2), (pk / 1000.0)[..., None], (fs / 1000.0)[..., None]], -1)
    out, env = model.raw(f)
    mu = out[..., :2 * K].reshape(B, S, K, 2); ls = out[..., 2 * K:4 * K].reshape(B, S, K, 2).clamp(-9, 3)
    G = t.einsum("bskj,bij->bski", mu * 1000.0, R) + o[:, None, None]
    return G, ls, t.log_softmax(out[..., 4 * K:5 * K], -1), env, o, R


def refine_mix(ref, P, pk, fs, G, logp, R, passes):
    """--mix K: refinement passes, every candidate separately (shared network, detached input; the features of
    refine_passes); each pass adds its logit to the detached input log-weights. Returns a list of (G, ls, logp)."""
    out = []
    B, n, _ = P.shape
    Pf, pkf, fsf, Rf = (x.repeat_interleave(K, 0) for x in (P, pk, fs, R))        # row b * K + k
    for _ in range(passes):
        G = G.detach()
        Gf = G.permute(0, 2, 1, 3).reshape(B * K, S, 2)
        rel = Pf[:, :, None] - Gf[:, None]
        relc = t.einsum("bnsi,bij->bnsj", rel, Rf)
        dist = rel.norm(dim=-1)
        f = t.cat([relc / 1000.0, dist[..., None] / 1000.0, pkf[..., None] / 1000.0, fsf[..., None] / 1000.0,
                   (pkf - dist)[..., None] / 10.0], -1)
        o2 = ref.raw(f)[0].reshape(B, K, S, 5).permute(0, 2, 1, 3)              # (B, S, K, 5)
        G = G + t.einsum("bskj,bij->bski", o2[..., :2] * 10.0, R)
        logp = t.log_softmax(logp.detach() + o2[..., 4], -1)
        out.append((G, o2[..., 2:4].clamp(-9, 3), logp))
    return out


def mix_nll(G, ls, logp, tgt, o, R):
    """Mixture NLL per sensor in the canonical frame (km), mean over sensors and batch; tgt (B, S, 2) canonical km."""
    mu = t.einsum("bski,bij->bskj", G - o[:, None, None], R) / 1000.0
    sd = t.exp(ls) + 1e-4
    ll = (-0.5 * ((mu - tgt[:, :, None]) / sd) ** 2 - t.log(sd)).sum(-1)
    return -t.logsumexp(logp + ll, -1).mean()


def map_pick(G, logp):
    """Highest-weight candidate per sensor: (B, S, 2)."""
    return G.gather(2, logp.argmax(-1)[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)


def expand_head(sd, kind):
    """A single-candidate state dict -> --mix K: candidate k copies the old mean / log-sd rows (odd k: the mean's
    canonical y mirrored), zero weight logits; refinement network: the old rows and a zero logit row."""
    W, b = sd["head.3.weight"], sd["head.3.bias"]
    nout = 5 * K if kind == "est" else 5
    W2 = t.zeros((nout, W.shape[1]), dtype=W.dtype, device=W.device); b2 = t.zeros(nout, dtype=b.dtype, device=b.device)
    if kind == "est":
        for k in range(K):
            sg = -1.0 if k % 2 else 1.0
            W2[2 * k] = W[0]; b2[2 * k] = b[0]; W2[2 * k + 1] = sg * W[1]; b2[2 * k + 1] = sg * b[1]
            W2[2 * K + 2 * k:2 * K + 2 * k + 2] = W[2:4]; b2[2 * K + 2 * k:2 * K + 2 * k + 2] = b[2:4]
    else:
        W2[:4] = W; b2[:4] = b
    sd = dict(sd); sd["head.3.weight"], sd["head.3.bias"] = W2, b2
    return sd


model = Est(A.d, A.layers, A.xlayers, nout=5 * K if K > 1 else 4).to(dev)
ref = Est(A.d, A.layers, A.xlayers, nin=6, nout=5 if K > 1 else 4).to(dev) if A.refine > 0 else None
if A.init:
    _ck = t.load(A.init, map_location=dev, weights_only=False)
    _sm, _sr = _ck["model"], _ck["ref"]
    if K > 1 and _sm["head.3.weight"].shape[0] == 4:
        _sm = expand_head(_sm, "est"); _sr = expand_head(_sr, "ref") if _sr is not None else None
        print(f"[pilot_geom] --mix {K}: single-candidate heads of {A.init} expanded (candidate 1 = mirror image)", flush=True)
    model.load_state_dict(_sm)
    if ref is not None:
        ref.load_state_dict(_sr)
    print(f"[pilot_geom] initialized from {A.init}", flush=True)
if OUTL is not None:   # self-check of the generated outliers against the measured rates (about 0.10% / 0.02%)
    with t.no_grad():
        _P, _pk, _fs, _G, _s, _dz = batch(4096, 40)
        _cl = _s[:, None, None] * t.sqrt((_P[:, :, None] - _G[:, None]).norm(dim=-1) ** 2 + _dz[:, None, None] ** 2)
    print(f"[pilot_geom] --outliers {A.outliers}: generated first-arrival |r| > 20 m {((_fs - _cl + 6.6).abs() > 20).float().mean():.3%} "
          f"(missing-detection codes {(_fs < 0).float().mean():.3%}), peak {((_pk - _cl).abs() > 20).float().mean():.3%}", flush=True)
opt = t.optim.AdamW(list(model.parameters()) + (list(ref.parameters()) if ref is not None else []), lr=A.lr, weight_decay=0.01)
scaler = t.amp.GradScaler("cuda", enabled=A.amp)
sched = t.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * min(k, A.steps) / A.steps)))
print(f"[pilot_geom {tag}] {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters"
      + (f" + refinement {sum(p.numel() for p in ref.parameters()) / 1e6:.2f} M ({A.refine} passes)" if ref is not None else "")
      + f"; geometry pool {NG:,} training "
      f"transits; {'fresh tasks every step' if A.pool == 0 else f'fixed training set of {A.pool:,} tasks'}; "
      f"{A.steps} steps x {A.batch} = {A.steps * A.batch:,} task draws", flush=True)
TEST = {}
for st_ in ("b3env", "b3"):
    f = os.path.join(OUT, f"test_tasks_{st_}.npz")
    if os.path.exists(f):
        T = np.load(f); TEST[st_] = (T, tuple(t.tensor(T[k], dtype=t.float32, device=dev) for k in ("P", "G", "peak", "first", "s", "dz")))
    for sd in A.test_noise:
        f = os.path.join(OUT, f"test_tasks_{st_}_ln{sd:g}.npz")
        T = np.load(f)
        TEST[f"{st_}_ln{sd:g}"] = (T, tuple(t.tensor(T[k], dtype=t.float32, device=dev) for k in ("P_obs", "G", "peak", "first", "s", "dz")))


@t.no_grad()
def evaluate(step):
    model.eval(); res = {}
    if ref is not None:
        ref.eval()
    for st_, (T, tt) in TEST.items():
        for n in (20, 30, 40):
            Gp, G1, Gmin = [], [], []
            for a in range(0, tt[0].shape[0], 500):
                sub = tuple(x[a:a + 500] for x in tt)
                P, pk, fs, G, s, dz = batch(None, n, test=sub)
                if K > 1:
                    gk, lk, pk_, _, _, R = predict_mix(model, P, pk, fs); G1.append(map_pick(gk, pk_))
                    if ref is not None:
                        gk, lk, pk_ = refine_mix(ref, P, pk, fs, gk, pk_, R, A.refine)[-1]
                    Gp.append(map_pick(gk, pk_)); Gmin.append((gk - G[:, :, None]).norm(dim=-1).min(-1)[0])
                    continue
                g, _, _, _, R = predict(model, P, pk, fs); G1.append(g)
                Gp.append(refine_passes(ref, P, pk, fs, g, R, A.refine)[-1][0] if ref is not None else g)
            if ref is not None:
                e1 = (t.cat(G1) - tt[1]).norm(dim=-1).cpu().numpy()
                print(f"  step {step:6d} {st_:9s} n={n}: first pass sensor error median {np.median(e1):6.2f} mean {e1.mean():7.2f} "
                      f"p90 {np.percentile(e1, 90):7.2f} m", flush=True)
            e = (t.cat(Gp) - tt[1]).norm(dim=-1).cpu().numpy()
            if K > 1:
                em = t.cat(Gmin).cpu().numpy()
                print(f"  step {step:6d} {st_:9s} n={n}: --mix {K}: best candidate (oracle) sensor error median {np.median(em):6.2f} "
                      f"mean {em.mean():7.2f} p90 {np.percentile(em, 90):7.2f} m; sensors > 10 m: MAP {np.mean(e > 10):.2%}, "
                      f"oracle {np.mean(em > 10):.2%}", flush=True)
            ls = np.linalg.norm(T[f"ls_G_n{n}"] - T["G"], axis=-1) if f"ls_G_n{n}" in T else None
            res[f"{st_}_n{n}"] = e
            print(f"  step {step:6d} {st_:9s} n={n}: learned sensor error median {np.median(e):6.2f} mean {e.mean():7.2f} p90 "
                  f"{np.percentile(e, 90):7.2f} m" + (f" | least squares median {np.median(ls):6.2f} mean {ls.mean():7.2f} p90 "
                                                       f"{np.percentile(ls, 90):7.2f} m" if ls is not None else ""), flush=True)
    model.train()
    if ref is not None:
        ref.train()
    return res


if A.eval_only:
    model.load_state_dict(t.load(A.eval_only, map_location=dev)["model"])
    res = evaluate(0)
    np.savez_compressed(os.path.join(OUT, f"est_{tag}_errors.npz"), **res)
    print(f"[pilot_geom {tag}] evaluated {A.eval_only}", flush=True); raise SystemExit
t0 = time.time(); run = 0.0
for step in range(1, A.steps + 1):
    n = int(t.randint(10, 51, (1,), generator=gen, device=dev))
    P, pk, fs, G, s, dz = batch(A.batch, n)
    if K > 1:   # --mix K: mixture NLL of every pass, each pass's input detached (as the single-candidate branch)
        Gk, lsk, lpk, env, o, R = predict_mix(model, P, pk, fs)
        tgt = t.einsum("bsi,bij->bsj", G - o[:, None], R) / 1000.0
        env_t = t.stack([(s - 0.9967) / 0.0134, (dz - 72.0) / 26.0], -1)
        loss = mix_nll(Gk, lsk, lpk, tgt, o, R) + 0.1 * ((env - env_t) ** 2).mean()
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
        if ref is not None:
            for _ in range(A.refine):
                Gk, lsk, lpk = refine_mix(ref, P, pk, fs, Gk, lpk, R, 1)[0]
                scaler.scale(mix_nll(Gk, lsk, lpk, tgt, o, R)).backward()
        Gp = map_pick(Gk, lpk)
    else:
        Gp, ls, env, o, R = predict(model, P, pk, fs)
        tgt = t.einsum("bsi,bij->bsj", G - o[:, None], R) / 1000.0                  # canonical km
        mu = t.einsum("bsi,bij->bsj", Gp - o[:, None], R) / 1000.0
        sd = t.exp(ls) + 1e-4                                                       # >= 0.1 m
        nll = (0.5 * ((mu - tgt) / sd) ** 2 + t.log(sd)).sum(-1).mean()
        env_t = t.stack([(s - 0.9967) / 0.0134, (dz - 72.0) / 26.0], -1)
        loss = nll + 0.1 * ((env - env_t) ** 2).mean()
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
        if ref is not None:   # deep supervision of every pass; each pass's input is detached (R, o, tgt carry no
            Gk = Gp.detach()  # gradient), so backward per pass gives the same gradients as one summed loss, with the
            for _ in range(A.refine):   # memory of one pass at a time (added 20 Nov 2026: --refine 2 ran out of memory)
                Gk, lsk = refine_passes(ref, P, pk, fs, Gk, R, 1)[0]
                muk = t.einsum("bsi,bij->bsj", Gk - o[:, None], R) / 1000.0; sdk = t.exp(lsk) + 1e-4
                scaler.scale((0.5 * ((muk - tgt) / sdk) ** 2 + t.log(sdk)).sum(-1).mean()).backward()
            Gp = Gk
    scaler.unscale_(opt)
    t.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
    eb = float((Gp.detach() - G).norm(dim=-1).mean()); run = 0.98 * run + 0.02 * eb if step > 1 else eb
    if step % A.log_every == 0:
        print(f"  step {step:6d}  train sensor error (running mean) {run:7.2f} m  lr {sched.get_last_lr()[0]:.2e}  "
              f"{time.time() - t0:.0f} s", flush=True)
    if step % A.eval_every == 0 or step == A.steps:
        res = evaluate(step)
os.makedirs(OUT, exist_ok=True)
t.save({"model": model.state_dict(), "ref": ref.state_dict() if ref is not None else None, "args": vars(A)}, os.path.join(OUT, f"est_{tag}.pt"))
np.savez_compressed(os.path.join(OUT, f"est_{tag}_errors.npz"), **res)
print(f"[pilot_geom {tag}] done in {time.time() - t0:.0f} s", flush=True)
