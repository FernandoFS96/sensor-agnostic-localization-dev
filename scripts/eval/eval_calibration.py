"""
eval_calibration.py
===================

Evaluation with CALIBRATION context: the context is the first N points of ANOTHER
transit of the same deployment (another trajectory under the same channel option
theta), as in calibration-regime training; the targets are all points of the
transit being localized. With --ctx-start random the context is N consecutive
points of that transit from a random start instead (seeded by the eval seed, the
same windows for every model). The context then reveals nothing about the target's
path, so the trajectory-continuation shortcut of the prefix protocol is gone.

    python scripts/eval/eval_calibration.py \
        --data-dir data/pfn10kd/hermite_distinct/processed/geometry_split \
        --models pfn=<run>/best.pt pfn=<run>/best.pt ... \
        --out-dir output/eval_paper/b1_calibctx

Split models (PFN, attentive NPs) take the calibration points as their context.
Recurrent (indexed) models read one sequence: the calibration points, then the
target transit; context indices are the first N steps, targets the rest.
Transits per deployment and the held-out pool follow eval_suite.py; each eval
seed redraws the donor transit and the ablation noise.

Metrics per model: MAE over all targets (overall + region labels), MAE over
targets 11-50 (the prefix protocol's targets), MAE by block of ten targets, the
noise ratio (target acoustics replaced by noise / intact) and the coverage of the
50/90/95% predictive ellipses on x/y (fraction of targets whose squared
Mahalanobis distance under the predicted Gaussian is below the chi2(2) quantile;
a calibrated model scores 0.50/0.90/0.95). Aggregates: mean
over eval seeds per training seed, then mean and sample sd over training seeds.

True-environment bound models (ctxreg spatial.env_input, 24 Nov 2026) are given each
deployment's true environment from --env-manifests (the simulator manifests); they
read no context.

Split selection and uncertainty statistics (4 Dec 2026, notes/fska_pfn/experiments.md):
--split val|test scores only that split's deployments, as targets and as donors (also
from --ctx-data-dir); the default, pooled, is the historical val + test pool. The pool
changes the pairing draws, so compare models within one invocation and pool. Besides
the historical MAE (over every output coordinate, x, y and z), results.csv has the
horizontal MAE (overall_h, mean ||mu_xy - y_xy||), the joint horizontal Gaussian NLL
(nll_h, physical units) and the mean area of the nominal 90% ellipse (area90, m^2).
--save-per-transit also writes, per transit: those three (mae_h, nll_h, area90), the
number of scored points n_pts and the counts inside the 50/90/95% horizontal ellipses
(hit50/hit90/hit95; their sums over transits reproduce cov50/cov90/cov95), the
checkpoint's training seed ckpt_seed (-1 for an ensemble), the donor's deployment,
trajectory and split pool, the calibration window's start and the condition label;
eval_config.json records the options, the models and the code version.

Attention interventions (4 Dec 2026, notes/fska_pfn/selection_b2_results.md): a model given as
label=<checkpoint>::<mode> or label=<checkpoint>::<mode>@<layers> (e.g. ::fix_uniform@2,5) is scored
with its context-attention weights rewritten at evaluation (ctxreg set_attn_intervention; mode
fix_uniform, all_uniform, fix_uniform_pass, fix_uniform_pass_rest, fix_uniform_passdiag or fix_uniform_const, see
src/models/spectral_attn.py; layers counted from 1, default every block). fix_uniform_const reads the
token weights per head from --token-const (JSON {checkpoint path: {n_ctx: {layer: [weights]}}}, e.g. from
scratch/fska_pfn/token_constants.py). Give the intervened and the original model in one invocation to
pair them on the same targets and donors.
"""
import argparse, os, sys, csv, json, math, pickle, subprocess
from collections import defaultdict
import numpy as np
import torch as t

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_suite as E


class Ensemble(t.nn.Module):
    """Deep ensemble of the training seeds of one model (--ensemble): the predictive distribution is the
    equal-weight mixture of the seeds' Gaussians, summarised by its first two moments (mean of the means;
    mean of var + mean^2 minus the squared mean), in the models' shared normalised units."""
    def __init__(self, models, var="mixture"):
        super().__init__(); self.members = t.nn.ModuleList(models); self.var = var

    def forward(self, *args, **kw):
        outs = [m(*args, **kw) for m in self.members]
        mu = t.stack([o[0] for o in outs]); var = t.stack([o[1] for o in outs])
        m = mu.mean(0)
        v = (var + mu ** 2).mean(0) - m ** 2 if self.var == "mixture" else var.mean(0)
        return (m, v) + tuple(outs[0][2:])


def make_ensemble(bs, var="mixture"):
    b0 = bs[0]
    for b in bs[1:]:
        assert b["conv"] == b0["conv"] and b["spatial"] == b0["spatial"], "ensemble members differ in convention"
        for k in ("ym", "ys"):
            assert (b[k] is None) == (b0[k] is None) and (b[k] is None or t.equal(b[k], b0[k])), \
                f"ensemble members have different {k}: not the same training data"
    e = dict(b0); e["model"] = Ensemble([b["model"] for b in bs], var).eval()
    return e


SPLIT_POOLS = {"pooled": ("val", "test"), "val": ("val",), "test": ("test",)}


def load_pool(data_dir, cap_load, split="pooled"):
    """Held-out samples grouped by geometry, with theta, traj id, split pool and deployment id:
    split pooled = val + test (the historical pool; a missing file is skipped), val or test =
    that split only (its file must exist)."""
    by_gid = defaultdict(list)
    for pool in SPLIT_POOLS[split]:
        p = os.path.join(data_dir, f"{pool}_data.pkl")
        if not os.path.exists(p):
            if split != "pooled":
                raise SystemExit(f"--split {split}: {p} does not exist")
            continue
        for s in pickle.load(open(p, "rb")):
            g = int(s["geometry_id"])
            if len(by_gid[g]) >= cap_load:
                continue
            by_gid[g].append({"X": np.asarray(s["X"], np.float32), "y": np.asarray(s["y"], np.float32),
                              "sp": np.asarray(s["sensor_pos"], np.float32),
                              "th": round(float(s["theta"]), 6), "traj": int(s["traj_id"]), "pool": pool,
                              "gid": g})
    return by_gid


def pairs(by_gid, cap_traj, eseed, self_donor=False, foreign_donor=False):
    """(target, donor) per selected transit; donor = another trajectory, same theta.
    self_donor=True makes the target its own donor: the prefix protocol, used as a
    check that this harness reproduces eval_suite for the split models.
    foreign_donor=True takes the donor from ANOTHER deployment: the wrong-context
    control (a model that uses its context should get worse)."""
    rng = np.random.default_rng([eseed, 9999])
    out = []
    gids = list(by_gid)
    for g, items in by_gid.items():
        idx = rng.permutation(len(items))[:min(cap_traj, len(items))]
        for i in idx:
            tg = items[i]
            if self_donor:
                out.append((g, tg, tg)); continue
            if foreign_donor:
                og = g
                while og == g:
                    og = gids[rng.integers(len(gids))]
                dn = by_gid[og][rng.integers(len(by_gid[og]))]
                assert dn["gid"] == og != g, "foreign donor from the target's own deployment"
                out.append((g, tg, dn)); continue
            pool = [k for k, it in enumerate(items) if it["th"] == tg["th"] and it["traj"] != tg["traj"]]
            if pool:
                dn = items[pool[rng.integers(len(pool))]]
                assert dn["gid"] == g and dn["th"] == tg["th"] and dn["traj"] != tg["traj"], \
                    f"deployment {g}: the donor is not another transit of the same deployment and channel option"
                out.append((g, tg, dn))
    return out


def ckpt_meta(path):
    """Training seed, epoch, run name and context-attention kernel stored in a checkpoint."""
    ck = t.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {}) or {}
    sp = cfg.get("spatial") or {}
    return {"path": path, "seed": cfg.get("seed"), "epoch": ck.get("epoch"), "exp_name": cfg.get("exp_name"),
            "ctx_kernel": sp.get("ctx_kernel", "softmax") if sp else None}


def code_version():
    """git revision of the repository (with -dirty if the worktree has changes), or None."""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    try:
        rev = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def env_keys_of(m):
    """The true-environment input keys of a model (ctxreg spatial.env_input), [] for any other."""
    if isinstance(m, Ensemble):
        return env_keys_of(m.members[0])
    return list(getattr(m, "env_keys", []) or [])


@t.no_grad()
def predict(b, Xt, Xd, yd, sp, nctx, noise=False, mask=None, env_in=None, zero=False, order=None):
    """Xt (B, P, F) target transits, Xd/yd donor transits -> (B, P, D) means and
    variances, in physical units. env_in: the true environments, for bound models.
    Controls (--controls): zero=True sets the target acoustics to zero; order=(pc, pt), per-row permutations
    (B, nctx) / (B, P) of the context and target points, feeds both in that order (the outputs are put back in
    the original target order); pc=None keeps the context order."""
    ym, ys = b["ym"], b["ys"]
    cy = yd[:, :nctx]
    cy = (cy - ym) / ys if ym is not None else cy
    tx = Xt
    if noise:
        tx = t.randn_like(Xt) * Xt.std(dim=(1, 2), keepdim=True)
    if zero:
        tx = t.zeros_like(Xt)
    cx = Xd[:, :nctx]
    if order is not None:
        pc, pt = order; r = t.arange(Xt.size(0), device=Xt.device)[:, None]
        if pc is not None:
            cx, cy = cx[r, pc], cy[r, pc]
        tx = tx[r, pt]
    spk = sp if b["spatial"] else None
    kw = {"sensor_mask": mask} if (mask is not None and b["spatial"]) else {}
    if getattr(b["model"], "attn_ref_source", None) == "rest":
        # ::fix_uniform_pass_rest: the donor transit's records after the calibration window as reference queries
        # (no labels; the window must be the first n points)
        if Xd.size(1) <= nctx:
            raise SystemExit("fix_uniform_pass_rest needs donor records after the calibration window (--ctx-start first)")
        kw["ref_x"] = Xd[:, nctx:]
    if env_in is not None:
        kw["env_in"] = env_in
    if b["conv"] == "split":
        mean, var = b["model"](cx, cy, tx, None, sensor_pos=sp, **kw)[:2]
    else:
        seq = t.cat([cx, tx], 1)
        P = Xt.size(1)
        ci = t.arange(nctx, device=Xt.device); ti = t.arange(nctx, nctx + P, device=Xt.device)
        mean, var = b["model"](seq, ci, cy, ti, None, sensor_pos=spk, **kw)[:2]
    if order is not None:
        inv = t.argsort(pt, dim=1); mean, var = mean[r, inv], var[r, inv]
    return (mean * ys + ym, var * ys ** 2) if ym is not None else (mean, var)


# chi2 quantiles with 2 degrees of freedom: -2 ln(1 - p)
COVERAGE = {p: -2.0 * np.log(1.0 - p) for p in (0.5, 0.9, 0.95)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="label=<checkpoint>, repeated for training seeds; label=<checkpoint>::<mode>[@<layers>] "
                         "scores it with an attention intervention (fix_uniform | all_uniform, see the docstring)")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-ctx", type=int, default=10)
    ap.add_argument("--eval-seeds", default="0,1,2")
    ap.add_argument("--cap-traj", type=int, default=6)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--self-donor", action="store_true", help="prefix-protocol check")
    ap.add_argument("--foreign-donor", action="store_true",
                    help="wrong-context control: the calibration transit comes from another deployment")
    ap.add_argument("--pos-err", type=float, default=0.0,
                    help="sd [m] of a horizontal error added to the sensor positions the model is given")
    ap.add_argument("--drop", type=int, default=0, help="sensors removed per transit (random, seeded)")
    ap.add_argument("--label-noise", type=float, default=0.0,
                    help="sd [m] per axis of a Gaussian error added to the calibration labels (GPS-like); "
                         "the targets keep their true positions")
    ap.add_argument("--score-after-ctx", action="store_true",
                    help="also report the MAE over the targets AFTER the n_ctx calibration points "
                         "(metric after_ctx; with --self-donor: the same-transit fallback protocol)")
    ap.add_argument("--ctx-data-dir", default=None,
                    help="take each donor transit (same deployment, same trajectory id as without this "
                         "option) from this other processed dataset instead: the drift test (calibration "
                         "pass recorded under a perturbed environment)")
    ap.add_argument("--ensemble", action="store_true",
                    help="also evaluate, for every label given with several checkpoints (training seeds), their "
                         "deep ensemble: <label>_ens (Gaussian-mixture moments: adds the between-seed spread) and "
                         "<label>_ensm (same mean, the seeds' variances averaged); errors identical, intervals differ")
    ap.add_argument("--save-per-transit", action="store_true",
                    help="also write per_transit.npz: one row per (model, training seed, eval seed, transit) with "
                         "the deployment id, split pool (val/test), theta, trajectory id and the transit's MAE "
                         "(all targets, targets 11-50, and after the context): for split checks and bootstrap intervals")
    ap.add_argument("--ctx-start", choices=("first", "random"), default="first",
                    help="where the N calibration points start in the donor transit: its first point, "
                         "or a random point (N consecutive points either way)")
    ap.add_argument("--env-manifests", default=None,
                    help="glob of the simulator manifests: the true environments of true-environment bound models")
    ap.add_argument("--controls", action="store_true",
                    help="AOR control protocol, input side (opt-in, 29 Nov 2026): besides the noise control (always "
                         "computed), score each model with the target acoustics set to zero, with the target points "
                         "fed in a random order (order_tgt) and with the context and target points both in a random "
                         "order (order, the AOR control); context acoustics and positions intact, outputs put back in "
                         "order. Adds the metrics zero_ratio, order_tgt_ratio, order_ratio and const_ctx (MAE of "
                         "predicting every target at the mean calibration position: the no-acoustics reference) and, "
                         "with --save-per-transit, mae_noise / mae_zero / mae_order_tgt / mae_order / mae_const. "
                         "The other metrics and draws are unchanged (permutations use their own generator)")
    ap.add_argument("--token-const", default=None,
                    help="JSON of token weights per checkpoint, fix count, layer and head for ::fix_uniform_const")
    ap.add_argument("--split", choices=tuple(SPLIT_POOLS), default="pooled",
                    help="held-out deployments scored, as targets and as donors (also from --ctx-data-dir): "
                         "pooled = val + test (default, the historical pool), val or test only")
    ap.add_argument("--condition", default=None,
                    help="label of the evaluation condition saved per transit (default: nominal, foreign, self, "
                         "or the --ctx-data-dir dataset name, e.g. pathD_h1)")
    args = ap.parse_args()
    dev = t.device("cuda" if t.cuda.is_available() else "cpu")
    if args.condition is None:
        args.condition = ("self" if args.self_donor else "foreign" if args.foreign_donor else
                          next((p for p in os.path.normpath(args.ctx_data_dir).split(os.sep) if p.startswith("pathD")),
                               os.path.normpath(args.ctx_data_dir)) if args.ctx_data_dir else "nominal")

    models = defaultdict(list)
    meta = defaultdict(list)       # label -> per model-list index: checkpoint path, training seed, epoch, kernel
    for spec in args.models:
        lbl, path = spec.split("=", 1)
        path, _, iv = path.partition("::")
        b = E.load_model(path, dev)
        tag = None
        if iv:
            mode, _, lay = iv.partition("@")
            tc = None
            if mode == "fix_uniform_const":
                if not args.token_const:
                    raise SystemExit(f"{lbl}: ::fix_uniform_const needs --token-const")
                tab = {os.path.realpath(k): v for k, v in json.load(open(args.token_const)).items()}
                try:
                    tc = tab[os.path.realpath(path)][str(args.n_ctx)]
                except KeyError:
                    raise SystemExit(f"{lbl}: --token-const has no weights for {path} at {args.n_ctx} fixes")
            used = b["model"].set_attn_intervention(mode, [int(x) for x in lay.split(",")] if lay else None,
                                                    token_const=tc)
            tag = f"{mode}@{','.join(map(str, used))}"
            print(f"[calib] {lbl}: attention intervention {tag}", flush=True)
        models[lbl].append(b)
        meta[lbl].append(dict(ckpt_meta(path), index=len(meta[lbl]), intervention=tag))
    if args.ensemble:
        for lbl in [k for k, v in models.items() if len(v) > 1]:
            models[f"{lbl}_ens"] = [make_ensemble(models[lbl])]
            models[f"{lbl}_ensm"] = [make_ensemble(models[lbl], "mean")]
            for s in ("_ens", "_ensm"):
                meta[lbl + s] = [{"index": 0, "seed": -1, "members": [m["path"] for m in meta[lbl]]}]
    seed_of = {(lbl, m["index"]): (-1 if m.get("seed") is None else int(m["seed"])) for lbl, ms in meta.items() for m in ms}
    print("[calib] model seeds:", {k: len(v) for k, v in models.items()}, flush=True)
    env_tab = {}   # env_input keys -> table by geometry id (true-environment bound models)
    for bs in models.values():
        for b in bs:
            keys = tuple(env_keys_of(b["model"]))
            if keys and keys not in env_tab:
                if not args.env_manifests:
                    raise SystemExit(f"a true-environment bound model (env_input {list(keys)}) needs --env-manifests")
                from src.models.ctxreg import env_input_table
                env_tab[keys] = env_input_table(args.env_manifests, list(keys))[0]
                print(f"[calib] true environment {list(keys)} from {args.env_manifests}", flush=True)
    by_gid = load_pool(args.data_dir, max(15, args.cap_traj * 3), args.split)
    ctx_pool = load_pool(args.ctx_data_dir, max(15, args.cap_traj * 3), args.split) if args.ctx_data_dir else None
    print(f"[calib] split {args.split}: {len(by_gid)} deployments, condition {args.condition}", flush=True)
    labels = {int(k): v.get("region", "?") for k, v in
              json.load(open(os.path.join(args.data_dir, "splits.json")))["labels"].items()}

    rows = []      # (model, metric, eval_seed, train_seed, value)
    PT = defaultdict(list)   # per-transit records (--save-per-transit)
    for es in (int(z) for z in args.eval_seeds.split(",")):
        pr = pairs(by_gid, args.cap_traj, es, args.self_donor, args.foreign_donor)
        if ctx_pool is not None:
            # Same donor choice as without the option, read from the other dataset; the
            # deployment's layout and the donor's path must be identical there.
            sw = []
            for g, tg, dn in pr:
                m = [it for it in ctx_pool.get(dn["gid"], []) if it["traj"] == dn["traj"] and it["th"] == dn["th"]]
                assert m, f"donor (deployment {dn['gid']}, trajectory {dn['traj']}) missing in --ctx-data-dir"
                assert np.allclose(m[0]["y"][..., :2], dn["y"][..., :2], atol=1e-3) and np.allclose(m[0]["sp"][..., :2], dn["sp"][..., :2], atol=1e-3), \
                    f"deployment {dn['gid']}: --ctx-data-dir has another path or layout"
                assert m[0]["gid"] == dn["gid"] and m[0]["pool"] == dn["pool"]
                sw.append((g, tg, m[0]))
            pr = sw
        print(f"[calib] eval seed {es}: {len(pr)} transits, calibration window start: {args.ctx_start}", flush=True)
        for lbl, bs in models.items():
            for mi, b in enumerate(bs):
                t.manual_seed(es)
                per, blocks, late, noisy, r2, after = [], defaultdict(list), [], [], [], []
                hz = defaultdict(list)   # per-transit horizontal MAE, NLL and 90% ellipse area
                CT = defaultdict(list)   # --controls: per-transit errors under each control
                for k in range(0, len(pr), args.batch):
                    chunk = pr[k:k + args.batch]
                    Xt = t.tensor(np.stack([c[1]["X"] for c in chunk]), device=dev)
                    yt = t.tensor(np.stack([c[1]["y"] for c in chunk]), device=dev)
                    Xd = t.tensor(np.stack([c[2]["X"] for c in chunk]), device=dev)
                    yd = t.tensor(np.stack([c[2]["y"] for c in chunk]), device=dev)
                    sp = t.tensor(np.stack([c[1]["sp"] for c in chunk]), device=dev)
                    a0 = np.zeros(len(chunk), dtype=int)                   # calibration window start
                    if args.ctx_start == "random":
                        # Own generator, so the position-error and sensor-loss draws below are
                        # the same as with --ctx-start first.
                        P_d = Xd.size(1)
                        a0 = np.random.default_rng([es, 4242, k]).integers(0, P_d - args.n_ctx + 1, size=len(chunk))
                        w = t.as_tensor(a0[:, None] + np.arange(args.n_ctx), device=dev)
                        r = t.arange(len(chunk), device=dev)[:, None]
                        Xd, yd = Xd[r, w], yd[r, w]
                    if args.label_noise > 0:
                        # GPS-like error on the calibration labels (x, y of the first n_ctx context
                        # points); own generator, so every other draw is unchanged.
                        nz = np.random.default_rng([es, 7777, k]).normal(0.0, args.label_noise, (len(chunk), args.n_ctx, 2))
                        yd = yd.clone()
                        yd[:, :args.n_ctx, :2] += t.as_tensor(nz, dtype=yd.dtype, device=dev)
                    gen = t.Generator().manual_seed(1000 * es + k)
                    if args.pos_err > 0:
                        sp = sp.clone()
                        sp[..., :2] += (t.randn(sp.shape[:-1] + (2,), generator=gen) * args.pos_err).to(dev)
                    mask = None
                    if args.drop > 0:
                        S = sp.shape[1]
                        keep = t.rand(len(chunk), S, generator=gen).argsort(1) >= args.drop
                        mask = keep.to(dev)
                    keys = tuple(env_keys_of(b["model"])); env_in = None
                    if keys:
                        env_in = env_tab[keys][[c[0] for c in chunk]].to(dev)
                        assert not t.isnan(env_in).any(), "--env-manifests lack some deployments"
                    mu, var = predict(b, Xt, Xd, yd, sp, args.n_ctx, mask=mask, env_in=env_in)
                    e = (mu - yt).norm(dim=-1)                                                       # (B, P)
                    en = (predict(b, Xt, Xd, yd, sp, args.n_ctx, noise=True, mask=mask, env_in=env_in)[0] - yt).norm(dim=-1)
                    if args.controls:
                        # after the noise pass, so the global draws are the same as without --controls
                        pg = np.random.default_rng([es, 5151, k]); B_, P_ = Xt.shape[:2]
                        pt = t.as_tensor(np.stack([pg.permutation(P_) for _ in range(B_)]), device=dev)
                        pc = t.as_tensor(np.stack([pg.permutation(args.n_ctx) for _ in range(B_)]), device=dev)
                        ez = (predict(b, Xt, Xd, yd, sp, args.n_ctx, mask=mask, env_in=env_in, zero=True)[0] - yt).norm(dim=-1)
                        eot = (predict(b, Xt, Xd, yd, sp, args.n_ctx, mask=mask, env_in=env_in, order=(None, pt))[0] - yt).norm(dim=-1)
                        eo = (predict(b, Xt, Xd, yd, sp, args.n_ctx, mask=mask, env_in=env_in, order=(pc, pt))[0] - yt).norm(dim=-1)
                        ec = (yd[:, :args.n_ctx].mean(1, keepdim=True) - yt).norm(dim=-1)
                        for nm, v in (("noise", en), ("zero", ez), ("order_tgt", eot), ("order", eo), ("const", ec)):
                            CT[nm] += v.mean(1).tolist()
                    r2b = (((mu - yt)[..., :2] ** 2) / var[..., :2]).sum(-1)                        # (B, P)
                    r2.append(r2b.flatten().cpu())
                    per += [(c[0], v) for c, v in zip(chunk, e.mean(1).tolist())]
                    # Horizontal statistics per transit, in physical units (float64 for the NLL and area).
                    dxy, vxy = (mu - yt)[..., :2].double(), var[..., :2].double()
                    hz["mae_h"] += dxy.norm(dim=-1).mean(1).tolist()
                    hz["nll_h"] += (0.5 * (t.log(2 * math.pi * vxy) + dxy ** 2 / vxy).sum(-1)).mean(1).tolist()
                    hz["area90"] += (math.pi * COVERAGE[0.9] * (vxy[..., 0] * vxy[..., 1]).sqrt()).mean(1).tolist()
                    if args.save_per_transit:
                        PT["model"] += [lbl] * len(chunk); PT["train_seed"] += [mi] * len(chunk)
                        PT["eval_seed"] += [es] * len(chunk); PT["gid"] += [c[0] for c in chunk]
                        PT["pool"] += [c[1]["pool"] for c in chunk]; PT["theta"] += [c[1]["th"] for c in chunk]
                        PT["traj"] += [c[1]["traj"] for c in chunk]; PT["mae"] += e.mean(1).tolist()
                        PT["late40"] += e[:, 10:].mean(1).tolist(); PT["after_ctx"] += e[:, args.n_ctx:].mean(1).tolist()
                        for nm in ("mae_h", "nll_h", "area90"):
                            PT[nm] += hz[nm][-len(chunk):]
                        PT["n_pts"] += [int(r2b.size(1))] * len(chunk)
                        r2n = r2b.cpu().numpy()                    # the same comparison as the coverage below
                        for p, q in COVERAGE.items():
                            PT[f"hit{round(100 * p)}"] += (r2n <= q).sum(1).tolist()
                        PT["ckpt_seed"] += [seed_of[(lbl, mi)]] * len(chunk)
                        PT["donor_gid"] += [c[2]["gid"] for c in chunk]; PT["donor_traj"] += [c[2]["traj"] for c in chunk]
                        PT["donor_pool"] += [c[2]["pool"] for c in chunk]; PT["win_start"] += a0.tolist()
                        PT["condition"] += [args.condition] * len(chunk)
                        if args.controls:
                            for nm in ("noise", "zero", "order_tgt", "order", "const"):
                                PT[f"mae_{nm}"] += CT[nm][-len(chunk):]
                    late += e[:, 10:].mean(1).tolist(); noisy += en.mean(1).tolist()
                    if args.score_after_ctx:
                        after += e[:, args.n_ctx:].mean(1).tolist()
                    for j in range(0, e.size(1), 10):
                        blocks[j // 10] += e[:, j:j + 10].mean(1).tolist()
                allm = float(np.mean([v for _, v in per]))
                rows += [(lbl, "overall", es, mi, allm), (lbl, "late40", es, mi, float(np.mean(late))),
                         (lbl, "noise_ratio", es, mi, float(np.mean(noisy)) / allm)]
                if args.score_after_ctx:
                    rows.append((lbl, "after_ctx", es, mi, float(np.mean(after))))
                if args.controls:
                    rows += [(lbl, f"{nm}_ratio", es, mi, float(np.mean(CT[nm])) / allm) for nm in ("zero", "order_tgt", "order")]
                    rows.append((lbl, "const_ctx", es, mi, float(np.mean(CT["const"]))))
                r2 = t.cat(r2).numpy()
                rows += [(lbl, f"cov{round(100 * p)}", es, mi, float(np.mean(r2 <= q)))
                         for p, q in COVERAGE.items()]
                rows += [(lbl, {"mae_h": "overall_h"}.get(nm, nm), es, mi, float(np.mean(hz[nm])))
                         for nm in ("mae_h", "nll_h", "area90")]
                buck = defaultdict(list)
                for g, v in per:
                    buck[labels.get(g, "?")].append(v)
                rows += [(lbl, r, es, mi, float(np.mean(v))) for r, v in buck.items() if r != "?"]
                rows += [(lbl, f"block_{k}", es, mi, float(np.mean(v))) for k, v in blocks.items()]
                print(f"  {lbl:8s} seed {mi}: MAE {allm:7.2f}  late40 {np.mean(late):7.2f}  "
                      f"noise x{np.mean(noisy) / allm:5.2f}  coverage 50/90/95 "
                      + "/".join(f"{np.mean(r2 <= q):.3f}" for q in COVERAGE.values())
                      + (f"  after-ctx {np.mean(after):7.2f}" if args.score_after_ctx else "")
                      + ("  controls: zero x{:.2f}  order(targets) x{:.2f}  order(all) x{:.2f}  constant {:.2f}".format(
                          *[np.mean(CT[nm]) / allm for nm in ("zero", "order_tgt", "order")], np.mean(CT["const"]))
                         if args.controls else ""), flush=True)
                # A separate line, so log parsers of the line above keep working.
                print(f"  {lbl:8s} seed {mi}: horizontal MAE_h {np.mean(hz['mae_h']):7.3f} m  NLL_h "
                      f"{np.mean(hz['nll_h']):7.3f}  90% ellipse area {np.mean(hz['area90']):8.2f} m^2", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "results_per_seed.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "metric", "eval_seed", "train_seed", "value"])
        w.writerows([(a, m, es, mi, f"{v:.4f}") for a, m, es, mi, v in rows])
    acc = defaultdict(lambda: defaultdict(list))
    for a, m, es, mi, v in rows:
        acc[(a, m)][mi].append(v)
    with open(os.path.join(args.out_dir, "results.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "metric", "mean", "sd_train_seeds", "n_train_seeds"])
        for (a, m), per in acc.items():
            v = [float(np.mean(z)) for z in per.values()]
            w.writerow([a, m, f"{np.mean(v):.4f}", f"{np.std(v, ddof=1) if len(v) > 1 else 0.0:.4f}", len(v)])
    if args.save_per_transit:
        np.savez_compressed(os.path.join(args.out_dir, "per_transit.npz"), n_ctx=args.n_ctx, split=args.split,
                            ctx_start=args.ctx_start, ctx_data_dir=args.ctx_data_dir or "",
                            **{k: np.asarray(v) for k, v in PT.items()})
        print(f"[calib] wrote {args.out_dir}/per_transit.npz ({len(PT['mae'])} rows)", flush=True)
    with open(os.path.join(args.out_dir, "eval_config.json"), "w") as f:
        json.dump({"args": vars(args), "argv": sys.argv, "code_version": code_version(), "device": str(dev),
                   "models": meta}, f, indent=1, default=str)
    print(f"[calib] wrote {args.out_dir}/results.csv", flush=True)


if __name__ == "__main__":
    main()
