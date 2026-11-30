"""Straight calibration tracks across benchmarks (26 Nov 2026, user request, CPU, evaluation only).

Does the B3 failure mode (b3_fail_diag.py: the learned model fails on nearly straight calibration tracks) appear on the
other benchmarks and in the other learned models? For every transit of a final evaluation (eval_calibration.py
--save-per-transit), the donor is rebuilt (load_pool + pairs, same eval seed, cap_traj 6) and the straightness of its
first n points is computed (minor / major standard deviation, 0 = a straight line). Per model: the failure rate (transit
MAE > --fail) and the mean error by straightness quintile (Q1 = straightest), the AUC of straightness for failure
(> 0.5: straight tracks fail more), and the share of the model's worst 1% of transits that sit in Q1 (20% = no link).
Context-free models (the gate-closed ablation) are the control: their error cannot depend on the donor.
Usage: straight_across.py --data-dir <split> --pt <per_transit.npz> --models new nogate [--classical npz:variant[:n]] --fail 20
"""
import argparse, os, sys
import numpy as np
from scipy.stats import rankdata, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, REPO)
from eval_calibration import load_pool, pairs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True); ap.add_argument("--pt", nargs="+", required=True, help="per_transit.npz (one per n)")
ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--classical", nargs="*", default=[],
                help="per n, the classical per-transit file as path:variant (n taken from the learned file)")
ap.add_argument("--fail", type=float, required=True); ap.add_argument("--label", required=True)
ap.add_argument("--theta", type=float, default=None, help="keep only transits of this theta (B1: the trained 0.1)")
A = ap.parse_args()
by_gid = load_pool(os.path.join(REPO, A.data_dir), 18)


def auc(score, lab):
    if lab.all() or not lab.any():
        return np.nan
    r = rankdata(score); n1 = lab.sum(); n0 = len(lab) - n1
    return (r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def line(name, keys, mae, ST):
    st = np.array([ST[k] for k in keys]); f = mae > A.fail
    q = np.percentile(st, [20, 40, 60, 80]); b = np.digitize(st, q)
    rate = " | ".join(f"{f[b == j].mean():6.2%}" for j in range(5)); mean = " | ".join(f"{mae[b == j].mean():6.2f}" for j in range(5))
    w1 = mae >= np.percentile(mae, 99)
    a = 1 - auc(st, f) if f.any() else np.nan
    print(f"  {name:12s} mean {mae.mean():6.2f}  failed {f.mean():6.2%}  AUC(straight -> fail) {a:4.2f}  worst 1% in Q1 {np.mean(b[w1] == 0):4.0%}  "
          f"Spearman(straightness, error) {spearmanr(st, mae)[0]:+.2f}\n               failure rate Q1..Q5 {rate}\n               mean error   Q1..Q5 {mean}")


print(f"=== {A.label}: failure = transit MAE > {A.fail:g} m; Q1 = straightest 20% of calibration tracks")
for i, pt in enumerate(A.pt):
    Z = np.load(os.path.join(REPO, pt)); n = int(Z["n_ctx"]); ST = {}
    for es in np.unique(Z["eval_seed"]):
        for g, tg, dn in pairs(by_gid, 6, int(es)):
            P = dn["y"][:n, :2].astype(np.float64); w = np.linalg.eigvalsh(np.cov((P - P.mean(0)).T))
            ST[(int(es), g, tg["traj"])] = np.sqrt(max(w[0], 0) / w[1])
    v = np.array(list(ST.values()))
    print(f" n = {n} ({os.path.dirname(pt)}): straightness median {np.median(v):.3f}, Q1 upper edge {np.percentile(v, 20):.3f}")
    for m in A.models:
        k = Z["model"] == m
        if A.theta is not None:
            k &= np.isclose(Z["theta"], A.theta)
        if not k.any():
            continue
        keys = list(zip(Z["eval_seed"][k].tolist(), Z["gid"][k].tolist(), Z["traj"][k].tolist()))
        line(m, keys, Z["mae"][k], ST)
    if i < len(A.classical):
        path, var = A.classical[i].split(":")
        C = np.load(os.path.join(REPO, path)); k = C["variant"] == var
        if "n" in C.files:
            k &= C["n"] == n
        keys = list(zip(C["eval_seed"][k].tolist(), C["gid"][k].tolist(), C["traj"][k].tolist()))
        line(f"classical {var}", keys, C["mae"][k], ST)
