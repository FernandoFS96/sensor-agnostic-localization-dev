"""Two supplementary measurements on the trained arms of the FSKA receiver pilot on tone B1
(notes/fska_pfn/receiver_b1_pilot.md, 9 Dec 2026). Evaluation only, validation split only; nothing is trained or
saved except the output tables.

uniform   Replace every layer's attention weights by uniform weights over the valid keys (readout + present
          receivers) at evaluation, keeping everything else (values, output projection, FFN, norms) as trained.
          If an arm's kernel is near-uniform, its MAE should barely move. The standard softmax arm is run through
          ReceiverLayer copies of its trained nn.TransformerEncoder layers (exact GELU, as in its training; the
          fused inference path that scored it uses the tanh-approximate GELU, MAE difference 3e-4 m). Each arm is
          paired against itself without intervention through the same code path, with the deployment bootstrap
          of b1_receiver_paired.py (2,000 resamples, seed 0, the same indices).

latency   Median time of an evaluation forward (float32, 8,192 points) and of a training step (bfloat16 autocast,
          batch 2,048, Euclidean loss + spectral penalty, backward, clip, AdamW), one arm at a time on the same
          GPU, same input batch, after warm-up. Run on an idle GPU. The standard arm is timed twice: as trained
          (nn.TransformerEncoderLayer) and through its ReceiverLayer copy, the implementation of the other arms.

    python scratch/fska_pfn/b1_receiver_extra.py uniform
    python scratch/fska_pfn/b1_receiver_extra.py latency
"""
import argparse
import csv
import os
import sys
import time
import types

import numpy as np
import torch as t
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
sys.path.insert(0, os.path.dirname(__file__))
import acoustic_regressor as AR                                              # noqa: E402
import b1_receiver_paired as P                                               # noqa: E402
from src.models.receiver_attn import ReceiverAttention, ReceiverLayer        # noqa: E402

V1 = os.path.join(ROOT, "output/fska_pfn/b1_receiver_v1")


def arm_args(attn, proj):
    return argparse.Namespace(encoder="set", pos_code="raw", d=256, layers=6, loss="euclid", tokenizer="mlp",
                              no_ffn=False, summary="readout", attn=attn, proj=proj, spectral_pairs=32,
                              spectral_flow_depth=3, spectral_flow_hidden=32, spectral_eval_seed=173, value_seed=0,
                              seed=0, pos_err=0.0, frame="centroid", aug="rot", spectral_kl_weight=1e-3)


def load_arm(attn, proj, runs, dev):
    A = arm_args(attn, proj)
    net = AR.Net(A, 201, 10)
    net.load_state_dict(t.load(os.path.join(runs, f"acoustic_raw_b1rx_{attn}_{proj}.pt"), map_location="cpu"),
                        strict=True)
    return net.to(dev).eval(), A


def to_receiver_layers(net):
    """Standard arm: the trained nn.TransformerEncoder layers as ReceiverLayer copies (same computation)."""
    enc = net.body.enc
    if isinstance(enc, nn.TransformerEncoder):
        d, H = enc.layers[0].self_attn.embed_dim, enc.layers[0].self_attn.num_heads
        dev = next(net.parameters()).device
        net.body.enc = nn.ModuleList([ReceiverLayer(d, 4 * d, ReceiverAttention(d, H, "softmax", "learned", index=i))
                                      .copy_from(L) for i, L in enumerate(enc.layers)]).to(dev).eval()
    return net


def uniform_forward(self, x, kpm=None, sink=None):
    """ReceiverAttention.forward with uniform weights over the valid keys."""
    B, S, D = x.shape
    _, _, V = self.heads(x)
    if kpm is None:
        out = V.mean(-2, keepdim=True)
    else:
        w = (~kpm).to(V.dtype)[:, None, :, None]
        out = (V * w).sum(-2, keepdim=True) / w.sum(-2, keepdim=True)
    out = out.expand(B, self.H, S, self.dh)
    return self.out_proj(out.transpose(1, 2).reshape(B, S, D))


def cmd_uniform(a):
    dev = t.device("cuda")
    D = AR.load_pool(a.cache, "val", "raw", dev, fdev=t.device("cpu"))
    region = {}
    base, interv = {}, {}
    for attn, proj in P.ARMS:
        k = f"{attn}_{proj}"
        z = np.load(os.path.join(a.runs, f"per_transit_acoustic_raw_b1rx_{k}.npz"))
        if not np.array_equal(z["gid"], D["gid"]):
            raise SystemExit(f"{k}: saved transits differ from the validation cache")
        region.update({int(g): r for g, r in zip(z["gid"], z["region"])})
        net, A = load_arm(attn, proj, a.runs, dev)
        net = to_receiver_layers(net)
        E0 = AR.predict(net, D, A)[0]
        dmax = float(np.abs(E0 - z["point_err_m"]).max())
        dmae = float(E0[:, 10:].mean() - z["point_err_m"][:, 10:].mean())
        print(f"{k}: against the saved errors, max |point diff| {dmax:.2e} m, MAE diff {dmae:+.2e} m", flush=True)
        # The custom arms run the same code as in training and must match exactly. The standard arm was scored by
        # nn.TransformerEncoderLayer's fused inference path, which uses the tanh-approximate GELU (exact GELU in
        # training and in ReceiverLayer), so its points differ slightly; its MAE must still agree.
        if (k != "softmax_learned" and dmax > 1e-3) or abs(dmae) > 5e-3:
            raise SystemExit(f"{k}: does not reproduce its saved per-transit errors")
        for lay in net.body.enc:
            lay.attn.forward = types.MethodType(uniform_forward, lay.attn)
        base[k] = E0.astype(np.float64)                 # same code path as the intervention
        interv[k] = AR.predict(net, D, A)[0].astype(np.float64)
        print(f"{k}: MAE 11-50 {base[k][:, 10:].mean():.3f} m -> uniform weights {interv[k][:, 10:].mean():.3f} m",
              flush=True)

    gid = D["gid"]
    deps = {}
    for k in base:
        g, deps[k] = P.per_deployment(base[k], gid)
        deps[k + "+uniform"] = P.per_deployment(interv[k], gid)[1]
    groups = {"all": np.ones(len(g), bool), "interp": np.array([region[int(x)] == "interp" for x in g]),
              "extrap": np.array([region[int(x)] == "extrap" for x in g])}
    rng = np.random.default_rng(0)                      # the same draws as b1_receiver_paired.py
    boots = {name: rng.integers(0, m.sum(), size=(2000, m.sum())) for name, m in groups.items()}
    rows = []
    for name, m in groups.items():
        for k in base:
            x = deps[k + "+uniform"][m] - deps[k][m]
            b = x[boots[name]].mean(1)
            rows.append({"group": name, "arm": k, "mae": deps[k][m].mean(), "mae_uniform": deps[k + "+uniform"][m].mean(),
                         "diff": x.mean(), "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5),
                         "deployments": int(m.sum())})
    out = os.path.join(V1, "analysis", "uniform_intervention")
    with open(out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| arm | MAE as trained | MAE, uniform weights | uniform - trained, all [95%] | interp | extrap |",
             "|---|---|---|---|---|---|"]
    get = {(r["group"], r["arm"]): r for r in rows}
    f3 = lambda r: f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
    for k in base:
        r = get[("all", k)]
        lines.append(f"| {P.NAME[tuple(k.split('_'))]} | {r['mae']:.3f} | {r['mae_uniform']:.3f} | {f3(r)} | "
                     f"{f3(get[('interp', k)])} | {f3(get[('extrap', k)])} |")
    open(out + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def timed(fn, warm, reps):
    for _ in range(warm):
        fn()
    t.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        t.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) * 1e3, float(np.percentile(ts, 10)) * 1e3, float(np.percentile(ts, 90)) * 1e3


def cmd_latency(a):
    dev = t.device("cuda")
    t.backends.cudnn.benchmark = False
    D = AR.load_pool(a.cache, "val", "raw", dev, fdev=t.device("cpu"))
    A0 = arm_args("softmax", "learned")
    g = t.Generator().manual_seed(0)
    idx_e = t.arange(8192, device=dev)
    idx_t = t.randint(D["N"] * D["ppt"], (2048,), generator=g).to(dev)
    pe, fe, _, _ = AR.batch(D, idx_e, A0, train=False)
    t.manual_seed(0)
    pt, ft, tt, _ = AR.batch(D, idx_t, A0, train=True)
    rows = []
    for attn, proj, conv in [(x, y, False) for x, y in P.ARMS] + [("softmax", "learned", True)]:
        net, A = load_arm(attn, proj, a.runs, dev)
        if conv:                                        # same implementation as the other three arms
            net = to_receiver_layers(net)
        with t.no_grad():
            ev = timed(lambda: net(pe, fe), 5, a.reps)
        net.train()
        opt = t.optim.AdamW(net.parameters(), 1e-9, weight_decay=0.0)     # timing only; the model is discarded

        def step():
            sink = [] if attn == "fska" else None
            with t.autocast("cuda", dtype=t.bfloat16):
                out = net(pt, ft, None, sink).float()
            loss = (out - tt).norm(dim=-1).mean()
            if sink:
                loss = loss + 1e-3 * t.stack(sink).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        t.cuda.reset_peak_memory_stats()
        tr = timed(step, 5, a.reps)
        peak = t.cuda.max_memory_allocated() / 2 ** 30
        rows.append({"arm": f"{attn}_{proj}" + ("_receiverlayer" if conv else ""), "eval_ms_8192_median": ev[0], "eval_ms_p10": ev[1], "eval_ms_p90": ev[2],
                     "train_step_ms_2048_median": tr[0], "train_ms_p10": tr[1], "train_ms_p90": tr[2],
                     "train_peak_gib": peak})
        print(rows[-1], flush=True)
        del net, opt
        t.cuda.empty_cache()
    out = os.path.join(V1, "analysis", "latency")
    with open(out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    name = t.cuda.get_device_name()
    lines = [f"GPU {name}, one arm at a time, idle machine, {a.reps} timed repetitions after 5 warm-up; median "
             f"[10th, 90th percentile] in ms. The standard arm runs nn.TransformerEncoderLayer (fused inference "
             f"path in evaluation, nn.MultiheadAttention in training); the other arms and the copy run ReceiverLayer.", "",
             "| arm | evaluation forward, 8,192 points, float32 | training step, batch 2,048, bf16 | peak training GiB |",
             "|---|---|---|---|"]
    for r in rows:
        nm = P.NAME[tuple(r['arm'].split('_')[:2])] + (" (ReceiverLayer copy)" if r["arm"].endswith("layer") else "")
        lines.append(f"| {nm} | {r['eval_ms_8192_median']:.1f} [{r['eval_ms_p10']:.1f}, "
                     f"{r['eval_ms_p90']:.1f}] | {r['train_step_ms_2048_median']:.1f} [{r['train_ms_p10']:.1f}, "
                     f"{r['train_ms_p90']:.1f}] | {r['train_peak_gib']:.2f} |")
    open(out + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["uniform", "latency"])
    ap.add_argument("--runs", default=os.path.join(V1, "runs"))
    ap.add_argument("--cache", default=os.path.join(V1, "raw_cache"))
    ap.add_argument("--reps", type=int, default=30)
    a = ap.parse_args()
    {"uniform": cmd_uniform, "latency": cmd_latency}[a.cmd](a)


if __name__ == "__main__":
    main()
