"""Attention weights across receivers in the four arms of the FSKA receiver pilot on tone B1
(notes/fska_pfn/receiver_b1_pilot.md, 9 Dec 2026).

For each arm (trained checkpoint in --runs) and layer: the normalized entropy of the attention weights over the 11
valid keys (readout + 10 receivers; 1 = uniform) and the peak weight x 11 (1 = uniform), averaged over heads and over
the first --points validation points, separately for the readout query and for the receiver queries, plus the
readout's weight on itself. Evaluation mode, float32; the spectral arms use their stored evaluation draw. Weights do
not show how values are used; read them with the paired localization results.

    python scratch/fska_pfn/b1_receiver_attn.py --out output/fska_pfn/b1_receiver_v1/analysis/attention.csv
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch as t

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import acoustic_regressor as AR                                              # noqa: E402
from src.models.receiver_attn import ReceiverLayer                            # noqa: E402

ARMS = [("softmax", "learned"), ("softmax", "fixed"), ("fska", "learned"), ("fska", "fixed")]


def stats(A):
    """A (B, H, S, S) weights, all keys valid -> dict of means over batch and heads."""
    S = A.size(-1)
    ent = -(A.clamp_min(1e-30) * A.clamp_min(1e-30).log()).sum(-1) / np.log(S)        # (B, H, S)
    peak = A.amax(-1) * S
    return {"ent_readout": float(ent[:, :, 0].mean()), "peak_readout": float(peak[:, :, 0].mean()),
            "ent_receivers": float(ent[:, :, 1:].mean()), "peak_receivers": float(peak[:, :, 1:].mean()),
            "readout_self": float(A[:, :, 0, 0].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(ROOT, "output/fska_pfn/b1_receiver_v1/runs"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "output/fska_pfn/b1_receiver_v1/raw_cache"))
    ap.add_argument("--points", type=int, default=8192)
    ap.add_argument("--out", default=os.path.join(ROOT, "output/fska_pfn/b1_receiver_v1/analysis/attention.csv"))
    A = ap.parse_args()
    dev = t.device("cuda" if t.cuda.is_available() else "cpu")
    D = AR.load_pool(A.cache, "val", "raw", dev, fdev=t.device("cpu"))
    nsp = argparse.Namespace(pos_err=0.0, frame="centroid", aug="rot")
    pos, feat, _, _ = AR.batch(D, t.arange(A.points, device=dev), nsp, train=False)
    rows = []
    for attn, proj in ARMS:
        args = argparse.Namespace(encoder="set", pos_code="raw", d=256, layers=6, loss="euclid", tokenizer="mlp",
                                  no_ffn=False, summary="readout", attn=attn, proj=proj, spectral_pairs=32,
                                  spectral_flow_depth=3, spectral_flow_hidden=32, spectral_eval_seed=173,
                                  value_seed=0, seed=0)
        net = AR.Net(args, 201, 10)
        net.load_state_dict(t.load(os.path.join(A.runs, f"acoustic_raw_b1rx_{attn}_{proj}.pt"), map_location="cpu"),
                            strict=True)
        net.to(dev).eval()
        caught = []
        if isinstance(net.body.enc, t.nn.TransformerEncoder):
            # Layer by layer, as SensorSetRegressor.forward (the fused eval path would bypass a hook on self_attn)
            body = net.body
            with t.no_grad():
                h = body.inp(t.cat([pos / AR.SCALE, feat], -1))
                h = t.cat([body.cls.expand(len(h), -1, -1), h], 1)
                for lay in body.enc.layers:
                    x = lay.norm1(h)
                    caught.append(lay.self_attn(x, x, x, need_weights=True, average_attn_weights=False)[1].float())
                    h = lay(h)
        else:
            for lay in net.body.enc:
                lay.attn.keep_weights = True
            hs = [lay.register_forward_hook(lambda m, i, o: caught.append(m.attn.last["weights"].float()))
                  for lay in net.body.enc]
            with t.no_grad():
                net(pos, feat)
            for h in hs:
                h.remove()
        for li, W in enumerate(caught):
            r = {"attn": attn, "proj": proj, "layer": li + 1}
            r.update(stats(W))
            rows.append(r)
            print(f"  {attn:7s} {proj:7s} layer {li + 1}: " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()
                                                                           if isinstance(v, float)), flush=True)
    os.makedirs(os.path.dirname(A.out), exist_ok=True)
    with open(A.out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {A.out}")


if __name__ == "__main__":
    main()
