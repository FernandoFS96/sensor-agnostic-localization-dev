"""How far the learned frequency flows of the FSKA pilot moved from the identity (notes/fska_pfn/pilot_b2_results.md).

Per context-attention block, on the saved evaluation draw z (heads x pairs x 2 dh): RMS(w - z) / RMS(z), RMS(w), the
mean log determinant, and the mean over heads and dimensions of |corr(a_d, b_d)| across the m pairs, i.e. the linear
pairing between the two frequencies of a pair (independent pairs give about sqrt(2 / pi) / sqrt(m - 1) = 0.143 at m = 32).

    python scratch/fska_pfn/flow_shift.py [run directory with <arm>/seed_0/best.pt]
"""
import sys, torch as t
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
os.chdir(ROOT)
import eval_suite as E
RUN = sys.argv[1] if len(sys.argv) > 1 else "output/fska_pfn/b2_v1/pilot/train"
for arm in ("stationary_rff", "fska"):
    b = E.load_model(f"{RUN}/{arm}/seed_0/best.pt", "cpu")
    for k, blk in b["model"].ctx_attn.items():
        with t.no_grad():
            z = blk.eval_noise.float()
            w, ld = blk.flow(z)
        dh = z.shape[-1] // 2
        a, bb = w[..., :dh], w[..., dh:]
        ac, bc = a - a.mean(1, keepdim=True), bb - bb.mean(1, keepdim=True)
        corr = (ac * bc).mean(1) / (ac.std(1) * bc.std(1) + 1e-12)
        print(f"{arm:14s} block {int(k)+1}: |w-z|/|z| {float((w-z).pow(2).mean().sqrt() / z.pow(2).mean().sqrt()):.3f}  "
              f"rms w {float(w.pow(2).mean().sqrt()):.3f}  mean |corr(a,b)| {float(corr.abs().mean()):.3f}  "
              f"logdet mean {float(ld.mean()):+.3f}")
