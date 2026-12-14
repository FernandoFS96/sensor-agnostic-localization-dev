"""Compact tables of the token-weight follow-up (notes/fska_pfn/token_weight_b2_results.md) from token_report.sh's
paired_transits.py outputs. Writes <analysis>/<tag>_tables.md.

    python scratch/fska_pfn/token_tables.py [tag: token | token_blocks] [analysis dir]
"""
import csv
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TAG = sys.argv[1] if len(sys.argv) > 1 else "token"
O = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "output/fska_pfn/b2_v3_token/analysis")
SEEDS = (0, 1, 2)


def load(name):
    p = os.path.join(O, name + ".csv")
    return {(r["condition"], r["model"], r["metric"]): r for r in csv.DictReader(open(p))} if os.path.exists(p) else None


def f(r, fmt="{:+.2f}", ci=True):
    if r is None:
        return "–"
    g = lambda x: fmt.format(float(x))
    return g(r["value"]) + (f" [{g(r['lo'])}, {g(r['hi'])}]" if ci and r["lo"] != "" else "")


out = []
T = load(f"{TAG}_vs_softmax")
models = []
if T:
    models = list(dict.fromkeys(k[1] for k in T))
    out += ["## Variants (MAE_h in m; mean over 3 training seeds per target, 400 validation deployments)", "",
            "| variant | nominal | d0 | h1 | Δ nominal vs softmax | Δ h1 vs softmax | h1 − d0 | cov90 nominal / h1 | "
            "NLL_h nominal / h1 | 90% area nominal (m²) | nominal per seed (s0 / s1 / s2) |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        g = lambda c, k, fmt="{:.2f}": f(T.get((c, m, k)), fmt, ci=False)
        seeds = " / ".join(g("nominal", f"mae_h_seed{s}") for s in SEEDS)
        out.append(f"| {m} | {g('nominal', 'mae_h')} | {g('d0', 'mae_h')} | {g('h1', 'mae_h')} | "
                   f"{f(T.get(('nominal', m, 'diff_mae_h'))) if m != 'softmax' else 'ref'} | "
                   f"{f(T.get(('h1', m, 'diff_mae_h'))) if m != 'softmax' else 'ref'} | "
                   f"{f(T.get(('d0:h1', m, 'change_mae_h')), ci=False)} | "
                   f"{g('nominal', 'cov90', '{:.3f}')} / {g('h1', 'cov90', '{:.3f}')} | "
                   f"{g('nominal', 'nll_h')} / {g('h1', 'nll_h')} | {g('nominal', 'area90', '{:.0f}')} | {seeds} |")
    out.append("")

PAIRS = [("fixu", "pass"), ("fixu", "passrest"), ("fixu", "passdiag"),
         ("pass", "const"), ("passrest", "const"), ("passdiag", "const")]
if TAG == "token_blocks" and models:
    PAIRS = []
    for l in (1, 2, 5, 6):
        for a, b in (("softmax", f"fixu_b{l}"), (f"fixu_b{l}", f"passrest_b{l}"), (f"fixu_b{l}", f"passdiag_b{l}"),
                     (f"passrest_b{l}", f"const_b{l}"), (f"passdiag_b{l}", f"const_b{l}")):
            if a in models and b in models:
                PAIRS.append((a, b))
rows = []
for a, b in PAIRS:
    P = load(f"{TAG}_vs_{a}")
    if P is None or ("nominal", b, "diff_mae_h") not in P:
        continue
    per = []
    for c in ("nominal", "h1"):
        vals = []
        for s in SEEDS:
            Q = load(f"{TAG}_vs_{a}_s{s}")
            vals.append(f(Q.get((c, b, "diff_mae_h")), ci=False) if Q else "–")
        per.append(" / ".join(vals))
    rows.append(f"| {a} → {b} | {f(P.get(('nominal', b, 'diff_mae_h')))} | {f(P.get(('d0', b, 'diff_mae_h')))} | "
                f"{f(P.get(('h1', b, 'diff_mae_h')))} | {f(P.get(('d0:h1', b, 'dod_mae_h')))} | "
                f"{f(P.get(('nominal', b, 'diff_nll_h')))} | {f(P.get(('nominal', b, 'diff_cov90')), '{:+.3f}')} | "
                f"{f(P.get(('nominal', b, 'diff_area90')), '{:+.0f}')} | {per[0]} | {per[1]} |")
if rows:
    out += ["## Direct comparisons (B − A, paired by deployment; negative = B better)", "",
            "| A → B | Δ MAE_h nominal | Δ d0 | Δ h1 | Δ(h1 − d0) | Δ NLL_h nominal | Δ cov90 nominal | Δ area nominal (m²) | "
            "Δ nominal per seed | Δ h1 per seed |", "|---|---|---|---|---|---|---|---|---|---|"] + rows + [""]
open(os.path.join(O, f"{TAG}_tables.md"), "w").write("\n".join(out))
print("\n".join(out))
