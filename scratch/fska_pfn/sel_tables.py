"""Compact tables of the fix-selection milestone (notes/fska_pfn/selection_b2_results.md) from the paired_transits.py
outputs in output/fska_pfn/b2_v2_selection/analysis: interventions (all blocks, one block at a time), the six 40k
arms against the softmax and the uniform control, and the fix selectivity. Writes <analysis>/tables.md.

    python scratch/fska_pfn/sel_tables.py [analysis directory]
"""
import csv
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
O = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "output/fska_pfn/b2_v2_selection/analysis")


def load(name):
    p = os.path.join(O, name + ".csv")
    if not os.path.exists(p):
        return None
    return {(r["condition"], r["model"], r["metric"]): r for r in csv.DictReader(open(p))}


def v(T, c, m, k, fmt="{:.2f}", ci=False, sign=False):
    r = T.get((c, m, k))
    if r is None:
        return ""
    f = (lambda x: ("+" if sign and float(x) >= 0 else "") + fmt.format(float(x)))
    s = f(r["value"])
    if ci and r["lo"] != "":
        s += f" [{f(r['lo'])}, {f(r['hi'])}]"
    return s


out = []
# Interventions, all four blocks
rows = []
for base in ("softmax", "softmax320", "fska", "stationary_rff", "paired_offset", "fska_scaled"):
    T = load(f"interv_{base}")
    if T is None:
        continue
    for mod, lab in ((base, "trained weights"), (f"{base}_fixu", "fix_uniform"), (f"{base}_allu", "all_uniform")):
        if mod == base:
            rows.append(f"| {base} | {lab} | {v(T, 'nominal', mod, 'mae_h')} | | {v(T, 'd0', mod, 'mae_h')} | "
                        f"{v(T, 'h1', mod, 'mae_h')} | | {v(T, 'd0:h1', mod, 'change_mae_h', sign=True)} | | "
                        f"{v(T, 'nominal', mod, 'cov90', '{:.3f}')} | {v(T, 'nominal', mod, 'nll_h')} |")
        else:
            rows.append(f"| | {lab} | {v(T, 'nominal', mod, 'mae_h')} | {v(T, 'nominal', mod, 'diff_mae_h', ci=True, sign=True)} | "
                        f"{v(T, 'd0', mod, 'mae_h')} | {v(T, 'h1', mod, 'mae_h')} | {v(T, 'h1', mod, 'diff_mae_h', ci=True, sign=True)} | "
                        f"{v(T, 'd0:h1', mod, 'change_mae_h', sign=True)} | {v(T, 'd0:h1', mod, 'dod_mae_h', ci=True, sign=True)} | "
                        f"{v(T, 'nominal', mod, 'cov90', '{:.3f}')} | {v(T, 'nominal', mod, 'nll_h')} |")
if rows:
    out += ["## Interventions on trained models, all four blocks", "",
            "| model | weights | nominal MAE_h | Δ nominal | d0 | h1 | Δ h1 | h1 − d0 | Δ(h1 − d0) | cov90 nominal | NLL_h nominal |",
            "|---|---|---|---|---|---|---|---|---|---|---|"] + rows + [""]
# One block at a time
rows = []
for base in ("softmax", "softmax320", "fska"):
    T = load(f"interv_blocks_{base}")
    if T is None:
        continue
    for mode in ("fixu", "allu"):
        cells = []
        for l in (1, 2, 5, 6):
            m = f"{base}_{mode}_b{l}"
            cells.append(f"{v(T, 'nominal', m, 'diff_mae_h', sign=True)} / {v(T, 'h1', m, 'diff_mae_h', sign=True)}")
        rows.append(f"| {base} | {'fix_uniform' if mode == 'fixu' else 'all_uniform'} | " + " | ".join(cells) + " |")
if rows:
    out += ["## Interventions one block at a time: Δ MAE_h nominal / h1 (m)", "",
            "| model | weights | block 1 | block 2 | block 5 | block 6 |", "|---|---|---|---|---|---|"] + rows + [""]
# Arms
for ref in ("softmax", "uniform"):
    T = load(f"arms_vs_{ref}")
    if T is None:
        continue
    rows = []
    for m in ("softmax", "stationary_rff", "fska", "uniform", "paired_offset", "fska_scaled", "softmax320"):
        if m == ref:
            dn = dh = dd = dz = "reference"
        else:
            dn = v(T, "nominal", m, "diff_mae_h", ci=True, sign=True)
            dh = v(T, "h1", m, "diff_mae_h", ci=True, sign=True)
            dd = v(T, "d0:h1", m, "dod_mae_h", ci=True, sign=True)
            dz = v(T, "n0", m, "diff_mae_h", ci=True, sign=True)
        rows.append(f"| {m} | {v(T, 'nominal', m, 'mae_h')} | {v(T, 'd0', m, 'mae_h')} | {v(T, 'h1', m, 'mae_h')} | "
                    f"{v(T, 'n0', m, 'mae_h')} | {dn} | {dh} | {v(T, 'd0:h1', m, 'change_mae_h', sign=True)} | {dd} | {dz} | "
                    f"{v(T, 'nominal', m, 'cov90', '{:.3f}')} / {v(T, 'h1', m, 'cov90', '{:.3f}')} | "
                    f"{v(T, 'nominal', m, 'nll_h')} / {v(T, 'h1', m, 'nll_h')} | {v(T, 'nominal', m, 'area90', '{:.0f}')} |")
    out += [f"## 40k arms against {ref}", "",
            "| arm | nominal | d0 | h1 | empty | Δ nominal | Δ h1 | h1 − d0 | Δ(h1 − d0) | Δ empty | cov90 nominal / h1 | "
            "NLL_h nominal / h1 | area90 nominal (m²) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"] + rows + [""]
# Selectivity
sel = []
for f in ("selectivity_pilot_arms.csv", "selectivity_new_arms.csv"):
    p = os.path.join(O, f)
    if os.path.exists(p):
        sel += list(csv.DictReader(open(p)))
if sel:
    out += ["## Fix selectivity (validation, eval draw 0, nominal donors)", "",
            "| model | block | w_dep | w_dep sd across targets | cond. entropy | cond. peak | TV total | TV shared | TV target | target share | top-fix agreement |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sel:
        out.append(f"| {r['model']} | {r['block']} | {float(r['w_dep']):.3f} | {float(r['w_dep_sd']):.3f} | {float(r['cond_ent']):.3f} | "
                   f"{float(r['cond_peak']):.2f} | {float(r['tv_total']):.3f} | {float(r['tv_shared']):.3f} | "
                   f"{float(r['tv_target']):.3f} | {float(r['frac_target']):.3f} | {float(r['top_agree']):.3f} |")
    out.append("")
open(os.path.join(O, "tables.md"), "w").write("\n".join(out))
print("\n".join(out))
