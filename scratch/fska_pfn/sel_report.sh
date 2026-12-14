#!/usr/bin/env bash
# Tables of the fix-selection milestone (notes/fska_pfn/selection_b2_results.md): training budget of the six 40k
# arms; paired deployment-level comparisons (scripts/eval/paired_transits.py) of the arms against the 40k softmax,
# the uniform control and fska; of each intervened model against itself (all blocks, then one block at a time);
# fix selectivity of the new arms (attn_selectivity.py). Each part runs when its evaluator outputs exist.
# Writes output/fska_pfn/b2_v2_selection/analysis/*. Usage: scratch/fska_pfn/sel_report.sh
cd /home/fer/tesis/sensor-agnostic-underwater-localization
source scratch/fska_pfn/common_b2.sh
P=output/fska_pfn/b2_v2_selection; O=$P/analysis; V=$P/val; PL=output/fska_pfn/b2_v1/pilot; mkdir -p $O
PT() { local out=$1; shift; "$PY" scripts/eval/paired_transits.py "$@" --out $O/$out > $O/$out.log 2>&1; echo "$out exit $?"; }
have() { for d in "$@"; do [ -f $V/$d/per_transit.npz ] || return 1; done; }
"$PY" - "$PL" "$P" <<'PYEOF' | tee $O/budget.md
import csv, os, re, sys
PL, P = sys.argv[1:]
print("| arm | parameters (context attention) | updates | best epoch | best val MAE (trainer) | mean s/epoch | wall | peak GPU |")
print("|---|---|---|---|---|---|---|---|")
for a, root in (("softmax", PL), ("stationary_rff", PL), ("fska", PL), ("uniform", P), ("paired_offset", P), ("fska_scaled", P)):
    lp = f"{root}/logs/train_{a}.log"
    if not os.path.exists(lp):
        continue
    log = open(lp).read()
    bud = re.search(r"budget: (\d+) epochs x (\d+) updates = (\d+) updates \(batch \d+\), ([\d.]+) min, peak GPU memory ([\d.]+) GiB", log)
    if not bud:
        print(f"| {a} | (running) |"); continue
    rows = list(csv.DictReader(open(f"{root}/train/{a}/seed_0/train_log.csv")))
    best = min(rows, key=lambda r: float(r["val_mae"]))
    params = re.search(r"params=([\d.]+M)", log).group(1)
    ca = re.search(r"context attention: kernel=\w+, \d+ blocks, ([\d.]+M)", log).group(1)
    sec = sum(float(r["sec"]) for r in rows) / len(rows)
    print(f"| {a} | {params} ({ca}) | {bud.group(3)} | {best['epoch']} | {float(best['val_mae']):.3f} m | {sec:.1f} | "
          f"{float(bud.group(4)):.0f} min | {bud.group(5)} GiB |")
PYEOF
ARMS="softmax stationary_rff fska uniform paired_offset fska_scaled softmax320"
if have arms_nominal arms_d0 arms_h1 arms_n0; then
  C=(--cond nominal=$V/arms_nominal d0=$V/arms_d0 h1=$V/arms_h1 n0=$V/arms_n0 --contrast nominal:d0 d0:h1 n0:nominal)
  PT arms_vs_softmax "${C[@]}" --models $ARMS --ref softmax
  PT arms_vs_uniform "${C[@]}" --models $ARMS --ref uniform
  PT arms_vs_fska "${C[@]}" --models fska fska_scaled paired_offset stationary_rff --ref fska
fi
IC=(--contrast nominal:d0 d0:h1)
if have interv_nominal interv_d0 interv_h1; then
  for b in softmax softmax320 fska; do
    PT interv_$b --cond nominal=$V/interv_nominal d0=$V/interv_d0 h1=$V/interv_h1 --models $b ${b}_fixu ${b}_allu --ref $b "${IC[@]}"
  done
fi
if have interv_blocks_nominal interv_blocks_d0 interv_blocks_h1; then
  for b in softmax softmax320 fska; do
    ms="$b"; for m in fixu allu; do for l in 1 2 5 6; do ms="$ms ${b}_${m}_b$l"; done; done
    PT interv_blocks_$b --cond nominal=$V/interv_blocks_nominal d0=$V/interv_blocks_d0 h1=$V/interv_blocks_h1 --models $ms --ref $b "${IC[@]}"
  done
fi
if have interv_arms_nominal interv_arms_d0 interv_arms_h1; then
  for b in stationary_rff paired_offset fska_scaled; do
    PT interv_$b --cond nominal=$V/interv_arms_nominal d0=$V/interv_arms_d0 h1=$V/interv_arms_h1 --models $b ${b}_fixu ${b}_allu --ref $b "${IC[@]}"
  done
fi
if [ "$(grep -l "budget:" $P/logs/train_{uniform,paired_offset,fska_scaled}.log 2>/dev/null | wc -l)" = 3 ] && [ ! -f $O/selectivity_new_arms.csv ]; then
  "$PY" scratch/fska_pfn/attn_selectivity.py --models uniform=$P/train/uniform/seed_0/best.pt \
      paired_offset=$P/train/paired_offset/seed_0/best.pt fska_scaled=$P/train/fska_scaled/seed_0/best.pt \
      --out $O/selectivity_new_arms.csv > $O/selectivity_new_arms.log 2>&1; echo "selectivity exit $?"
fi
for a in paired_offset fska_scaled; do
  f=$P/train/$a/seed_0/spectral_log.csv
  [ -f $f ] && { echo "== $a spectral_log (last epoch)"; head -1 $f; tail -1 $f; }
done > $O/spectral_last.txt
echo "wrote $O"
