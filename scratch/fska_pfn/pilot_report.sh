#!/usr/bin/env bash
# Tables of the FSKA validation pilot (queue_pilot_b2.sh outputs; notes/fska_pfn): budget per arm, paired deployment-level
# comparison against the budget-matched softmax (nominal, d0, h1; changes d0 -> h1 and nominal -> d0), calibration
# dependence (no fixes, foreign donors; n0 with nominal vs h1 donors must be identical), last.pt vs best.pt, and the
# uniformity of the context-attention weights. Writes $P/analysis/*. Usage: scratch/fska_pfn/pilot_report.sh
cd /home/fer/tesis/sensor-agnostic-underwater-localization
source scratch/fska_pfn/common_b2.sh
P=$RUNS/pilot; O=$P/analysis; mkdir -p $O
A320=output/hydra/training/2026-11-27/PD_B_lean_win_d192_l6_f2_r320k_ln5/seed_0/best.pt
ARMS="softmax stationary_rff fska"
"$PY" - "$P" $ARMS <<'EOF' | tee $O/budget.md
import csv, re, sys
P, arms = sys.argv[1], sys.argv[2:]
print("| arm | parameters (context attention) | epochs x updates | best epoch | best val MAE (trainer) | mean s/epoch | wall | peak GPU |")
print("|---|---|---|---|---|---|---|---|")
for a in arms:
    log = open(f"{P}/logs/train_{a}.log").read()
    rows = list(csv.DictReader(open(f"{P}/train/{a}/seed_0/train_log.csv")))
    best = min(rows, key=lambda r: float(r["val_mae"]))
    params = re.search(r"params=([\d.]+M)", log).group(1)
    ca = re.search(r"context attention: kernel=\w+, \d+ blocks, ([\d.]+M)", log).group(1)
    bud = re.search(r"budget: (\d+) epochs x (\d+) updates = (\d+) updates \(batch \d+\), ([\d.]+) min, peak GPU memory ([\d.]+) GiB", log)
    sec = sum(float(r["sec"]) for r in rows) / len(rows)
    print(f"| {a} | {params} ({ca}) | {bud.group(1)} x {bud.group(2)} = {bud.group(3)} | {best['epoch']} | "
          f"{float(best['val_mae']):.3f} m | {sec:.1f} | {float(bud.group(4)):.0f} min | {bud.group(5)} GiB |")
EOF
"$PY" scripts/eval/paired_transits.py --cond nominal=$P/val/nominal d0=$P/val/d0 h1=$P/val/h1 \
    --models softmax stationary_rff fska softmax320 --ref softmax --contrast nominal:d0 d0:h1 \
    --out $O/paired_drift > $O/paired_drift.log 2>&1; echo "paired_drift exit $?"
"$PY" scripts/eval/paired_transits.py --cond nominal=$P/val/nominal n0=$P/val/n0_nominal n0_h1=$P/val/n0_h1 \
    foreign=$P/val/foreign --models softmax stationary_rff fska softmax320 --ref softmax \
    --contrast n0:nominal nominal:foreign n0:n0_h1 --out $O/paired_context > $O/paired_context.log 2>&1
echo "paired_context exit $?"
"$PY" scripts/eval/paired_transits.py --cond best=$P/val/nominal last=$P/val/nominal_last \
    --models softmax stationary_rff fska --ref softmax --contrast best:last --out $O/paired_last > $O/paired_last.log 2>&1
echo "paired_last exit $?"
"$PY" scratch/fska_pfn/attn_entropy.py --models softmax=$P/train/softmax/seed_0/best.pt \
    stationary_rff=$P/train/stationary_rff/seed_0/best.pt fska=$P/train/fska/seed_0/best.pt softmax320=$A320 \
    --out $O/attn_entropy.csv > $O/attn_entropy.log 2>&1; echo "attn_entropy exit $?"
for a in stationary_rff fska; do echo "== $a spectral_log (last epoch)"; head -1 $P/train/$a/seed_0/spectral_log.csv; tail -1 $P/train/$a/seed_0/spectral_log.csv; done > $O/spectral_last.txt
echo "wrote $O"
