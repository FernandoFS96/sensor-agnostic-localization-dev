#!/usr/bin/env bash
# Synthetic calibration pilot + hybrid check (approved 19 November 2026, notes 13.19). GPU work starts
# when the B1+B2 subset runs are done (the full-cell run then trains alone, leaving one GPU slot).
#   hybrid: our B3-env localizers fed the classical sensor estimates (hybrid_b3env.py)
#   pilot:  learned sensor calibration vs least squares on identical synthetic tasks (pilot_geom.py),
#           40k steps x 256 tasks in three regimes: fresh tasks (about 10^7 draws), fixed sets of 10^6 and 10^5
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
echo "queue start $(date '+%F %T')"
until grep -q "subset runs and bound trained" $L/queue_b1b2.log 2>/dev/null || ! pgrep -f queue_b1b2.sh >/dev/null; do sleep 120; done
echo "  GPU slot free $(date '+%F %T')"
$PY $L/hybrid_b3env.py --models pe15=$(ck B3E_small_win_pe15_r80k 0) bound80k=$(ck B3E_small_win_r80k 0) bound160k=$(ck B3E_small_win_r160k 0) \
    > $L/hybrid_b3env.log 2>&1
echo "  hybrid done $(date '+%F %T')"
for p in 0 1000000 100000; do
  $PY -u $L/pilot_geom.py --pool $p --steps 40000 > $L/pilot_geom_pool$p.log 2>&1
  echo "  pilot pool $p done $(date '+%F %T')"
done
echo "=== PILOT HYBRID DONE $(date '+%F %T') ==="
