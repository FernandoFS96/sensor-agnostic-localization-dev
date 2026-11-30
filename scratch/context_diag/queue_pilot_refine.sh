#!/usr/bin/env bash
# Coarse-to-fine synthetic pilot (approved 20 Nov 2026, notes 13.27): pilot_geom.py --refine 1 and --refine 2,
# fresh tasks, 40k steps x 256, same recipe as est_fresh (single pass: 5.48 m sensor error at 40 points, LS 1.72).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python
echo "start $(date '+%F %T')"
for k in 1 2; do
  $PY -u $L/pilot_geom.py --pool 0 --steps 40000 --refine $k > $L/pilot_geom_fresh_ref$k.log 2>&1
  echo "  refine $k exit $? $(date '+%F %T')"
done
echo "=== PILOT REFINE DONE $(date '+%F %T') ==="
