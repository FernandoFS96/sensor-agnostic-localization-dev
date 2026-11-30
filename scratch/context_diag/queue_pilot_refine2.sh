#!/usr/bin/env bash
# Relaunch of pilot_geom.py --refine 2 (notes 13.27): the first attempt ran out of GPU memory at start-up;
# training step now backpropagates each pass separately (same gradients, one pass in memory).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python
echo "start $(date '+%F %T')"
$PY -u $L/pilot_geom.py --pool 0 --steps 40000 --refine 2 > $L/pilot_geom_fresh_ref2.log 2>&1
echo "  refine 2 exit $? $(date '+%F %T')"
echo "=== PILOT REFINE2 DONE $(date '+%F %T') ==="
