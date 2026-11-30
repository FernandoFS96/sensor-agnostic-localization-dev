#!/usr/bin/env bash
# Long synthetic pilot (approved 22 Nov 2026, notes 13.29): does the learned sensor-calibration floor keep falling
# with 4x the steps? pilot_geom.py fresh tasks, exact labels, 160k steps x 256 (est_fresh: 40k), --refine 1 (its
# first pass is the single-pass estimator, gradients separate, so both curves come from one run). Alone on the GPU.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python
echo "start $(date '+%F %T')"
$PY -u $L/pilot_geom.py --pool 0 --steps 160000 --refine 1 --tag fresh_ref1_160k > $L/pilot_geom_fresh_ref1_160k.log 2>&1
echo "  exit $? $(date '+%F %T')"
echo "=== PILOT 160K DONE $(date '+%F %T') ==="
