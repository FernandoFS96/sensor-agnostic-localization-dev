#!/usr/bin/env bash
# Label-noise refinement pilot (approved 20 Nov 2026, notes 13.27): pilot_geom.py --refine 1 --label-noise 5,
# fresh tasks, 40k x 256 = est_fresh_ln5 plus one refinement pass; then the paired comparison with
# errors-in-variables on the same synthetic tasks (eiv_pilot.npz).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python
echo "start $(date '+%F %T')"
$PY -u $L/pilot_geom.py --pool 0 --steps 40000 --label-noise 5 --refine 1 > $L/pilot_geom_fresh_ln5_ref1.log 2>&1
echo "  ln5 refine 1 exit $? $(date '+%F %T')"
echo "=== PILOT LN5 REF1 DONE $(date '+%F %T') ==="
