#!/usr/bin/env bash
# Noisy-label synthetic test sets for the label-noise pilot (approved 20 Nov 2026, notes 13.19):
# label noise 2 and 5 m per axis on the calibration positions, b3env and b3 sets, least squares on the
# noisy positions. CPU only, four jobs in parallel. Ends with a check that geometries, environments
# and ranges equal the noise-free sets.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python
echo "start $(date '+%F %T')"
for st in b3env b3; do for sd in 2 5; do
  OMP_NUM_THREADS=4 $PY -u $L/pilot_tasks.py --set $st --label-noise $sd > $L/pilot_tasks_${st}_ln$sd.log 2>&1 &
done; done
wait
$PY - <<'PY'
import numpy as np
O = "output/eval_paper/context_diag/pilot"
for st in ("b3env", "b3"):
    A = np.load(f"{O}/test_tasks_{st}.npz")
    for sd in (2, 5):
        B = np.load(f"{O}/test_tasks_{st}_ln{sd}.npz")
        same = all(np.array_equal(A[k], B[k]) for k in ("P", "G", "peak", "first", "s", "dz", "idx"))
        d = B["P_obs"] - B["P"]
        print(f"  {st} ln{sd}: base identical {same}, label noise sd {d.std():.3f} m")
PY
echo "=== LN TASKS DONE $(date '+%F %T') ==="
