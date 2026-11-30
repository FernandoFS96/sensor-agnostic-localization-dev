#!/usr/bin/env bash
# Errors-in-variables classical baseline on real B3 / B3-env with GPS-like calibration-label noise 2 and 5 m
# (approved 20 Nov 2026, notes 13.22), n = 20, 30 calibration points, end to end (localization MAE).
# B3-env: fully classical (positions + environment) and its EIV refinement; B3: environment known.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python
B3=data/calib_10k/hermite_distinct/processed_delay/geometry_split
B3E=data/calib_env/hermite_distinct/processed_delay/geometry_split
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
echo "start $(date '+%F %T')"
for sd in 2 5; do
  nice -n 5 $PY -u $L/geo_classical_env.py --data-dir $B3E --raw data/calib_env/hermite_distinct --n 20 30 --label-noise $sd \
      --variants full,full_eiv > $L/eiv_b3env_ln$sd.log 2>&1 &
  nice -n 5 $PY -u $L/geo_classical_env.py --data-dir $B3 --fixed-env 1500,49 --n 20 30 --label-noise $sd \
      --variants true_env,true_env_eiv > $L/eiv_b3_ln$sd.log 2>&1 &
done
wait
echo "=== EIV REAL DONE $(date '+%F %T') ==="
