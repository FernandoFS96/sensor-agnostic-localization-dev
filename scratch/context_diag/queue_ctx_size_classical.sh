#!/usr/bin/env bash
# Classical methods vs number of calibration points (19 November 2026, evaluation only, CPU; notes 13.18):
#   B3      positions fitted, environment known (1500 m/s, dz 49): 10, 20, 30, 50 points (40 exists: 3.51)
#   B3-env  fully classical and true positions + environment fitted: 20, 30 points (10: 193 / 3.02, 40: 4.42 / 2.92)
#   chirp B2 layout given, environment fitted, exact model protocol: 1, 2, 5 points (10: 1.42)
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
B3=data/calib_10k/hermite_distinct/processed_delay/geometry_split
B3E=data/calib_env/hermite_distinct/processed_delay/geometry_split
B2C=data/pathD_chirp/hermite_distinct/processed_delay/geometry_split
echo "start $(date '+%F %T')"
nice -n 5 $PY -u $L/geo_classical_env.py --data-dir $B3 --fixed-env 1500,49 --n 10 20 --variants true_env > $L/ctxsize_b3_a.log 2>&1 &
nice -n 5 $PY -u $L/geo_classical_env.py --data-dir $B3 --fixed-env 1500,49 --n 30 50 --variants true_env > $L/ctxsize_b3_b.log 2>&1 &
nice -n 5 $PY -u $L/geo_classical_env.py --data-dir $B3E --raw data/calib_env/hermite_distinct --n 20 30 --variants true_pos,full > $L/ctxsize_b3env.log 2>&1 &
( for k in 1 2 5; do nice -n 5 $PY -u $L/classical_drop_b2.py --data-dir $B2C --drops 0 --n-ctx $k > $L/ctxsize_b2c_n$k.log 2>&1; done ) &
wait
echo "=== CTX SIZE CLASSICAL DONE $(date '+%F %T') ==="
