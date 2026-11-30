#!/usr/bin/env bash
# Matched classical with sensors lost on B3 / B3-env (approved 24 Nov 2026, notes 13.30): geo_classical_env.py
# --eval-protocol --drop k (eval_calibration.py's transits, donors and lost sensors, eval seed 0), 30 calibration
# points, exact labels, k = 3 / 5; B3 positions fitted with the known environment (true_env), B3-env fully classical
# (full). Per-transit files for paired_cmp.py --drop k against the learned pfin_*_n30_drop* runs. CPU, nice 10.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag/classical_b3_eiv
F3=data/calib_10k/hermite_distinct/processed_delay/geometry_split
F3E=data/calib_env/hermite_distinct/processed_delay/geometry_split
P="--eval-protocol --eval-seeds 0 --n 30"
echo "start $(date '+%F %T')"
run() {  # run <threads> <tag> <args...>
  local th=$1 tag=$2; shift 2
  OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th OPENBLAS_NUM_THREADS=$th nice -n 10 $PY -u $L/geo_classical_env.py "$@" \
      --save-per-transit $O/$tag.npz > $L/eivp_$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T'): $(grep -E 'FULLY|positions fitted, true' $L/eivp_$tag.log | cut -c1-200)"
}
for k in 3 5; do
  run 3 b3_ln0_drop$k --data-dir $F3 --fixed-env 1500,49 $P --variants true_env --drop $k &
  run 5 b3e_ln0_drop$k --data-dir $F3E --raw data/calib_env/hermite_distinct $P --variants full --drop $k &
done
wait
echo "=== B3 CLASSICAL DROP DONE $(date '+%F %T') ==="
