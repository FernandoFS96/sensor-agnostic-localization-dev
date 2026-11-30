#!/usr/bin/env bash
# B3 / B3-env classical and errors-in-variables on the SAME transits as the learned evaluation (approved
# 21 Nov 2026, notes 13.29): geo_classical_env.py --eval-protocol (eval_calibration.py's transits, donors and
# GPS-noise draws, eval seed 0), n 20 / 30, exact labels and 2 / 5 m noise; per-transit output for paired_cmp.py.
# CPU, beside the GPU training (nice 10).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag/classical_b3_eiv
F3=data/calib_10k/hermite_distinct/processed_delay/geometry_split
F3E=data/calib_env/hermite_distinct/processed_delay/geometry_split
P="--eval-protocol --eval-seeds 0 --n 20 30"
echo "start $(date '+%F %T')"
run() {  # run <threads> <tag> <args...>
  local th=$1 tag=$2; shift 2
  OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th OPENBLAS_NUM_THREADS=$th nice -n 10 $PY -u $L/geo_classical_env.py "$@" \
      --save-per-transit $O/$tag.npz > $L/eivp_$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
run 4 b3_ln0 --data-dir $F3 --fixed-env 1500,49 $P --variants true_env &
run 4 b3_ln2 --data-dir $F3 --fixed-env 1500,49 $P --label-noise 2 --variants true_env,true_env_eiv &
run 4 b3_ln5 --data-dir $F3 --fixed-env 1500,49 $P --label-noise 5 --variants true_env,true_env_eiv &
run 8 b3e_ln0 --data-dir $F3E --raw data/calib_env/hermite_distinct $P --variants full &
run 8 b3e_ln2 --data-dir $F3E --raw data/calib_env/hermite_distinct $P --label-noise 2 --variants full,full_eiv &
run 8 b3e_ln5 --data-dir $F3E --raw data/calib_env/hermite_distinct $P --label-noise 5 --variants full,full_eiv &
wait
echo "=== B3 CLASSICAL EIV DONE $(date '+%F %T') ==="
