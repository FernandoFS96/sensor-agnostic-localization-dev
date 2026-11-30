#!/usr/bin/env bash
# Quantization-aware classical baselines on every chirp benchmark (approved 24 Nov 2026, notes 13.31, open issue 5).
# The chirp peak ranges are matched-filter tap indices on a 4.99 m grid (error uniform over one cell), so the
# Gaussian least-squares baselines use the wrong noise model; quant_lik.py fits the right one on training data
# (output/eval_paper/context_diag/quant/prm_*.json). Same transits, donors, noise draws and lost sensors as the
# learned evaluations (classical_drop_b2.py: eval seeds 0,1,2; geo_classical_env.py --eval-protocol: eval seed 0).
# Every run also recomputes the least-squares variants (a reproduction check against the earlier files).
# Four CPU lanes at nice 10 (below the MFP at nice 5 and the GPU training at nice 0).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag/quant
B2C=data/pathD_chirp/hermite_distinct/processed_delay/geometry_split; B2R=data/pathD_chirp/hermite_distinct
F3=data/calib_10k/hermite_distinct/processed_delay/geometry_split
F3E=data/calib_env/hermite_distinct/processed_delay/geometry_split; F3ER=data/calib_env/hermite_distinct
mkdir -p $O
echo "start $(date '+%F %T')"
b2() {  # b2 <tag> <args...>
  local tag=$1; shift
  QL_PROCS=6 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 10 $PY -u $L/classical_drop_b2.py --data-dir $B2C \
      --raw $B2R --box $O/prm_b2c.json "$@" --save-per-transit $O/$tag.npz > $L/quant_$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
g3() {  # g3 <threads> <tag> <args...>
  local th=$1 tag=$2; shift 2
  QL_PROCS=6 OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th OPENBLAS_NUM_THREADS=$th nice -n 10 $PY -u $L/geo_classical_env.py \
      --eval-protocol --eval-seeds 0 "$@" --save-per-transit $O/$tag.npz > $L/quant_$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
B3="--data-dir $F3 --fixed-env 1500,49 --box $O/prm_b3.json"
B3E="--data-dir $F3E --raw $F3ER --box $O/prm_b3e.json"
( b2 b2c_ln0 --drops 0 3 5 7
  b2 b2c_ln5 --drops 0 --label-noise 5 --eiv
  b2 b2c_ln2 --drops 0 --label-noise 2 --eiv
  b2 b2c_n1 --drops 0 --n-ctx 1
  b2 b2c_n40 --drops 0 --n-ctx 40
  for tag in d3h1 d10h3; do
    b2 b2c_drift_$tag --drops 0 --ctx-data-dir data/drift/pathD_chirp_$tag/hermite_distinct/processed_delay/geometry_split
  done
  echo "  lane B2 done $(date '+%F %T')" ) &
( g3 4 b3_ln0 $B3 --n 20 30 40 50 --variants true_env
  g3 4 b3_ln5 $B3 --n 20 30 --label-noise 5 --variants true_env,true_env_eiv
  g3 4 b3_ln2 $B3 --n 20 30 --label-noise 2 --variants true_env,true_env_eiv
  for k in 3 5; do g3 4 b3_drop$k $B3 --n 30 --drop $k --variants true_env; done
  echo "  lane B3 done $(date '+%F %T')" ) &
( g3 6 b3e_ln0_n30 $B3E --n 30 --variants true_pos,full
  g3 6 b3e_ln5_n30 $B3E --n 30 --label-noise 5 --variants full,full_eiv
  g3 6 b3e_drop3 $B3E --n 30 --drop 3 --variants full
  g3 6 b3e_ln0_n20 $B3E --n 20 --variants full
  echo "  lane B3-env a done $(date '+%F %T')" ) &
( g3 6 b3e_ln0_n40 $B3E --n 40 --variants true_pos,full
  g3 6 b3e_ln2_n30 $B3E --n 30 --label-noise 2 --variants full,full_eiv
  g3 6 b3e_drop5 $B3E --n 30 --drop 5 --variants full
  g3 6 b3e_ln0_n50 $B3E --n 50 --variants full
  echo "  lane B3-env b done $(date '+%F %T')" ) &
wait
echo "=== QUANT CLASSICAL DONE $(date '+%F %T') ==="
