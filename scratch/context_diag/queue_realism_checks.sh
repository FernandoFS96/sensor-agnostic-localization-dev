#!/usr/bin/env bash
# Realism checks on the classical baselines (approved 19 November 2026, notes 13.18).
# Check 1: classical design choices from TRAINING data only (physics_check_train.py, done separately)
#          and sensitivity of fully classical B3-env to the Huber scale: 2.78 (training-derived), 2, 5 m.
# Check 2: GPS-like error on the calibration labels, sd 2 and 5 m per axis (targets exact), for the
#          classical methods and the learned models, all evaluation only:
#          B3-env classical (true positions + environment fitted; fully classical), B3 classical
#          (environment known, positions fitted), chirp B2 classical (layout given, environment fitted);
#          learned: B3-env true-position bound and pe15, B3 bound and warm end-to-end s0/s1, chirp B2 C s0/s1.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 TQDM_DISABLE=1
B3E=data/calib_env/hermite_distinct/processed_delay/geometry_split; B3ER=data/calib_env/hermite_distinct
B3=data/calib_10k/hermite_distinct/processed_delay/geometry_split
B2C=data/pathD_chirp/hermite_distinct/processed_delay/geometry_split
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
echo "start $(date '+%F %T')"
# ---- CPU: classical ------------------------------------------------------------------
for h in 2.78 2 5; do
  nice -n 5 $PY -u $L/geo_classical_env.py --data-dir $B3E --raw $B3ER --n 40 --huber $h --variants full \
      > $L/realism_b3env_huber$h.log 2>&1 &
done
for e in 2 5; do
  nice -n 5 $PY -u $L/geo_classical_env.py --data-dir $B3E --raw $B3ER --n 40 --label-noise $e --variants true_pos,full \
      > $L/realism_b3env_lab$e.log 2>&1 &
done
for e in 0 2 5; do
  nice -n 5 $PY -u $L/geo_classical_env.py --data-dir $B3 --fixed-env 1500,49 --n 40 --label-noise $e --variants true_env \
      > $L/realism_b3_lab$e.log 2>&1 &
done
( for e in 2 5; do
    nice -n 5 $PY -u $L/classical_drop_b2.py --data-dir $B2C --drops 0 --label-noise $e > $L/realism_b2c_lab$e.log 2>&1
  done ) &
# ---- GPU: learned (sequential) --------------------------------------------------------
( for e in 0 2 5; do
    $PY scripts/eval/eval_calibration.py --data-dir $B3E --n-ctx 40 --eval-seeds 0 --label-noise $e \
        --models true=$(ck B3E_small_win_r80k 0) pe15=$(ck B3E_small_win_pe15_r80k 0) \
        --out-dir $O/realism_b3env_lab$e > $L/realism_learned_b3env_lab$e.log 2>&1
    $PY scripts/eval/eval_calibration.py --data-dir $B3 --n-ctx 40 --eval-seeds 0 --label-noise $e \
        --models bound=$(ck B3_ctxreg_lean_r80k 0) warm=$(ck B3_ctxreg_lean_geo_warm_r80k 0) warm=$(ck B3_ctxreg_lean_geo_warm_r80k 1) \
        --out-dir $O/realism_b3_lab$e > $L/realism_learned_b3_lab$e.log 2>&1
    $PY scripts/eval/eval_calibration.py --data-dir $B2C --n-ctx 10 --label-noise $e \
        --models C=$(ck PD_B_ctxreg_attn_lean_chirp_r80k 0) C=$(ck PD_B_ctxreg_attn_lean_chirp_r80k 1) \
        --out-dir $O/realism_b2c_lab$e > $L/realism_learned_b2c_lab$e.log 2>&1
  done; echo "  learned done $(date '+%F %T')" ) &
wait
echo "=== REALISM CHECKS DONE $(date '+%F %T') ==="
