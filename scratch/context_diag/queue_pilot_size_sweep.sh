#!/usr/bin/env bash
# Size sweep of the pilot estimator (approved 23 Nov 2026, notes 13.29). Reference: d192, 4 point + 2 cross layers
# (4.09 M with the refinement network), est_fresh_ref1_160k_ft30k_out. Each variant gets the reference's exact
# recipe: 160k steps on clean fresh synthetic tasks (lr 3e-4, refine 1), then 30k steps with the real training
# outliers (lr 1e-4, --outliers, --init); seed 0. Two lanes: d120 4+2 | d96 4+2 then d120 2+1. Then the real
# validation transfer check (CPU, least squares skipped: same windows as pilot_transfer_{b3e,b3}.log).
# Selection rule (fixed in advance): the smallest variant within 10% of the reference's median and mean sensor
# error at 40 points on both B3-env and B3 (real validation), 30 points as the tiebreak.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag/pilot
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
echo "start $(date '+%F %T')"
variant() {  # variant <d> <layers> <xlayers>
  local d=$1 l=$2 x=$3 tag=fresh_ref1_160k_d$1_l$2x$3
  $PY -u $L/pilot_geom.py --pool 0 --steps 160000 --refine 1 --d $d --layers $l --xlayers $x --tag $tag \
      > $L/pilot_geom_$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
  $PY -u $L/pilot_geom.py --pool 0 --steps 30000 --refine 1 --lr 1e-4 --d $d --layers $l --xlayers $x \
      --outliers $O/outliers_b3env_train.npz --init $O/est_$tag.pt --tag ${tag}_ft30k_out > $L/pilot_geom_${tag}_ft30k_out.log 2>&1
  echo "  ${tag}_ft30k_out exit $? $(date '+%F %T')"
}
( variant 120 4 2 ) &
( variant 96 4 2; variant 120 2 1 ) &
wait
echo "  TRAINING DONE $(date '+%F %T')"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
for v in d120_l4x2 d96_l4x2 d120_l2x1; do
  $PY $L/pilot_transfer.py --data-dir data/calib_env/hermite_distinct/processed_delay/geometry_split \
      --real $(ck B3E_small_win_geo_warm_r160k_ln5 0) --pilot $O/est_fresh_ref1_160k_${v}_ft30k_out.pt --skip-ls \
      --threads 8 --tag b3e_$v > $L/pilot_transfer_b3e_$v.log 2>&1 &
  $PY $L/pilot_transfer.py --data-dir data/calib_10k/hermite_distinct/processed_delay/geometry_split \
      --real $(ck B3_small_win_geo_warm_r160k_ln5 0) --pilot $O/est_fresh_ref1_160k_${v}_ft30k_out.pt --skip-ls \
      --threads 8 --tag b3_$v > $L/pilot_transfer_b3_$v.log 2>&1 &
done
wait
echo "=== PILOT SIZE SWEEP DONE $(date '+%F %T') ==="
