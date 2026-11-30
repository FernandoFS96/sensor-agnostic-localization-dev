#!/usr/bin/env bash
# B3-env step 2 (approved 19 November 2026, notes 13.16): the 2.57 M model with the geometry stage
# (sensor positions NOT given; estimated from the calibration points), warm start from the step-1
# model trained with position error (B3E_small_win_pe15_r80k s0), TWICE the step-1 budget at the
# user's request (step-1 runs still improved at their last epoch): 24 epochs x 6667 steps = 160k
# steps, warm-up 1 epoch, lr 3e-4 cosine, window calibration context 10-50 points, validation at 40.
#   B3E_small_win_geo_warm_r160k  s0, s1 (side by side)
# then the true-position bound at the same budget, to see whether longer training closes its gap
# to classical with true positions (2.92 m; 80k bound 3.39 m):
#   B3E_small_win_r160k           s0
# Evaluation: geometry error (geo_eval), localization at 10/20/30/40/50 points and 40 from a random
# start, sensors lost 3/5/7 at 40, context controls, geometry-vs-localizer split (geo_diag).
# Compare: fully classical 4.42 m (40 points; 30: see ctxsize_b3env.log, 20: 25.6, 10: 193).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
FULL=data/calib_env/hermite_distinct/processed_delay/geometry_split
export TRAIN_DD=data/calib_env/cells/g16000_t20 TQDM_DISABLE=1
SMALL="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2 data.context.sample_mode=window"
B3E="data.context.min=10 data.context.max=50 data.context.eval=40 training.epochs=24 training.warmup_epochs=1"
GEO="model.frame=absolute model.spatial.ctx_geometry=true"
SRC=$(ls -d $PWD/output/hydra/training/*/B3E_small_win_pe15_r80k/seed_0 | tail -1)/best.pt
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
echo "queue start $(date '+%F %T'); warm start from $SRC"
for s in 0 1; do
  $L/run_ctxreg_b2_r80k.sh $s B3E_small_win_geo_warm_r160k $SMALL $B3E $GEO training.init_from=$SRC \
      > $L/train_B3E_small_win_geo_warm_r160k_s$s.log 2>&1 &
done
wait
echo "trained step 2 $(date '+%F %T')"
G0=$(ck B3E_small_win_geo_warm_r160k 0); G1=$(ck B3E_small_win_geo_warm_r160k 1)
$L/run_ctxreg_b2_r80k.sh 0 B3E_small_win_r160k $SMALL $B3E > $L/train_B3E_small_win_r160k_s0.log 2>&1 &
BOUND_PID=$!
$PY $L/geo_eval.py --data-dir $FULL --models s0=$G0 s1=$G1 --ns 10,20,30,40,50 --tag b3env_geo_step2 > $L/b3env_geo_step2.log 2>&1
for n in 10 20 30 40 50; do
  $PY scripts/eval/eval_calibration.py --data-dir $FULL --models warm=$G0 warm=$G1 --n-ctx $n --eval-seeds 0 \
      --out-dir $O/b3env_geo_step2_n$n > $L/b3env_geo_step2_n$n.log 2>&1
done
$PY scripts/eval/eval_calibration.py --data-dir $FULL --models warm=$G0 warm=$G1 --n-ctx 40 --ctx-start random --eval-seeds 0 \
    --out-dir $O/b3env_geo_step2_n40_random > $L/b3env_geo_step2_n40_random.log 2>&1
for k in 3 5 7; do
  $PY scripts/eval/eval_calibration.py --data-dir $FULL --models warm=$G0 warm=$G1 --n-ctx 40 --drop $k --eval-seeds 0 \
      --out-dir $O/b3env_geo_step2_n40_drop$k > $L/b3env_geo_step2_n40_drop$k.log 2>&1
done
$PY $L/ctx_controls.py --data-dir $FULL --models s0=$G0 s1=$G1 --max-gids 200 --tag b3env_geo_step2_controls \
    --conds calib_n40,calib_n10,empty,perm_y,foreign > $L/b3env_geo_step2_controls.log 2>&1
for s in 0 1; do
  $PY $L/geo_diag.py --data-dir $FULL --ckpt $(ck B3E_small_win_geo_warm_r160k $s) --n 40 > $L/b3env_geo_step2_diag_s$s.log 2>&1
done
echo "evaluated step 2 $(date '+%F %T')"
wait $BOUND_PID
echo "trained bound r160k $(date '+%F %T')"
B=$(ck B3E_small_win_r160k 0)
for n in 10 20 40 50; do
  $PY scripts/eval/eval_calibration.py --data-dir $FULL --models bound160=$B --n-ctx $n --eval-seeds 0 \
      --out-dir $O/b3env_bound160_n$n > $L/b3env_bound160_n$n.log 2>&1
done
$PY $L/ctx_controls.py --data-dir $FULL --models bound160=$B --max-gids 200 --tag b3env_bound160_controls \
    --conds calib_n40,calib_n10,empty,perm_y,foreign > $L/b3env_bound160_controls.log 2>&1
echo "=== B3ENV STEP2 DONE $(date '+%F %T') ==="
