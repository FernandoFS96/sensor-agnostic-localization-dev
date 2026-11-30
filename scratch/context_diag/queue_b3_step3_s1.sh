#!/usr/bin/env bash
# B3 step 3, second seeds (approved 17 November 2026, notes 13.13): same as queue_b3_step3.sh with
# seed 1, side by side:
#   B3_ctxreg_lean_geo_r80k       cold start, seed 1
#   B3_ctxreg_lean_geo_warm_r80k  warm start, seed 1, from the SAME step-1 model as seed 0
#                                 (B3_ctxreg_lean_pe15_r80k s0, the only seed of it): only the geometry
#                                 stage's initialization and the data order differ from seed 0.
# Evaluation as the first pair (tags *_s1), plus geo_tail (with the cross-seed hybrid) per model.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
FULL=data/calib_10k/hermite_distinct/processed_delay/geometry_split
export TRAIN_DD=data/calib_10k/cells/g8000_t10 TQDM_DISABLE=1
LEAN="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0 model.spatial.ctx_attn_layers=[1,2,5,6]"
B3="data.context.min=10 data.context.max=50 data.context.eval=40 training.epochs=48 training.warmup_epochs=3"
GEO="model.frame=absolute model.spatial.ctx_geometry=true"
SRC=$(ls -d $PWD/output/hydra/training/*/B3_ctxreg_lean_pe15_r80k/seed_0 | tail -1)/best.pt
echo "queue start $(date '+%F %T'); warm start from $SRC"
$L/run_ctxreg_b2_r80k.sh 1 B3_ctxreg_lean_geo_r80k $LEAN $B3 $GEO > $L/train_B3_ctxreg_lean_geo_r80k_s1.log 2>&1 &
$L/run_ctxreg_b2_r80k.sh 1 B3_ctxreg_lean_geo_warm_r80k $LEAN $B3 $GEO training.init_from=$SRC > $L/train_B3_ctxreg_lean_geo_warm_r80k_s1.log 2>&1 &
wait
echo "trained $(date '+%F %T')"
RC=$(ls -d output/hydra/training/*/B3_ctxreg_lean_geo_r80k/seed_1 | tail -1)/best.pt
RW=$(ls -d output/hydra/training/*/B3_ctxreg_lean_geo_warm_r80k/seed_1 | tail -1)/best.pt
M="cold=$RC warm=$RW"
$PY $L/geo_eval.py --data-dir $FULL --models $M --tag b3_geo_step3_s1 > $L/b3_geo_step3_s1.log 2>&1
for n in 10 20 40 50; do
  $PY scripts/eval/eval_calibration.py --data-dir $FULL --models $M --n-ctx $n --eval-seeds 0 \
      --out-dir $O/b3_geo_step3_s1_n$n > $L/b3_geo_step3_s1_n$n.log 2>&1
done
for k in 3 5 7; do
  $PY scripts/eval/eval_calibration.py --data-dir $FULL --models $M --n-ctx 40 --drop $k --eval-seeds 0 \
      --out-dir $O/b3_geo_step3_s1_n40_drop$k > $L/b3_geo_step3_s1_n40_drop$k.log 2>&1
done
$PY $L/ctx_controls.py --data-dir $FULL --models $M --max-gids 200 --tag b3_geo_step3_s1_controls \
    --conds calib_n40,empty,perm_y,foreign > $L/b3_geo_step3_s1_controls.log 2>&1
for lbl in cold warm; do
  R=$([ $lbl = cold ] && echo $RC || echo $RW)
  OTHER=$([ $lbl = cold ] && echo $RW || echo $RC)
  $PY $L/geo_diag.py --data-dir $FULL --ckpt $R --n 40 > $L/b3_geo_step3_s1_diag_$lbl.log 2>&1
  $PY $L/geo_tail.py --data-dir $FULL --ckpt $R --swap $OTHER > $L/b3_geo_step3_s1_tail_$lbl.log 2>&1
done
echo "=== B3 STEP3 S1 DONE $(date '+%F %T') ==="
