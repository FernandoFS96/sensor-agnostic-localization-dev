#!/usr/bin/env bash
# B3 step 2 pilot (notes 13.13; NOT launched until approved): lean model C with the geometry
# stage (spatial.ctx_geometry=true, model.frame=absolute; 6.63 M), positions NOT given to the
# model (the true ones enter only the auxiliary loss). Seed 0, 20k steps (12 epochs x 1667 on
# the g8000_t10 cell, warm-up 1 epoch); otherwise the B3 step-1 recipe.
# Evaluation: the geometry stage's sensor-position error at 10/20/40/50 calibration points
# (geo_eval.py; classical: 40 consecutive 11.4 m median) and localization at 40 points.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
FULL=data/calib_10k/hermite_distinct/processed_delay/geometry_split
export TRAIN_DD=data/calib_10k/cells/g8000_t10 TQDM_DISABLE=1
LEAN="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0 model.spatial.ctx_attn_layers=[1,2,5,6]"
B3="data.context.min=10 data.context.max=50 data.context.eval=40 training.epochs=12 training.warmup_epochs=1"
GEO="model.frame=absolute model.spatial.ctx_geometry=true"
echo "pilot start $(date '+%F %T')"
$L/run_ctxreg_b2_r80k.sh 0 B3_ctxreg_lean_geo_pilot $LEAN $B3 $GEO > $L/train_B3_ctxreg_lean_geo_pilot_s0.log 2>&1
R=$(ls -d output/hydra/training/*/B3_ctxreg_lean_geo_pilot/seed_0 | tail -1)
$PY $L/geo_eval.py --data-dir $FULL --models pilot=$R/best.pt --tag b3_geo_pilot > $L/b3_geo_pilot.log 2>&1
for n in 10 40; do
  $PY scripts/eval/eval_calibration.py --data-dir $FULL --models pilot=$R/best.pt --n-ctx $n --eval-seeds 0 \
      --out-dir $O/b3_geo_pilot_n$n > $L/b3_geo_pilot_n$n.log 2>&1
done
echo "=== B3 PILOT DONE $(date '+%F %T') ==="
