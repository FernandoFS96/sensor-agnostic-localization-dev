#!/usr/bin/env bash
# B3 step 1 (approved 17 November 2026, notes 13.13). Lean model C GIVEN the true sensor
# positions, side by side:
#   B3_ctxreg_lean_r80k       upper bound
#   B3_ctxreg_lean_pe15_r80k  trained with sensor-position error (sd ~ U(0, 15) m per sample)
# Data: cell data/calib_10k/cells/g8000_t10 (8000 layouts x 10 transits = 80 000 transits;
# validation 1000 layouts x 10 transits). Recipe = the 80k recipe: 48 per batch -> 1667 steps
# per epoch, 48 epochs = 80k steps, lr 3e-4, warm-up 3 epochs (5k steps), cosine, no early
# stopping; calibration context 10 to 50 consecutive points of another transit, validation at 40.
# Evaluation (full held-out split, val + test): context curve 10/20/40/50, position error
# 0/5/10/15/20 m at 40 points, context controls.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
FULL=data/calib_10k/hermite_distinct/processed_delay/geometry_split
export TRAIN_DD=data/calib_10k/cells/g8000_t10 TQDM_DISABLE=1
LEAN="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0 model.spatial.ctx_attn_layers=[1,2,5,6]"
B3="data.context.min=10 data.context.max=50 data.context.eval=40 training.epochs=48 training.warmup_epochs=3"
echo "queue start $(date '+%F %T')"
$L/run_ctxreg_b2_r80k.sh 0 B3_ctxreg_lean_r80k $LEAN $B3 > $L/train_B3_ctxreg_lean_r80k_s0.log 2>&1 &
$L/run_ctxreg_b2_r80k.sh 0 B3_ctxreg_lean_pe15_r80k $LEAN $B3 data.sensor_pos_err_m=15 > $L/train_B3_ctxreg_lean_pe15_r80k_s0.log 2>&1 &
wait
echo "trained $(date '+%F %T')"
R1=$(ls -d output/hydra/training/*/B3_ctxreg_lean_r80k/seed_0 | tail -1)
R2=$(ls -d output/hydra/training/*/B3_ctxreg_lean_pe15_r80k/seed_0 | tail -1)
M="true=$R1/best.pt pe15=$R2/best.pt"
for n in 10 20 40 50; do
  $PY scripts/eval/eval_calibration.py --data-dir $FULL --models $M --n-ctx $n --eval-seeds 0 \
      --out-dir $O/b3_step1_n$n > $L/b3_step1_n$n.log 2>&1
done
for e in 5 10 15 20; do
  $PY scripts/eval/eval_calibration.py --data-dir $FULL --models $M --n-ctx 40 --pos-err $e --eval-seeds 0 \
      --out-dir $O/b3_step1_n40_e$e > $L/b3_step1_n40_e$e.log 2>&1
done
$PY $L/ctx_controls.py --data-dir $FULL --models $M --max-gids 200 --tag b3_step1_controls \
    --conds calib_n40,calib_n10,empty,perm_y,foreign > $L/b3_step1_controls.log 2>&1
echo "=== B3 STEP1 DONE $(date '+%F %T') ==="
