#!/usr/bin/env bash
# B3-env step 1 (approved 18 November 2026, notes 13.16). The 2.57 M model (d192 l6 f2, lean C
# layout) GIVEN the true sensor positions, side by side:
#   B3E_small_win_r80k       upper bound (compare: classical, true positions + environment fitted, 2.92 m)
#   B3E_small_win_pe15_r80k  trained with sensor-position error (sd ~ U(0, 15) m per sample),
#                            the warm start for step 2 (positions estimated by the model)
# Data: cell data/calib_env/cells/g16000_t20 (16 000 deployments x 20 transits = 320 000 transits;
# validation 2000 deployments x 10 transits). Recipe = the 80k recipe: 48 per batch -> 6667 steps
# per epoch, 12 epochs = 80k steps, lr 3e-4, warm-up 1 epoch (6.7k steps), cosine, no early
# stopping; window calibration context: 10 to 50 consecutive points of another transit from a
# random start; validation at 40.
# Evaluation (held-out split, val + test): 10/20/40/50 points from the first point, 40 from a
# random start, position error 5/10/15/20 m at 40 points, context controls.
# Decision rule for step 2 (agreed 18 November): step 2 = the model estimating positions, 1 seed;
# within ~0.5 m of fully classical (4.42 m) -> 5 seeds and both sizes; 6 m or worse -> stop.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
FULL=data/calib_env/hermite_distinct/processed_delay/geometry_split
export TRAIN_DD=data/calib_env/cells/g16000_t20 TQDM_DISABLE=1
SMALL="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2 data.context.sample_mode=window"
B3E="data.context.min=10 data.context.max=50 data.context.eval=40 training.epochs=12 training.warmup_epochs=1"
echo "queue start $(date '+%F %T')"
$L/run_ctxreg_b2_r80k.sh 0 B3E_small_win_r80k $SMALL $B3E > $L/train_B3E_small_win_r80k_s0.log 2>&1 &
$L/run_ctxreg_b2_r80k.sh 0 B3E_small_win_pe15_r80k $SMALL $B3E data.sensor_pos_err_m=15 > $L/train_B3E_small_win_pe15_r80k_s0.log 2>&1 &
wait
echo "trained $(date '+%F %T')"
R1=$(ls -d output/hydra/training/*/B3E_small_win_r80k/seed_0 | tail -1)
R2=$(ls -d output/hydra/training/*/B3E_small_win_pe15_r80k/seed_0 | tail -1)
M="true=$R1/best.pt pe15=$R2/best.pt"
for n in 10 20 40 50; do
  $PY scripts/eval/eval_calibration.py --data-dir $FULL --models $M --n-ctx $n --eval-seeds 0 \
      --out-dir $O/b3env_step1_n$n > $L/b3env_step1_n$n.log 2>&1
done
$PY scripts/eval/eval_calibration.py --data-dir $FULL --models $M --n-ctx 40 --ctx-start random --eval-seeds 0 \
    --out-dir $O/b3env_step1_n40_random > $L/b3env_step1_n40_random.log 2>&1
for e in 5 10 15 20; do
  $PY scripts/eval/eval_calibration.py --data-dir $FULL --models $M --n-ctx 40 --pos-err $e --eval-seeds 0 \
      --out-dir $O/b3env_step1_n40_e$e > $L/b3env_step1_n40_e$e.log 2>&1
done
$PY $L/ctx_controls.py --data-dir $FULL --models $M --max-gids 200 --tag b3env_step1_controls \
    --conds calib_n40,calib_n10,empty,perm_y,foreign > $L/b3env_step1_controls.log 2>&1
echo "=== B3ENV STEP1 DONE $(date '+%F %T') ==="
