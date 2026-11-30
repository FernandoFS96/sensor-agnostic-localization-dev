#!/usr/bin/env bash
# Approved 20 Nov 2026 (notes 13.19 / 13.20), one job at a time on the GPU (the pilot uses ~9 GB):
#  1. label-noise pilot: pilot_geom.py fresh tasks, 40k steps, calibration-position noise 2 and 5 m per
#     axis in training and test (vs least squares on the same noisy tasks), plus the noise-free estimator
#     (est_fresh.pt) scored on the noisy test sets;
#  2. 160k-step test on tone B2: the 2.57 M model (PD_B_lean_win_d192_l6_f2 settings, window training,
#     80k recipe) with training.epochs=400 instead of 200 (same warm-up of 10 epochs), seed 0, evaluated
#     side by side with the 80k seed 0 exactly as queue_small_confirm.sh.
# Waits for the NVIDIA driver (GPU down after the 20 Nov reboot) and for the noisy test sets.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
TONE=data/pathD/hermite_distinct/processed/geometry_split
export TQDM_DISABLE=1
SMALL="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0 data.context.sample_mode=window
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2"
ckpt() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
echo "queue start $(date '+%F %T')"
until nvidia-smi >/dev/null 2>&1; do sleep 300; done
echo "  GPU available $(date '+%F %T')"
until grep -q "LN TASKS DONE" $L/queue_ln_tasks.log 2>/dev/null; do sleep 60; done
echo "  noisy test sets ready $(date '+%F %T')"
for sd in 2 5; do
  $PY -u $L/pilot_geom.py --pool 0 --steps 40000 --label-noise $sd > $L/pilot_geom_fresh_ln$sd.log 2>&1
  echo "  pilot label noise $sd m exit $? $(date '+%F %T')"
done
$PY -u $L/pilot_geom.py --eval-only $O/pilot/est_fresh.pt --tag fresh_on_noisy --test-noise 2 5 > $L/pilot_geom_fresh_on_noisy.log 2>&1
echo "  noise-free estimator on noisy tasks exit $? $(date '+%F %T')"
echo "  PILOT LN DONE $(date '+%F %T')"
TRAIN_DD=$TONE $L/run_ctxreg_b2_r80k.sh 0 PD_B_lean_win_d192_l6_f2_r160k $SMALL training.epochs=400 \
    > $L/train_PD_B_lean_win_d192_l6_f2_r160k_s0.log 2>&1
echo "  trained PD_B_lean_win_d192_l6_f2_r160k s0 exit $? $(date '+%F %T')"
M="small80=$(ckpt PD_B_lean_win_d192_l6_f2 0) small160=$(ckpt PD_B_lean_win_d192_l6_f2_r160k 0)"
C="s80=$(ckpt PD_B_lean_win_d192_l6_f2 0) s160=$(ckpt PD_B_lean_win_d192_l6_f2_r160k 0)"
tag=b2_small_r160k
for st in first random; do
  $PY scripts/eval/eval_calibration.py --data-dir $TONE --models $M --n-ctx 10 --ctx-start $st --out-dir $O/${tag}_n10_$st > $L/${tag}_n10_$st.log 2>&1
done
for n in 1 40; do
  $PY scripts/eval/eval_calibration.py --data-dir $TONE --models $M --n-ctx $n --out-dir $O/${tag}_n$n > $L/${tag}_n$n.log 2>&1
done
for k in 3 5 7; do
  $PY scripts/eval/eval_calibration.py --data-dir $TONE --models $M --n-ctx 10 --drop $k --out-dir $O/${tag}_n10_drop$k > $L/${tag}_n10_drop$k.log 2>&1
done
$PY $L/ctx_window.py --data-dir $TONE --n 10 --models $C > $L/${tag}_window.log 2>&1
$PY $L/ctx_controls.py --data-dir $TONE --models $C --tag ${tag}_controls --conds calib_n10,empty,foreign,perm_y,shift_y10 > $L/${tag}_controls.log 2>&1
echo "  evaluated $tag $(date '+%F %T')"
echo "=== LN B2LONG DONE $(date '+%F %T') ==="
