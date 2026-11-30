#!/usr/bin/env bash
# Size sweep of model C on B2 tone with window calibration training (approved 18 November 2026,
# notes 13.14). One seed, 80k recipe, data.context.sample_mode=window
# (training and validation contexts: consecutive points of another transit from a random start).
#   d256 l6 f4  6.10 M   = C; also the B2 window test against the prefix-trained C (s0, s1)
#   d256 l6 f2  4.52 M   narrower feed-forward
#   d256 l4 f4  4.52 M   shallower (context attention at layers 1-4), same size as f2
#   d192 l6 f4  3.46 M
#   d192 l6 f2  2.57 M
#   d128 l6 f4  1.56 M
# Three pairs side by side (a large with a small model). Evaluation per run: 10 calibration points
# from the donor's first point and from a random start (eval seeds 0,1,2), sensors lost 3/5/7
# (first point); plus the prefix-trained C seeds with a random start, for the window comparison.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
DD=data/pathD/hermite_distinct/processed/geometry_split
export TQDM_DISABLE=1
BASE="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0 data.context.sample_mode=window"
A6="model.spatial.ctx_attn_layers=[1,2,5,6]"; A4="model.spatial.set_layers=4 model.spatial.ctx_attn_layers=[1,2,3,4]"
declare -A CFG=(
  [d256_l6_f4]="$A6 model.spatial.set_d_model=256 model.spatial.set_ffn_mult=4"
  [d256_l6_f2]="$A6 model.spatial.set_d_model=256 model.spatial.set_ffn_mult=2"
  [d256_l4_f4]="$A4 model.spatial.set_d_model=256 model.spatial.set_ffn_mult=4"
  [d192_l6_f4]="$A6 model.spatial.set_d_model=192 model.spatial.set_ffn_mult=4"
  [d192_l6_f2]="$A6 model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2"
  [d128_l6_f4]="$A6 model.spatial.set_d_model=128 model.spatial.set_ffn_mult=4"
)
run() { $L/run_ctxreg_b2_r80k.sh 0 PD_B_lean_win_$1 $BASE ${CFG[$1]} > $L/train_PD_B_lean_win_$1_s0.log 2>&1; }
echo "sweep start $(date '+%F %T')"
for pair in "d256_l6_f4 d128_l6_f4" "d256_l6_f2 d192_l6_f2" "d256_l4_f4 d192_l6_f4"; do
  set -- $pair; run $1 & run $2 & wait
  echo "pair $pair trained $(date '+%F %T')"
done
M=""
for k in d256_l6_f4 d256_l6_f2 d256_l4_f4 d192_l6_f4 d192_l6_f2 d128_l6_f4; do
  M="$M $k=$(ls -d output/hydra/training/*/PD_B_lean_win_$k/seed_0 | tail -1)/best.pt"
done
P0=output/hydra/training/2026-11-16/PD_B_ctxreg_attn_lean_r80k
for st in first random; do
  $PY scripts/eval/eval_calibration.py --data-dir $DD --models $M --n-ctx 10 --ctx-start $st \
      --out-dir $O/b2_size_sweep_n10_$st > $L/b2_size_sweep_n10_$st.log 2>&1
done
for k in 3 5 7; do
  $PY scripts/eval/eval_calibration.py --data-dir $DD --models $M --n-ctx 10 --drop $k \
      --out-dir $O/b2_size_sweep_n10_drop$k > $L/b2_size_sweep_n10_drop$k.log 2>&1
done
$PY scripts/eval/eval_calibration.py --data-dir $DD --models prefixC=$P0/seed_0/best.pt prefixC=$P0/seed_1/best.pt \
    --n-ctx 10 --ctx-start random --out-dir $O/b2_prefixC_n10_random > $L/b2_prefixC_n10_random.log 2>&1
$PY $L/ctx_window.py --data-dir $DD --n 10 $(echo $M | sed 's/^/--models /') > $L/b2_size_sweep_window.log 2>&1
echo "=== B2 SIZE SWEEP DONE $(date '+%F %T') ==="
