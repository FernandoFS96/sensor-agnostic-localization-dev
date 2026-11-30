#!/usr/bin/env bash
# Approved 16 November 2026 (notes 13.12): training WITH sensor-position error on tone B2,
# 80k recipe, two runs at a time:
#   PD_B_ctxreg_attn_lean_poserr_r80k  lean attention model C, data.sensor_pos_err_m=6 (s0, s1)
#   PD_B_ctxreg_nogate_poserr_r80k     its gate-closed ablation, same position error (s0, s1)
# plus the third seed of the chirp gate-closed ablation (PD_B_ctxreg_nogate_chirp_r80k s2).
# Evaluation: context controls and 0/3/5/7 sensors lost at true positions, then position
# error 2/5/8 m at 10 context points and 1/40 points at 5 m (evaluation seed 0).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
TONE=data/pathD/hermite_distinct/processed/geometry_split
CHIRP=data/pathD_chirp/hermite_distinct/processed_delay/geometry_split
CONDS=calib_n10,calib_n1,calib_n2,calib_n5,calib_n20,calib_n40,spread10,empty,perm_y,foreign,shift_y10,self_prefix
CP=PD_B_ctxreg_attn_lean_poserr_r80k; NP=PD_B_ctxreg_nogate_poserr_r80k; NC=PD_B_ctxreg_nogate_chirp_r80k
export TQDM_DISABLE=1
poserr_eval() {  # <exp_name> <label> <tag>
  local R0=$(ls -d output/hydra/training/*/$1/seed_0 | tail -1) R1=$(ls -d output/hydra/training/*/$1/seed_1 | tail -1)
  for e in 2 5 8; do
    $PY scripts/eval/eval_calibration.py --data-dir $TONE --models $2=$R0/best.pt $2=$R1/best.pt --pos-err $e --eval-seeds 0 \
        --out-dir $O/${3}_e$e > $L/${3}_e$e.log 2>&1
  done
  for n in 1 40; do
    $PY scripts/eval/eval_calibration.py --data-dir $TONE --models $2=$R0/best.pt $2=$R1/best.pt --pos-err 5 --n-ctx $n --eval-seeds 0 \
        --out-dir $O/${3}_e5_n$n > $L/${3}_e5_n$n.log 2>&1
  done
}
echo "queue start $(date '+%F %T')"
for s in 0 1; do
  $L/run_ctxreg_b2_r80k.sh $s $CP model.spatial.ctx_mode=attn model.spatial.ctx_share=true \
      model.spatial.ctx_pool_layers=0 'model.spatial.ctx_attn_layers=[1,2,5,6]' data.sensor_pos_err_m=6 \
      > $L/train_${CP}_s$s.log 2>&1 &
done
wait
echo "C pair trained $(date '+%F %T')"
# slot A: gate closed with position error s0, then the third chirp ablation seed; slot B: gate closed s1
( $L/run_ctxreg_b2_r80k.sh 0 $NP model.spatial.ctx_gate=false data.sensor_pos_err_m=6 > $L/train_${NP}_s0.log 2>&1
  TRAIN_DD=$CHIRP $L/run_ctxreg_b2_r80k.sh 2 $NC model.spatial.ctx_gate=false > $L/train_${NC}_s2.log 2>&1 ) &
$L/run_ctxreg_b2_r80k.sh 1 $NP model.spatial.ctx_gate=false data.sensor_pos_err_m=6 > $L/train_${NP}_s1.log 2>&1 &
$L/eval_ctxreg_b2.sh $CP b2_ctxreg_lean_poserr_r80k $CONDS > $L/eval_$CP.log 2>&1
poserr_eval $CP lean_pe b2_poserr_trained_lean
echo "=== POSERR LEAN EVAL DONE $(date '+%F %T') ==="
$L/eval_ctxreg_b2.sh $NP b2_ctxreg_nogate_poserr_r80k calib_n10,empty > $L/eval_$NP.log 2>&1   # waits for both seeds
poserr_eval $NP nogate_pe b2_poserr_trained_nogate
echo "=== POSERR NOGATE EVAL DONE $(date '+%F %T') ==="
wait
R2=$(ls -d output/hydra/training/*/$NC/seed_2 | tail -1)
for k in 0 3 5 7; do
  $PY scripts/eval/eval_calibration.py --data-dir $CHIRP --models nogate=$R2/best.pt --drop $k --eval-seeds 0 \
      --out-dir $O/b2c_ctxreg_nogate_r80k_s2_drop$k > $L/b2c_ctxreg_nogate_r80k_s2_drop$k.log 2>&1
done
echo "=== POSERR QUEUE DONE $(date '+%F %T') ==="
