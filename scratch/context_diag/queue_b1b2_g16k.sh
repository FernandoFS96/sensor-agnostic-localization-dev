#!/usr/bin/env bash
# Relaunch of the B1+B2 full-cell run (approved plan, notes 13.17). The first attempt (queue_b1b2.sh,
# 19 Nov 21:21) died of CUDA out-of-memory within 4 minutes because the synthetic pilot
# (queue_pilot_hybrid.sh, ~9 GB) started in the same minute. This queue waits for the pilot to finish,
# then trains B12_small_win_g16k s0 alone and evaluates it exactly as queue_b1b2.sh's evaluate().
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
FULL=data/b1b2/hermite_distinct/processed/geometry_split
B1=data/pfn10kd/hermite_distinct/processed/geometry_split; B2=data/pathD/hermite_distinct/processed/geometry_split
C16=data/b1b2/cells/g16000_t6
export TQDM_DISABLE=1
LEAN="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0 model.spatial.ctx_attn_layers=[1,2,5,6] data.context.sample_mode=window"
SMALL="$LEAN model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2"
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
train() {  # train <exp> <seed> <cell> <epochs> <warm-up> [overrides]
  local name=$1 s=$2 dd=$3 ep=$4 wu=$5; shift 5
  TRAIN_DD=$dd $L/run_ctxreg_b2_r80k.sh $s $name "$@" training.epochs=$ep training.warmup_epochs=$wu > $L/train_${name}_s$s.log 2>&1
  echo "  trained $name s$s exit $? $(date '+%F %T')"
}
evaluate() {  # same as queue_b1b2.sh
  local tag=$1 MM=$2 CC=$3 st n k d
  for st in first random; do
    $PY scripts/eval/eval_calibration.py --data-dir $FULL --models $MM --n-ctx 10 --ctx-start $st \
        --out-dir $O/${tag}_n10_$st > $L/${tag}_n10_$st.log 2>&1
  done
  for n in 1 40; do
    $PY scripts/eval/eval_calibration.py --data-dir $FULL --models $MM --n-ctx $n --out-dir $O/${tag}_n$n > $L/${tag}_n$n.log 2>&1
  done
  for k in 3 5 7; do
    $PY scripts/eval/eval_calibration.py --data-dir $FULL --models $MM --n-ctx 10 --drop $k \
        --out-dir $O/${tag}_n10_drop$k > $L/${tag}_n10_drop$k.log 2>&1
  done
  for d in B1 B2; do
    $PY scripts/eval/eval_calibration.py --data-dir ${!d} --models $MM --n-ctx 10 \
        --out-dir $O/${tag}_on$d > $L/${tag}_on$d.log 2>&1
  done
  [ -n "$CC" ] && $PY $L/ctx_controls.py --data-dir $FULL --models $CC --tag ${tag}_controls \
      --conds calib_n10,empty,foreign,perm_y,shift_y10 > $L/${tag}_controls.log 2>&1
  echo "  evaluated $tag $(date '+%F %T')"
}
echo "queue start $(date '+%F %T')"
until grep -q "PILOT HYBRID DONE" $L/queue_pilot_hybrid.log 2>/dev/null || ! pgrep -f queue_pilot_hybrid.sh >/dev/null; do sleep 60; done
while pgrep -f "queue_b1b2\.sh" >/dev/null; do sleep 60; done
echo "  GPU free $(date '+%F %T')"
train B12_small_win_g16k 0 $C16 40 2 $SMALL
evaluate b12_g16k "small16=$(ck B12_small_win_g16k 0)" "s0_16k=$(ck B12_small_win_g16k 0)"
echo "=== B1B2 G16K DONE $(date '+%F %T') ==="
