#!/usr/bin/env bash
# B1+B2 training plan (approved 19 November 2026, notes 13.17). Tone, unseen layouts x unseen
# environments, sensor positions known. 80k recipe (batch 48, lr 3e-4 cosine), window calibration
# context, as the B2 confirmation round.
#   subset cell g8000_t6 (48 000 transits; 1000 steps/epoch -> 80 epochs, warm-up 4):
#     B12_small_win_g8k   2.57 M model           s0, s1
#     B12_nogate_win_g8k  its gate-closed ablation s0, s1
#     B12_lean_win_g8k    C (6.10 M)              s0
#   full cell g16000_t6 (96 000 transits; 2000 steps/epoch -> 40 epochs, warm-up 2), run alone (memory):
#     B12_small_win_g16k  2.57 M model           s0   (data-scaling check)
#   references: true-environment bound (regressor_env.py, regressor given the true environment, s0);
#     MFP with the environment fitted from the 10 calibration points (b2_focal.py + b2_mfp.py, 800 deployments).
# GPU slots: one while B3-env's 160k bound trains (queue_b3env_step2.sh), two afterwards.
# Evaluation on the B1+B2 held-out split, plus the same checkpoints on B1 and B2 (cross-evaluation).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag; M=scripts/eval/mfp
FULL=data/b1b2/hermite_distinct/processed/geometry_split; RAW=data/b1b2/hermite_distinct
B1=data/pfn10kd/hermite_distinct/processed/geometry_split; B2=data/pathD/hermite_distinct/processed/geometry_split
C8=data/b1b2/cells/g8000_t6; C16=data/b1b2/cells/g16000_t6; CACHE=output/eval_paper/baselines/b1b2_cache
export TQDM_DISABLE=1
LEAN="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0 model.spatial.ctx_attn_layers=[1,2,5,6] data.context.sample_mode=window"
SMALL="$LEAN model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2"
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
train() {  # train <exp> <seed> <cell> <epochs> <warm-up> [overrides]
  local name=$1 s=$2 dd=$3 ep=$4 wu=$5; shift 5
  TRAIN_DD=$dd $L/run_ctxreg_b2_r80k.sh $s $name "$@" training.epochs=$ep training.warmup_epochs=$wu > $L/train_${name}_s$s.log 2>&1
  echo "  trained $name s$s exit $? $(date '+%F %T')"
}
bound() {
  until grep -q "extract done" $L/b1b2_extract.log 2>/dev/null; do sleep 60; done
  $PY $L/regressor_env.py --cache $CACHE --seed 0 --data-dir $FULL --raw-root $RAW --out-dir output/eval_paper/baselines/b1b2 \
      > $L/b1b2_bound_env_s0.log 2>&1
  echo "  trained true-environment bound exit $? $(date '+%F %T')"
}
pool=()
reap() { local a=() p; for p in "${pool[@]}"; do kill -0 $p 2>/dev/null && a+=($p); done; pool=("${a[@]}"); }
nslots() { if grep -q "trained bound r160k" $L/queue_b3env_step2.log 2>/dev/null || ! pgrep -f queue_b3env_step2.sh >/dev/null; then echo 2; else echo 1; fi; }
wait_slot() { while :; do reap; [ ${#pool[@]} -lt $(nslots) ] && return; sleep 60; done; }

echo "queue start $(date '+%F %T')"
until grep -q "cells ready" scratch/gen_b1b2/cells.log 2>/dev/null; do sleep 30; done
echo "  cells ready $(date '+%F %T')"
# CPU: regressor feature cache, then MFP focalization (independent of the GPU slots)
( $PY -u scripts/eval/acoustic_regressor.py extract --cache $CACHE --data-dir $FULL > $L/b1b2_extract.log 2>&1
  echo "extract done $(date '+%F %T')" >> $L/b1b2_extract.log
  nice -n 5 $PY -u $M/b2_focal.py --data-root $RAW --n 800 --procs 24 --out b1b2_focal.npz > $L/b1b2_focal_fit.log 2>&1
  $PY -u $M/b2_mfp.py --env focal --focal b1b2_focal.npz --data-dir $FULL --n 800 --tag "B1+B2, focal env" > $L/b1b2_mfp_focal.log 2>&1
  echo "  MFP done $(date '+%F %T')" ) &
MFP_PID=$!
until grep -q "trained step 2" $L/queue_b3env_step2.log 2>/dev/null || ! pgrep -f queue_b3env_step2.sh >/dev/null; do sleep 60; done
echo "  GPU free of B3-env step 2 $(date '+%F %T')"
wait_slot; train B12_small_win_g8k 0 $C8 80 4 $SMALL & pool+=($!)
wait_slot; train B12_nogate_win_g8k 0 $C8 80 4 $SMALL model.spatial.ctx_gate=false & pool+=($!)
wait_slot; train B12_small_win_g8k 1 $C8 80 4 $SMALL & pool+=($!)
wait_slot; train B12_nogate_win_g8k 1 $C8 80 4 $SMALL model.spatial.ctx_gate=false & pool+=($!)
wait_slot; train B12_lean_win_g8k 0 $C8 80 4 $LEAN & pool+=($!)
wait_slot; bound & pool+=($!)
for p in "${pool[@]}"; do wait $p; done; pool=()
echo "  subset runs and bound trained $(date '+%F %T')"

evaluate() {  # evaluate <tag> <label=ckpt list for eval_calibration> <label=ckpt list for controls>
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
MM="small=$(ck B12_small_win_g8k 0) small=$(ck B12_small_win_g8k 1) nogate=$(ck B12_nogate_win_g8k 0) nogate=$(ck B12_nogate_win_g8k 1) C=$(ck B12_lean_win_g8k 0)"
CC="s0=$(ck B12_small_win_g8k 0) s1=$(ck B12_small_win_g8k 1) C=$(ck B12_lean_win_g8k 0)"
evaluate b12_g8k "$MM" "$CC" &
EVAL_PID=$!
train B12_small_win_g16k 0 $C16 40 2 $SMALL
wait $EVAL_PID
evaluate b12_g16k "small16=$(ck B12_small_win_g16k 0)" "s0_16k=$(ck B12_small_win_g16k 0)"
wait $MFP_PID
echo "=== B1B2 QUEUE DONE $(date '+%F %T') ==="
