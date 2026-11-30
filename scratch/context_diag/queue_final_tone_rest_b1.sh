#!/usr/bin/env bash
# Lane B1 of queue_final_tone_rest.sh, run two trainings at a time (user-approved 26 Nov 2026). That script's lane B1
# (still waiting, nothing started) and its parent were stopped; its lane T (B1+B2, PID $1) continues and writes to the
# same log. Two streams draw the six B1 trainings (lean s0-2, then ablation s0-2) from one shared list: stream A starts
# when the B3 lane has finished (the original lane B1 condition), stream B when lane T has finished, so at most two GPU
# jobs run at any time, as before. Then the B1 suite, unchanged. Prints "=== FINAL TONE DONE" (the marker
# queue_check320.sh waits for) only when B1 and lane T are both done. Commands copied by line range from
# queue_final_tone_rest.sh (header lines 8-32, lane B1 lines 69-71 and 74-85). Log: appended to queue_final_tone.log.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
export TQDM_DISABLE=1
SMALL="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2 data.context.sample_mode=window
 data.calib_label_noise_m=5"
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
tr() {  # tr <data dir or cell> <exp name> <seed> <overrides...>
  local dd=$1 name=$2 s=$3; shift 3
  TRAIN_DD=$dd $L/run_ctxreg_b2_r80k.sh $s $name "$@" > $L/train_${name}_s$s.log 2>&1
  echo "  trained $name s$s exit $? $(date '+%F %T')"
}
ev() {  # ev <data dir> <tag> <extra args> <models...>
  local dd=$1 tag=$2 extra=$3; shift 3
  $PY scripts/eval/eval_calibration.py --data-dir $dd --models "$@" $extra --out-dir $O/$tag > $L/$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
evm() {  # evm <data dir> <tag> <manifest glob> <extra args> <models...>: with the bound's true environments
  local dd=$1 tag=$2 em=$3 extra=$4; shift 4
  $PY scripts/eval/eval_calibration.py --data-dir $dd --models "$@" $extra --env-manifests "$em" --out-dir $O/$tag > $L/$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
seeds() { local s out=""; for s in $(seq 0 $(($2 - 1))); do out="$out $3=$(ck $1 $s)"; done; echo $out; }
GATE="model.spatial.ctx_gate=false"
BOUND="model.spatial.ctx_gate=false model.spatial.env_input=[h0,hr0,c,c2f,k]"
PIDT=$1
echo "B1 two-stream queue start $(date '+%F %T') (lane T PID $PIDT continues)"
  D1=data/pfn10kd/hermite_distinct/processed/geometry_split
  N=CL_B_lean_win_d192_l6_f2_r160k_ln5_th01; A=CL_B_nogate_win_d192_l6_f2_r160k_ln5_th01
  EP="training.epochs=320 training.warmup_epochs=8 data.thetas=[0.1]"
CNT=$L/b1_pool.cnt; echo 0 > $CNT
take() { ( flock 9; local i; i=$(cat $CNT); echo $((i + 1)) > $CNT; echo $i ) 9> $CNT.lock; }
job() { if [ $1 -lt 3 ]; then tr $D1 $N $1 $SMALL $EP; else tr $D1 $A $(($1 - 3)) $SMALL $EP $GATE; fi; }
stream() { local i; echo "  B1 stream $1 start $(date '+%F %T')"; while i=$(take); [ $i -lt 6 ]; do job $i; done
  echo "  B1 stream $1 end $(date '+%F %T')"; }
( until grep -q "FINAL B3 PILOT DONE" $L/queue_final_b3_pilot.log 2>/dev/null || ! pgrep -f "[q]ueue_final_b3_rest.sh" > /dev/null; do
    sleep 600; done
  stream A ) &
( until grep -q "=== TONE B1+B2 DONE" $L/queue_final_tone.log || ! kill -0 $PIDT 2>/dev/null; do sleep 600; done
  stream B ) &
wait
  NEW=$(seeds $N 3 new); ABL=$(seeds $A 3 nogate)
  REF="attn80=$(ck CL_B_ctxreg_attn_r80k 0) attn80=$(ck CL_B_ctxreg_attn_r80k 1) nogate80=$(ck CL_B_ctxreg_nogate_r80k 0) nogate80=$(ck CL_B_ctxreg_nogate_r80k 1)"
  E="--ensemble --save-per-transit"
  ev $D1 fin_b1_n10 "$E --n-ctx 10" $NEW $ABL $REF
  ev $D1 fin_b1_n40 "$E --n-ctx 40" $NEW $ABL
  for k in 3 5 7; do ev $D1 fin_b1_n10_drop$k "--n-ctx 10 --drop $k --save-per-transit" $NEW $ABL; done
  $PY $L/ctx_controls.py --data-dir $D1 --models s0=$(ck $N 0) s1=$(ck $N 1) s2=$(ck $N 2) --max-gids 400 --tag fin_b1_controls \
      --conds calib_n10,empty,foreign,perm_y,shift_y10 > $L/fin_b1_controls.log 2>&1
  echo "  fin_b1_controls exit $? $(date '+%F %T')"
  for f in fin_b1_n10 fin_b1_n40 fin_b1_n10_drop3 fin_b1_n10_drop5 fin_b1_n10_drop7; do
    $PY $L/split_check.py --theta 0.1 $O/$f/per_transit.npz
  done > $L/fin_b1_intervals.log 2>&1
  echo "=== TONE B1 DONE $(date '+%F %T') ==="
until grep -q "=== TONE B1+B2 DONE" $L/queue_final_tone.log; do
  if ! kill -0 $PIDT 2>/dev/null && ! grep -q "=== TONE B1+B2 DONE" $L/queue_final_tone.log; then
    echo "  lane T ended without its DONE marker: no FINAL marker $(date '+%F %T')"; exit 1; fi
  sleep 300
done
echo "=== FINAL TONE DONE $(date '+%F %T') ==="
