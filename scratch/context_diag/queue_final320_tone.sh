#!/usr/bin/env bash
# Tone finals at 320k steps (user-approved 27 Nov 2026, notes 27 Nov "320k checks, test protocol"): tone B2 and B1+B2
# retrained with the 160k final recipes (queue_final_tone.sh) and the step count doubled through the epochs, warm-up
# unchanged in steps (B2 400 -> 800 epochs, warm-up 10; B1+B2 80 -> 160, warm-up 2), lr 3e-4 (6e-4 was worse in the
# check). Model (3 seeds; the B2 check run PD_B_lean_win_d192_l6_f2_r320k_ln5 s0 is the same recipe and is seed 0),
# gate-closed ablation (3) and true-environment bound (2), so every compared learned model has the same budget.
# B1 stays at 160k (its validation curves are flat). Plus the chirp B2 320k check (user-approved, same day): the chirp
# B2 final recipe (queue_final_chirp_b2.sh) with 800 epochs, model only, seed 0, against the 160k s0 (as chk320_b2_*).
# Starts when the two-candidate queue prints "=== TWOCAND DONE". Two lanes (never more than two training jobs):
#   lane B: B2 model s2, ablation s1, bound s1 | chirp check + its evaluation | B1+B2 model s1, ablation s0, s2, bound s0
#   lane A: B2 model s1, ablation s0, bound s0, ablation s2 | (waits for lane B's B2 runs) B2 suite | B1+B2 model s0, s2,
#           ablation s1, bound s1 | (waits for lane B's B1+B2 runs) B1+B2 suite, then the MFP paired tests (B2, B1+B2).
# Suites = queue_final_tone.sh's, unchanged, with tags fin320_* (the 160k fin_* results stay as they are).
# DRY=1: write every composed training config (hydra --cfg job) to $DRYDIR and print the commands; no waiting.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
LOG=$L/queue_final320_tone.log
export TQDM_DISABLE=1
# --- final recipes, copied unchanged (queue_final_tone.sh SMALL; queue_final_chirp_b2.sh SMALL + FIN) ---
SMALL="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2 data.context.sample_mode=window
 data.calib_label_noise_m=5"
SMALL_C="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0 data.context.sample_mode=window
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2"
GATE="model.spatial.ctx_gate=false"
BOUND="model.spatial.ctx_gate=false model.spatial.env_input=[h0,hr0,c,c2f,k]"
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
seeds() { local s out=""; for s in $(seq 0 $(($2 - 1))); do out="$out $3=$(ck $1 $s)"; done; echo $out; }
tr() {  # tr <data dir or cell> <exp name> <seed> <overrides...>
  local dd=$1 name=$2 s=$3; shift 3
  if [ -n "$DRY" ]; then
    TRAIN_DD=$dd $L/run_ctxreg_b2_r80k.sh $s $name "$@" --cfg job 2>&1 | grep -v -E "^(start |=== DONE)" > $DRYDIR/${name}_s$s.yaml
    echo "### $name s$s -> $DRYDIR/${name}_s$s.yaml"; return
  fi
  TRAIN_DD=$dd $L/run_ctxreg_b2_r80k.sh $s $name "$@" > $L/train_${name}_s$s.log 2>&1
  echo "  trained $name s$s exit $? $(date '+%F %T')"
}
ev() {  # ev <data dir> <tag> <extra args> <models...>
  local dd=$1 tag=$2 extra=$3; shift 3
  if [ -n "$DRY" ]; then echo "  eval $tag: --data-dir $dd $extra"; return; fi
  $PY scripts/eval/eval_calibration.py --data-dir $dd --models "$@" $extra --out-dir $O/$tag > $L/$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
evm() {  # evm <data dir> <tag> <manifest glob> <extra args> <models...>: with the bound's true environments
  local dd=$1 tag=$2 em=$3 extra=$4; shift 4
  if [ -n "$DRY" ]; then echo "  eval $tag: --data-dir $dd $extra --env-manifests $em"; return; fi
  $PY scripts/eval/eval_calibration.py --data-dir $dd --models "$@" $extra --env-manifests "$em" --out-dir $O/$tag > $L/$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
py() {  # py <log> <script and args...>
  local log=$1; shift
  if [ -n "$DRY" ]; then echo "  python $* > $log"; return; fi
  $PY "$@" > $log 2>&1; echo "  $(basename $log .log) exit $? $(date '+%F %T')"
}
mark() { echo "=== $1 $(date '+%F %T') ==="; }
waitmark() {  # waitmark <marker> <pid of the lane that prints it>
  [ -n "$DRY" ] && return
  until grep -q "=== $1" $LOG; do
    if ! kill -0 $2 2>/dev/null; then echo "  !! lane $2 ended without '$1': continuing $(date '+%F %T')"; return; fi
    sleep 300
  done
}
D2=data/pathD/hermite_distinct/processed/geometry_split; M2="data/pathD/hermite_distinct/_manifest_*.pkl"
N2=PD_B_lean_win_d192_l6_f2_r320k_ln5; A2=PD_B_nogate_win_d192_l6_f2_r320k_ln5; B2=PD_B_bound_win_d192_l6_f2_r320k_ln5
EP2="training.epochs=800 training.warmup_epochs=10"
C12=data/b1b2/cells/g16000_t6; D12=data/b1b2/hermite_distinct/processed/geometry_split; M12="data/b1b2/hermite_distinct/_manifest_*.pkl"
N12=B12_lean_win_d192_l6_f2_r320k_ln5; A12=B12_nogate_win_d192_l6_f2_r320k_ln5; B12=B12_bound_win_d192_l6_f2_r320k_ln5
EP12="training.epochs=160 training.warmup_epochs=2"
CHIRP=data/pathD_chirp/hermite_distinct/processed_delay/geometry_split
NC=PD_B_lean_win_d192_l6_f2_chirp_r320k_ln5; NC160=PD_B_lean_win_d192_l6_f2_chirp_r160k_ln5
FINC="training.epochs=800 training.warmup_epochs=10 data.calib_label_noise_m=5"

suite_b2() {  # queue_final_tone.sh "tone B2" evaluation block, tags fin320_b2_*
  local NEW=$(seeds $N2 3 new) ABL=$(seeds $A2 3 nogate) BND=$(seeds $B2 2 bound)
  local REF="C80=$(ck PD_B_ctxreg_attn_lean_r80k 0) C80=$(ck PD_B_ctxreg_attn_lean_r80k 1) pfn80=$(ck PD_B_pfnset_r80k 0) pfn80=$(ck PD_B_pfnset_r80k 1)"
  local E="--ensemble --save-per-transit" sd k tag n
  evm $D2 fin320_b2_n10 "$M2" "$E --n-ctx 10" $NEW $ABL $BND $REF
  ev $D2 fin320_b2_n1 "$E --n-ctx 1" $NEW $REF
  ev $D2 fin320_b2_n40 "$E --n-ctx 40" $NEW $REF
  for sd in 2 5; do ev $D2 fin320_b2_n10_ln$sd "$E --n-ctx 10 --label-noise $sd" $NEW $REF; done
  ev $D2 fin320_b2_n10_random "--n-ctx 10 --ctx-start random" $NEW $REF
  for k in 3 5 7; do evm $D2 fin320_b2_n10_drop$k "$M2" "--n-ctx 10 --drop $k" $NEW $ABL $BND $REF; done
  for tag in d0 d3h1 d10h3 c3 c10 h1 h3; do
    ev $D2 fin320_b2_drift_${tag}_n10 "--n-ctx 10 --ctx-data-dir data/drift/pathD_$tag/hermite_distinct/processed/geometry_split" $NEW
  done
  for n in 1 10 30; do ev $D2 fin320_b2_st_n$n "--n-ctx $n --self-donor --score-after-ctx" $NEW $ABL; done
  py $L/fin320_b2_controls.log $L/ctx_controls.py --data-dir $D2 --models s0=$(ck $N2 0) s1=$(ck $N2 1) s2=$(ck $N2 2) \
     --tag fin320_b2_controls --conds calib_n10,empty,foreign,perm_y,shift_y10
  py $L/fin320_b2_intervals.log $L/split_check.py $O/fin320_b2_n10/per_transit.npz
}
suite_b12() {  # queue_final_tone.sh "tone B1+B2" evaluation block, tags fin320_b12_*
  local NEW=$(seeds $N12 3 new) ABL=$(seeds $A12 3 nogate) BND=$(seeds $B12 2 bound)
  local REF="small80=$(ck B12_small_win_g16k 0) C80=$(ck B12_lean_win_g8k 0)"
  local E="--ensemble --save-per-transit" sd k n
  evm $D12 fin320_b12_n10 "$M12" "$E --n-ctx 10" $NEW $ABL $BND $REF
  ev $D12 fin320_b12_n1 "$E --n-ctx 1" $NEW $REF
  ev $D12 fin320_b12_n40 "$E --n-ctx 40" $NEW $REF
  for sd in 2 5; do ev $D12 fin320_b12_n10_ln$sd "$E --n-ctx 10 --label-noise $sd" $NEW $REF; done
  ev $D12 fin320_b12_n10_random "--n-ctx 10 --ctx-start random" $NEW $REF
  for k in 3 5 7; do evm $D12 fin320_b12_n10_drop$k "$M12" "--n-ctx 10 --drop $k" $NEW $ABL $BND $REF; done
  for n in 1 10 30; do ev $D12 fin320_b12_st_n$n "--n-ctx $n --self-donor --score-after-ctx" $NEW $ABL; done
  ev $D2 fin320_b12_on_b2_n10 "--ensemble --save-per-transit --n-ctx 10" $NEW $ABL
  ev data/pfn10kd/hermite_distinct/processed/geometry_split fin320_b12_on_b1_n10 "--save-per-transit --n-ctx 10" $NEW $ABL
  py $L/fin320_b12_controls.log $L/ctx_controls.py --data-dir $D12 --models s0=$(ck $N12 0) s1=$(ck $N12 1) s2=$(ck $N12 2) \
     --max-gids 400 --tag fin320_b12_controls --conds calib_n10,empty,foreign,perm_y,shift_y10
  if [ -z "$DRY" ]; then
    { $PY $L/split_check.py $O/fin320_b12_n10/per_transit.npz
      $PY $L/split_check.py --theta 0.1 $O/fin320_b12_on_b1_n10/per_transit.npz; } > $L/fin320_b12_intervals.log 2>&1
  fi
}
check_chirp() {  # as queue_check320.sh's tone block: 320k s0 vs the 160k final s0, same run
  local MC="r320=$(ck $NC 0) r160_s0=$(ck $NC160 0)"
  ev $CHIRP chk320_b2c_n10 "--save-per-transit --n-ctx 10" $MC
  ev $CHIRP chk320_b2c_n1 "--save-per-transit --n-ctx 1" $MC
  ev $CHIRP chk320_b2c_n40 "--save-per-transit --n-ctx 40" $MC
  ev $CHIRP chk320_b2c_n10_ln5 "--save-per-transit --n-ctx 10 --label-noise 5" $MC
  ev $CHIRP chk320_b2c_n10_drop5 "--save-per-transit --n-ctx 10 --drop 5" $MC
}

echo "320k tone finals queue start $(date '+%F %T')${DRY:+ (DRY)}"
if [ -n "$DRY" ]; then
  mkdir -p $DRYDIR
  for s in 1 2; do tr $D2 $N2 $s $SMALL $EP2; done
  for s in 0 1 2; do tr $D2 $A2 $s $SMALL $EP2 $GATE; done
  for s in 0 1; do tr $D2 $B2 $s $SMALL $EP2 $BOUND "data.env_input_manifests='$M2'"; done
  tr $CHIRP $NC 0 $SMALL_C $FINC
  for s in 0 1 2; do tr $C12 $N12 $s $SMALL $EP12; done
  for s in 0 1 2; do tr $C12 $A12 $s $SMALL $EP12 $GATE; done
  for s in 0 1; do tr $C12 $B12 $s $SMALL $EP12 $BOUND "data.env_input_manifests='$M12'"; done
  echo "--- suites"; suite_b2; check_chirp; suite_b12; exit 0
fi
until grep -q "=== TWOCAND DONE" $L/queue_twocand.log 2>/dev/null; do
  if ! pgrep -f "[q]ueue_(twocand|b1mfp_then_twocand).sh" > /dev/null; then
    echo "  the two-candidate queue is not running and printed no DONE marker: starting anyway $(date '+%F %T')"; break; fi
  sleep 600
done
echo "  GPU free, training starts $(date '+%F %T')"
( tr $D2 $N2 2 $SMALL $EP2; tr $D2 $A2 1 $SMALL $EP2 $GATE; tr $D2 $B2 1 $SMALL $EP2 $BOUND "data.env_input_manifests='$M2'"
  mark "LANE B B2 TRAINED"
  tr $CHIRP $NC 0 $SMALL_C $FINC; check_chirp; mark "CHIRP CHECK320 DONE"
  tr $C12 $N12 1 $SMALL $EP12; tr $C12 $A12 0 $SMALL $EP12 $GATE; tr $C12 $A12 2 $SMALL $EP12 $GATE
  tr $C12 $B12 0 $SMALL $EP12 $BOUND "data.env_input_manifests='$M12'"
  mark "LANE B B12 TRAINED" ) &
PB=$!
( tr $D2 $N2 1 $SMALL $EP2; tr $D2 $A2 0 $SMALL $EP2 $GATE; tr $D2 $B2 0 $SMALL $EP2 $BOUND "data.env_input_manifests='$M2'"
  tr $D2 $A2 2 $SMALL $EP2 $GATE
  waitmark "LANE B B2 TRAINED" $PB; suite_b2; mark "TONE B2 320K DONE"
  tr $C12 $N12 0 $SMALL $EP12; tr $C12 $N12 2 $SMALL $EP12; tr $C12 $A12 1 $SMALL $EP12 $GATE
  tr $C12 $B12 1 $SMALL $EP12 $BOUND "data.env_input_manifests='$M12'"
  waitmark "LANE B B12 TRAINED" $PB; suite_b12; mark "TONE B1+B2 320K DONE"
  py $L/mfp_full_paired_b2_320k.log $L/mfp_full_paired.py --bench b2 --fin-prefix fin320
  py $L/mfp_full_paired_b12_320k.log $L/mfp_full_paired.py --bench b12 --fin-prefix fin320 ) &
wait
echo "=== FINAL320 TONE DONE $(date '+%F %T') ==="
