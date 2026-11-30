#!/usr/bin/env bash
# Chirp B2 finals at 320k (user-approved 29 Nov 2026; notes 29 Nov "tone B2 320k finals done + chirp B2 320k check"):
# context model s1, s2 at 320k (s0 = the check run, reused) and 320k attempts for the gate-closed ablation s0-2 (the
# budget rule: each model at its better validated budget, so the ablation gets the same chance). Starts after the
# 320k tone queue ("=== FINAL320 TONE DONE"; order swapped with the two-candidate queue 29 Nov, user-approved: the main
# tables first).
# Recipe = the check run (queue_final320_tone.sh: SMALL_C + FINC = queue_final_chirp_b2.sh's recipe with 800 epochs,
# warm-up 10); the ablation adds model.spatial.ctx_gate=false, as in the 160k chirp finals.
#   PD_B_lean_win_d192_l6_f2_chirp_r320k_ln5   s1, s2   (lane A; ~6.4 h each when paired)
#   PD_B_nogate_win_d192_l6_f2_chirp_r320k_ln5 s0-2     (lane B; ~4 h each)
# Suite = queue_final_chirp_b2.sh's evaluation block + the same-transit runs (queue_chirp_st_and_tone_peek.sh), tags
# fin320_b2c_*, with the 320k model and the 320k ablation (the 160k ones are in fin_b2c_*, same transits and eval seeds);
# then the paired tests vs LS / EIV (paired_cmp.py, as paired_b2c_eiv.log; context model only, the ablation is not a
# competitor) -> fin320_paired_b2c_eiv.log, and budget_merge.py --bench b2c -> budget_merge_b2c.log.
# DRY=1: write the composed training configs to $DRYDIR and print the commands; no waiting.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
export TQDM_DISABLE=1
CHIRP=data/pathD_chirp/hermite_distinct/processed_delay/geometry_split
# --- the check run's recipe, copied unchanged (queue_final320_tone.sh) ---
SMALL_C="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0 data.context.sample_mode=window
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2"
FINC="training.epochs=800 training.warmup_epochs=10 data.calib_label_noise_m=5"
GATE="model.spatial.ctx_gate=false"
NC=PD_B_lean_win_d192_l6_f2_chirp_r320k_ln5; NA=PD_B_nogate_win_d192_l6_f2_chirp_r320k_ln5
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
tr() {  # tr <exp name> <seed> <overrides...>
  local name=$1 s=$2; shift 2
  if [ -n "$DRY" ]; then
    TRAIN_DD=$CHIRP $L/run_ctxreg_b2_r80k.sh $s $name "$@" --cfg job 2>&1 | grep -v -E "^(start |=== DONE)" > $DRYDIR/${name}_s$s.yaml
    echo "### $name s$s -> $DRYDIR/${name}_s$s.yaml"; return
  fi
  TRAIN_DD=$CHIRP $L/run_ctxreg_b2_r80k.sh $s $name "$@" > $L/train_${name}_s$s.log 2>&1
  echo "  trained $name s$s exit $? $(date '+%F %T')"
}
ev() {  # ev <tag> <extra args> <models...>
  local tag=$1 extra=$2; shift 2
  if [ -n "$DRY" ]; then echo "  eval $tag: $extra"; return; fi
  $PY scripts/eval/eval_calibration.py --data-dir $CHIRP --models "$@" $extra --out-dir $O/$tag > $L/$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
py() {  # py <log> <script and args...>
  local log=$1; shift
  if [ -n "$DRY" ]; then echo "  python $* > $log"; return; fi
  $PY "$@" > $log 2>&1; echo "  $(basename $log .log) exit $? $(date '+%F %T')"
}
suite() {  # queue_final_chirp_b2.sh's evaluation block, tags fin320_b2c_*
  local NEW="new=$(ck $NC 0) new=$(ck $NC 1) new=$(ck $NC 2)"
  local ABL="nogate=$(ck $NA 0) nogate=$(ck $NA 1) nogate=$(ck $NA 2)"
  local REF="small80=$(ck PD_B_lean_win_d192_l6_f2_chirp 0) small80=$(ck PD_B_lean_win_d192_l6_f2_chirp 1)
 C80=$(ck PD_B_ctxreg_attn_lean_chirp_r80k 0) C80=$(ck PD_B_ctxreg_attn_lean_chirp_r80k 1)"
  local E="--ensemble --save-per-transit" sd k tag n
  ev fin320_b2c_n10 "$E --n-ctx 10" $NEW $ABL $REF
  ev fin320_b2c_n1 "$E --n-ctx 1" $NEW $REF
  ev fin320_b2c_n40 "$E --n-ctx 40" $NEW $REF
  for sd in 2 5; do ev fin320_b2c_n10_ln$sd "$E --n-ctx 10 --label-noise $sd" $NEW $REF; done
  ev fin320_b2c_n10_random "--n-ctx 10 --ctx-start random" $NEW $REF
  for k in 3 5 7; do ev fin320_b2c_n10_drop$k "--n-ctx 10 --drop $k" $NEW $ABL $REF; done
  for tag in d0 d3h1 d10h3; do
    ev fin320_b2c_drift_${tag}_n10 "--n-ctx 10 --ctx-data-dir data/drift/pathD_chirp_$tag/hermite_distinct/processed_delay/geometry_split" $NEW $REF
  done
  for n in 1 10 30; do ev fin320_b2c_st_n$n "--n-ctx $n --self-donor --score-after-ctx" $NEW $ABL; done
  py $L/fin320_b2c_controls.log $L/ctx_controls.py --data-dir $CHIRP --models s0=$(ck $NC 0) s1=$(ck $NC 1) s2=$(ck $NC 2) \
     --tag fin320_b2c_controls --conds calib_n10,empty,foreign,perm_y,shift_y10
  py $L/fin320_b2c_intervals.log $L/split_check.py $O/fin320_b2c_n10/per_transit.npz
  [ -n "$DRY" ] && { echo "  (then paired vs LS / EIV and budget_merge)"; return; }
  { $PY $L/paired_cmp.py $O/fin320_b2c_n10/per_transit.npz $O/classical_b2c_eiv/ln0.npz --models new new_ens --variants ls
    for sd in 2 5; do
      $PY $L/paired_cmp.py $O/fin320_b2c_n10_ln$sd/per_transit.npz $O/classical_b2c_eiv/ln$sd.npz --models new new_ens --variants ls eiv
    done; } > $L/fin320_paired_b2c_eiv.log 2>&1; echo "  fin320_paired_b2c_eiv exit $? $(date '+%F %T')"
  py $L/budget_merge_b2c.log $L/budget_merge.py --bench b2c
}

echo "chirp B2 320k finals queue start $(date '+%F %T')${DRY:+ (DRY)}"
if [ -n "$DRY" ]; then
  mkdir -p $DRYDIR; for s in 1 2; do tr $NC $s $SMALL_C $FINC; done; for s in 0 1 2; do tr $NA $s $SMALL_C $FINC $GATE; done
  echo "--- suite"; suite; exit 0
fi
until grep -q "=== FINAL320 TONE DONE" $L/queue_final320_tone.log 2>/dev/null; do
  if ! pgrep -f "[q]ueue_final320_tone.sh" > /dev/null; then
    echo "  the 320k tone queue is not running and printed no DONE marker: starting anyway $(date '+%F %T')"; break; fi
  sleep 600
done
echo "  GPU free, training starts $(date '+%F %T')"
( tr $NC 1 $SMALL_C $FINC; tr $NC 2 $SMALL_C $FINC ) &
( tr $NA 0 $SMALL_C $FINC $GATE; tr $NA 1 $SMALL_C $FINC $GATE; tr $NA 2 $SMALL_C $FINC $GATE ) &
wait
echo "  training done $(date '+%F %T')"
suite
echo "=== FINAL320 CHIRP DONE $(date '+%F %T') ==="
