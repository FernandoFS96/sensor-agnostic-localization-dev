#!/usr/bin/env bash
# Two-candidate geometry head, remaining seeds (user-approved 28 Nov 2026; notes 28 Nov "two-candidate test done"; an
# add-on, not the basis of the main tables). Starts after the chirp B2 320k finals ("=== FINAL320 CHIRP DONE"; order
# swapped 29 Nov, user-approved: the main tables first).
# Recipe = queue_final_b3_pilot.sh's b3() / b3e() (same warm starts B3_small_win_pe15_r80k s0 / B3E_small_win_pe15_r80k s0
# for every seed, same cells, epochs, label noise) with the two-candidate estimator of the test
# (pilot/est_fresh_ref1_160k_d96_l4x2_ft30k_out_mix2_ft60k.pt, shared by all seeds, as the finals share theirs) and
# model.spatial.geo_pilot_mix=2: exactly queue_twocand.sh's b3() for the B3 seeds.
#   B3     B3_small_win_pilot96mix2_warm_r160k_ln5_det s1-4 (s0 = the test run)
#   B3-env B3E_small_win_pilot96mix2_warm_r160k_ln5_det s0-4
# Two lanes. lane B: B3 s2, s4 | B3-env s0, s2, s4.  lane A: B3 s1, s3 | (waits for lane B's B3 runs) B3 suite | B3-env s1,
# s3 | (waits for lane B's B3-env runs) B3-env suite.
# Suites = queue_final_b3_pilot.sh's (eval seed 0), tags mfin_<b3|b3e>_*, labels mix2 (5 seeds) and fin (the pilot finals,
# 5 seeds, same run), then: paired vs the matched LS / EIV (mfin_paired_<b>.log), straight-track breakdown
# (straight_mix2_<b>.log), geometry sd per seed (fail_diag/learned_geo_mix2_<b>.npz) and the extend-when-flagged rule
# (extend_mix2_<b>.log).
# DRY=1: write the composed training configs to $DRYDIR and print the commands; no waiting.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
LOG=$L/queue_mix2_b3.log; C=$O/classical_b3_eiv
F3=data/calib_10k/hermite_distinct/processed_delay/geometry_split
F3E=data/calib_env/hermite_distinct/processed_delay/geometry_split
export TQDM_DISABLE=1
# --- the finals' recipe, copied unchanged (queue_final_b3_pilot.sh) ---
SMALL="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2 data.context.sample_mode=window"
CTX="data.context.min=10 data.context.max=50 data.context.eval=40"
GEO="model.frame=absolute model.spatial.ctx_geometry=true"
LN="data.calib_label_noise_m=5"
MIXEST=$PWD/$O/pilot/est_fresh_ref1_160k_d96_l4x2_ft30k_out_mix2_ft60k.pt
PIL="model.spatial.geo_type=pilot model.spatial.geo_pilot_d=96 model.spatial.geo_pilot_layers=4 model.spatial.geo_pilot_xlayers=2
 model.spatial.geo_pilot_init=$MIXEST model.spatial.geo_detach=true model.spatial.geo_pilot_mix=2"
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
NM3=B3_small_win_pilot96mix2_warm_r160k_ln5_det; NME=B3E_small_win_pilot96mix2_warm_r160k_ln5_det
NF3=B3_small_win_pilot96_warm_r160k_ln5_det;     NFE=B3E_small_win_pilot96_warm_r160k_ln5_det
SRC3=$PWD/$(ck B3_small_win_pe15_r80k 0); SRCE=$PWD/$(ck B3E_small_win_pe15_r80k 0)
tr() {  # tr <train cell> <exp name> <seed> <overrides...>
  local dd=$1 name=$2 s=$3; shift 3
  if [ -n "$DRY" ]; then
    TRAIN_DD=$dd $L/run_ctxreg_b2_r80k.sh $s $name "$@" --cfg job 2>&1 | grep -v -E "^(start |=== DONE)" > $DRYDIR/${name}_s$s.yaml
    echo "### $name s$s -> $DRYDIR/${name}_s$s.yaml"; return
  fi
  TRAIN_DD=$dd $L/run_ctxreg_b2_r80k.sh $s $name "$@" > $L/train_${name}_s$s.log 2>&1
  echo "  trained $name s$s exit $? $(date '+%F %T')"
}
b3()  { tr data/calib_10k/cells/g8000_t10 $NM3 $1 $SMALL $CTX training.epochs=96 training.warmup_epochs=3 $GEO $LN training.init_from=$SRC3 $PIL; }
b3e() { tr data/calib_env/cells/g16000_t20 $NME $1 $SMALL $CTX training.epochs=24 training.warmup_epochs=1 $GEO $LN training.init_from=$SRCE $PIL; }
ev() {  # ev <data dir> <tag> <extra args> <models...>
  local dd=$1 tag=$2 extra=$3; shift 3
  if [ -n "$DRY" ]; then echo "  eval $tag: --data-dir $dd --eval-seeds 0 $extra"; return; fi
  $PY scripts/eval/eval_calibration.py --data-dir $dd --models "$@" --eval-seeds 0 $extra --out-dir $O/$tag > $L/$tag.log 2>&1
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
suite() {  # suite b3|b3e: queue_final_b3_pilot.sh's evaluation block, then the add-on analyses
  local b=$1 F N NF V0 V geo s n sd k t MIX="" FIN="" GS=""
  if [ $b = b3e ]; then F=$F3E; N=$NME; NF=$NFE; V0="full"; V="full full_eiv"; geo="30,40"
  else F=$F3; N=$NM3; NF=$NF3; V0="true_env"; V="true_env true_env_eiv"; geo="20,30,40"; fi
  for s in 0 1 2 3 4; do MIX="$MIX mix2=$(ck $N $s)"; FIN="$FIN fin=$(ck $NF $s)"; GS="$GS s$s=$(ck $N $s)"; done
  for n in 20 30 40 50; do ev $F mfin_${b}_n$n "--n-ctx $n --ensemble --save-per-transit" $MIX $FIN; done
  for n in 20 30; do
    for sd in 2 5; do ev $F mfin_${b}_n${n}_ln$sd "--n-ctx $n --label-noise $sd --ensemble --save-per-transit" $MIX $FIN; done
  done
  for k in 3 5; do ev $F mfin_${b}_n30_drop$k "--n-ctx 30 --drop $k --ensemble --save-per-transit" $MIX $FIN; done
  py $L/mfin_${b}_geo.log $L/geo_eval.py --data-dir $F --models $GS --ns 20,30,40,50 --tag mfin_${b}_geo
  py $L/mfin_${b}_controls.log $L/ctx_controls.py --data-dir $F --models $GS --max-gids 200 --tag mfin_${b}_controls \
     --conds calib_n30,calib_n20,empty,perm_y,foreign
  [ -n "$DRY" ] && { echo "  (then intervals, paired, b3_fail_geo, extend, straight for $b)"; return; }
  for t in mfin_${b}_n20 mfin_${b}_n30 mfin_${b}_n40 mfin_${b}_n20_ln2 mfin_${b}_n20_ln5 mfin_${b}_n30_ln2 mfin_${b}_n30_ln5; do
    $PY $L/split_check.py $O/$t/per_transit.npz
  done > $L/mfin_${b}_intervals.log 2>&1
  { for n in 20 30; do
      $PY $L/paired_cmp.py $O/mfin_${b}_n$n/per_transit.npz $C/${b}_ln0.npz --models mix2 mix2_ens fin fin_ens --variants $V0 --n $n
      for sd in 2 5; do
        $PY $L/paired_cmp.py $O/mfin_${b}_n${n}_ln$sd/per_transit.npz $C/${b}_ln$sd.npz --models mix2 mix2_ens fin fin_ens --variants $V --n $n
      done
    done
    for n in 40 50; do
      $PY $L/paired_cmp.py $O/mfin_${b}_n$n/per_transit.npz $C/${b}_ln0_n$n.npz --models mix2 mix2_ens fin fin_ens --variants $V0 --n $n
    done
  } > $L/mfin_paired_${b}.log 2>&1; echo "  mfin_paired_${b} exit $? $(date '+%F %T')"
  py $L/mfin_${b}_failgeo.log $L/b3_fail_geo.py --data-dir $PWD/$F --exp $N --seeds 0,1,2,3,4 --ns $geo \
     --out $PWD/$O/fail_diag/learned_geo_mix2_${b}.npz
  py $L/extend_mix2_${b}.log $L/b3_extend_rule.py --bench $b --lt "mfin_${b}_n{}" --model mix2 --geo fail_diag/learned_geo_mix2_${b}.npz
  py $L/straight_mix2_${b}.log $L/straight_across.py --data-dir $F --pt $O/mfin_${b}_n20/per_transit.npz $O/mfin_${b}_n30/per_transit.npz \
     --models mix2 fin --classical $C/${b}_ln0.npz:$V0 $C/${b}_ln0.npz:$V0 --fail 20 --label "$b two-candidate, 5 seeds"
}

echo "two-candidate seeds queue start $(date '+%F %T')${DRY:+ (DRY)}"
if [ -n "$DRY" ]; then
  mkdir -p $DRYDIR; for s in 1 2 3 4; do b3 $s; done; for s in 0 1 2 3 4; do b3e $s; done
  echo "--- suites"; suite b3; suite b3e; exit 0
fi
until grep -q "=== FINAL320 CHIRP DONE" $L/queue_final320_chirp.log 2>/dev/null; do
  if ! pgrep -f "[q]ueue_final320_chirp.sh" > /dev/null; then
    echo "  the chirp 320k queue is not running and printed no DONE marker: starting anyway $(date '+%F %T')"; break; fi
  sleep 600
done
echo "  GPU free, training starts $(date '+%F %T')"
( b3 2; b3 4; mark "LANE B B3 TRAINED"; b3e 0; b3e 2; b3e 4; mark "LANE B B3E TRAINED" ) &
PB=$!
( b3 1; b3 3; waitmark "LANE B B3 TRAINED" $PB; suite b3; mark "MIX2 B3 DONE"
  b3e 1; b3e 3; waitmark "LANE B B3E TRAINED" $PB; suite b3e; mark "MIX2 B3E DONE" ) &
wait
echo "=== MIX2 SEEDS DONE $(date '+%F %T') ==="
