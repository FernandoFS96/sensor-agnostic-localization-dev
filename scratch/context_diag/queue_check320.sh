#!/usr/bin/env bash
# 320k-step training-budget check (user-approved 26 Nov 2026): the context model only (no ablation, no bound), seed 0,
# on tone B2 and B3-env, each at the final recipe's lr 3e-4 and at a faster lr 6e-4. Exactly the final recipes
# (queue_final_tone.sh tone B2 block; queue_final_b3_pilot.sh b3e()) with the step count doubled through the epoch
# count (tone B2 400 -> 800 epochs, B3-env 24 -> 48); warm-up unchanged in steps (10 / 1 epochs), cosine to zero at
# the new end; B3-env keeps the same warm start (B3E_small_win_pe15_r80k s0) and the same frozen pilot estimator.
# Starts when both final queues have printed their DONE markers; two lanes side by side (same task at the same time):
#   lane A: B3-env lr 3e-4, then tone B2 lr 3e-4;  lane B: B3-env lr 6e-4, then tone B2 lr 6e-4  (about 17-18 h each)
# then evaluation only, against the 160k seed 0 in the same run (same transits, donors, eval seeds as the finals).
# DRY=1: print the composed configs (hydra --cfg job) and the commands, no waiting, no training, no evaluation.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
export TQDM_DISABLE=1
# --- final recipes, copied unchanged ---
SMALL_T="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2 data.context.sample_mode=window
 data.calib_label_noise_m=5"
SMALL_3="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2 data.context.sample_mode=window"
CTX="data.context.min=10 data.context.max=50 data.context.eval=40"
GEO="model.frame=absolute model.spatial.ctx_geometry=true"
LN="data.calib_label_noise_m=5"
PIL="model.spatial.geo_type=pilot model.spatial.geo_pilot_d=96 model.spatial.geo_pilot_layers=4 model.spatial.geo_pilot_xlayers=2
 model.spatial.geo_pilot_init=$PWD/output/eval_paper/context_diag/pilot/est_fresh_ref1_160k_d96_l4x2_ft30k_out.pt model.spatial.geo_detach=true"
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
D2=data/pathD/hermite_distinct/processed/geometry_split
CE=data/calib_env/cells/g16000_t20; F3E=data/calib_env/hermite_distinct/processed_delay/geometry_split
SRCE=$PWD/$(ck B3E_small_win_pe15_r80k 0)
N2=PD_B_lean_win_d192_l6_f2_r160k_ln5; NE=B3E_small_win_pilot96_warm_r160k_ln5_det          # the 160k finals
T=PD_B_lean_win_d192_l6_f2_r320k_ln5;  TF=PD_B_lean_win_d192_l6_f2_r320k_lr6e4_ln5           # the checks
E=B3E_small_win_pilot96_warm_r320k_ln5_det; EF=B3E_small_win_pilot96_warm_r320k_lr6e4_ln5_det
FAST="training.lr=6e-4"
tr() {  # tr <data dir or cell> <exp name> <seed> <overrides...>
  local dd=$1 name=$2 s=$3; shift 3
  if [ -n "$DRY" ]; then
    echo "### $name s$s"; TRAIN_DD=$dd $L/run_ctxreg_b2_r80k.sh $s $name "$@" --cfg job 2>&1 \
      | grep -E "^(  )?(epochs|lr|warmup_epochs|batch_size|init_from|data_dir|calib_label_noise_m|geo_detach|geo_type|ctx_attn_layers|set_d_model|exp_name|seed):"
    return
  fi
  TRAIN_DD=$dd $L/run_ctxreg_b2_r80k.sh $s $name "$@" > $L/train_${name}_s$s.log 2>&1
  echo "  trained $name s$s exit $? $(date '+%F %T')"
}
tone() { tr $D2 $1 0 $SMALL_T training.epochs=800 training.warmup_epochs=10 "${@:2}"; }
b3e()  { tr $CE $1 0 $SMALL_3 $CTX training.epochs=48 training.warmup_epochs=1 $GEO $LN training.init_from=$SRCE $PIL "${@:2}"; }
ev() {  # ev <data dir> <tag> <extra args> <models...>   (tone: default eval seeds, as fin_b2_*)
  local dd=$1 tag=$2 extra=$3; shift 3
  if [ -n "$DRY" ]; then echo "  eval $tag: --data-dir $dd $extra --models $*"; return; fi
  $PY scripts/eval/eval_calibration.py --data-dir $dd --models "$@" $extra --out-dir $O/$tag > $L/$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}

echo "check320 queue start $(date '+%F %T')${DRY:+ (DRY)}"
if [ -z "$DRY" ]; then
  until grep -q "=== FINAL TONE DONE" $L/queue_final_tone.log && grep -q "=== FINAL B3 PILOT DONE" $L/queue_final_b3_pilot.log; do
    if ! pgrep -f "[q]ueue_final_(tone|b3)_rest" > /dev/null; then
      echo "  final queues ended without both DONE markers: not starting $(date '+%F %T')"; exit 1; fi
    sleep 600
  done
  echo "  finals done, training starts $(date '+%F %T')"
fi
if [ -n "$DRY" ]; then b3e $E; b3e $EF $FAST; tone $T; tone $TF $FAST
else
  ( b3e $E;  tone $T ) &
  ( b3e $EF $FAST; tone $TF $FAST ) &
  wait
  echo "  TRAINING DONE $(date '+%F %T')"
fi

# ---------------- evaluation only ----------------
MT="r320=$(ck $T 0) r320_lr6e4=$(ck $TF 0) r160_s0=$(ck $N2 0)"
ev $D2 chk320_b2_n10 "--save-per-transit --n-ctx 10" $MT
ev $D2 chk320_b2_n1 "--save-per-transit --n-ctx 1" $MT
ev $D2 chk320_b2_n40 "--save-per-transit --n-ctx 40" $MT
ev $D2 chk320_b2_n10_ln5 "--save-per-transit --n-ctx 10 --label-noise 5" $MT
ev $D2 chk320_b2_n10_drop5 "--save-per-transit --n-ctx 10 --drop 5" $MT
ME="r320=$(ck $E 0) r320_lr6e4=$(ck $EF 0) r160_s0=$(ck $NE 0)"
for n in 20 30 40 50; do ev $F3E chk320_b3e_n$n "--eval-seeds 0 --save-per-transit --n-ctx $n" $ME; done
ev $F3E chk320_b3e_n30_ln5 "--eval-seeds 0 --save-per-transit --n-ctx 30 --label-noise 5" $ME
if [ -z "$DRY" ]; then
  C=$O/classical_b3_eiv
  { for n in 20 30; do $PY $L/paired_cmp.py $O/chk320_b3e_n$n/per_transit.npz $C/b3e_ln0.npz --models r320 r320_lr6e4 r160_s0 --variants full --n $n; done
    for n in 40 50; do $PY $L/paired_cmp.py $O/chk320_b3e_n$n/per_transit.npz $C/b3e_ln0_n$n.npz --models r320 r320_lr6e4 r160_s0 --variants full --n $n; done
    $PY $L/paired_cmp.py $O/chk320_b3e_n30_ln5/per_transit.npz $C/b3e_ln5.npz --models r320 r320_lr6e4 r160_s0 --variants full full_eiv --n 30
  } > $L/chk320_paired_b3e.log 2>&1
  echo "  paired exit $? $(date '+%F %T')"
fi
echo "=== CHECK320 DONE $(date '+%F %T') ==="
