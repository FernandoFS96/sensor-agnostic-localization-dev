#!/usr/bin/env bash
# Two-candidate geometry test (user-approved 26 Nov 2026, notes 26 Nov "two-candidate test"). Starts after the 320k
# checks (queue_check320.sh). Why: on nearly straight calibration tracks the single-Gaussian geometry head averages each
# sensor with its mirror image, which is the B3 / B3-env failure tail (b3_fail_diag.py, straight_across.py).
#   stage 1: fine-tune the adopted d96 estimator (est_fresh_ref1_160k_d96_l4x2_ft30k_out) for 60k synthetic steps with
#            the outlier fine-tune's settings (lr 1e-4, real training outliers), two ways side by side:
#            mix2 = --mix 2 (candidate 1 starts as the mirror image), ctrl = the same without --mix (same extra steps);
#   stage 2: the B3 final recipe (queue_final_b3_pilot.sh b3(), seed 0) with each estimator, side by side;
#   then evaluation only: geometry on the finals' transits (pilot_mix_eval.py: adopted / ctrl / mix2, B3 and B3-env),
#   the finals' B3 suite n20-50 (eval seed 0) with the finals' s0 as reference, the geometry sd of the new models
#   (b3_fail_geo.py, for the extend-when-flagged rule) and paired comparisons against the matched LS.
# DRY=1: print the composed training configs (hydra --cfg job) and the commands; nothing waits, trains or evaluates.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag; PO=$O/pilot
F3=data/calib_10k/hermite_distinct/processed_delay/geometry_split
export TQDM_DISABLE=1
# --- the B3 final recipe, copied from queue_final_b3_pilot.sh ---
SMALL="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2 data.context.sample_mode=window"
CTX="data.context.min=10 data.context.max=50 data.context.eval=40"
GEO="model.frame=absolute model.spatial.ctx_geometry=true"
LN="data.calib_label_noise_m=5"
PILB="model.spatial.geo_type=pilot model.spatial.geo_pilot_d=96 model.spatial.geo_pilot_layers=4 model.spatial.geo_pilot_xlayers=2
 model.spatial.geo_detach=true"
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
SRC3=$PWD/$(ck B3_small_win_pe15_r80k 0)
ADOPT=$PWD/$PO/est_fresh_ref1_160k_d96_l4x2_ft30k_out.pt
TM=fresh_ref1_160k_d96_l4x2_ft30k_out_mix2_ft60k; TC=fresh_ref1_160k_d96_l4x2_ft30k_out_ctrl_ft60k
NM=B3_small_win_pilot96mix2_warm_r160k_ln5_det; NC=B3_small_win_pilot96ctrl_warm_r160k_ln5_det; N3=B3_small_win_pilot96_warm_r160k_ln5_det
pilot() {  # pilot <tag> <extra args>
  local tag=$1; shift
  local cmd="$PY -u $L/pilot_geom.py --pool 0 --steps 60000 --refine 1 --d 96 --layers 4 --xlayers 2 --lr 1e-4
    --outliers $PO/outliers_b3env_train.npz --init $ADOPT --tag $tag $*"
  if [ -n "$DRY" ]; then echo "### pilot $tag: $cmd" | tr -s ' \n' ' '; echo; return; fi
  $cmd > $L/pilot_geom_$tag.log 2>&1; echo "  pilot $tag exit $? $(date '+%F %T')"
}
b3() {  # b3 <exp name> <pilot ckpt> <extra overrides>
  local name=$1 init=$2; shift 2
  local args="$SMALL $CTX training.epochs=96 training.warmup_epochs=3 $GEO $LN training.init_from=$SRC3 $PILB model.spatial.geo_pilot_init=$init $*"
  if [ -n "$DRY" ]; then
    echo "### $name s0"; TRAIN_DD=data/calib_10k/cells/g8000_t10 $L/run_ctxreg_b2_r80k.sh 0 $name $args --cfg job 2>&1 \
      | grep -E "^(  )?(epochs|lr|warmup_epochs|init_from|data_dir|calib_label_noise_m|geo_detach|geo_type|geo_pilot_[a-z]*|ctx_attn_layers|set_d_model|exp_name|seed):"
    return
  fi
  TRAIN_DD=data/calib_10k/cells/g8000_t10 $L/run_ctxreg_b2_r80k.sh 0 $name $args > $L/train_${name}_s0.log 2>&1
  echo "  trained $name s0 exit $? $(date '+%F %T')"
}
echo "two-candidate queue start $(date '+%F %T')${DRY:+ (DRY)}"
if [ -z "$DRY" ]; then
  until grep -q "=== CHECK320 DONE" $L/queue_check320.log 2>/dev/null; do
    if ! pgrep -f "[q]ueue_check320.sh" > /dev/null; then
      echo "  queue_check320.sh is not running and printed no DONE marker: starting anyway $(date '+%F %T')"; break; fi
    sleep 600
  done
  echo "  GPU free, training starts $(date '+%F %T')"
  ( pilot $TM --mix 2; [ -f $PO/est_$TM.pt ] && b3 $NM $PWD/$PO/est_$TM.pt model.spatial.geo_pilot_mix=2 ) &
  ( pilot $TC;         [ -f $PO/est_$TC.pt ] && b3 $NC $PWD/$PO/est_$TC.pt ) &
  wait
  echo "  TRAINING DONE $(date '+%F %T')"
else
  pilot $TM --mix 2; pilot $TC
  b3 $NM $PWD/$PO/est_$TM.pt model.spatial.geo_pilot_mix=2; b3 $NC $PWD/$PO/est_$TC.pt
  echo "### then pilot_mix_eval.py, eval_calibration.py n20/30/40/50 (mix2 / ctrl / fin s0), b3_fail_geo.py, paired_cmp.py"; exit 0
fi

# ---------------- evaluation only ----------------
$PY $L/pilot_mix_eval.py --pilots adopted=$ADOPT ctrl=$PO/est_$TC.pt mix2=$PO/est_$TM.pt --out $O/fail_diag/twocand_geo.npz \
  > $L/twocand_geo.log 2>&1; echo "  twocand_geo exit $? $(date '+%F %T')"
MS="mix2=$(ck $NM 0) ctrl=$(ck $NC 0) fin=$(ck $N3 0)"
for n in 20 30 40 50; do
  $PY scripts/eval/eval_calibration.py --data-dir $F3 --models $MS --eval-seeds 0 --save-per-transit --n-ctx $n \
    --out-dir $O/twocand_b3_n$n > $L/twocand_b3_n$n.log 2>&1; echo "  twocand_b3_n$n exit $? $(date '+%F %T')"
done
for e in $NM $NC; do
  $PY $L/b3_fail_geo.py --exp $e --seeds 0 --ns 30 --out $PWD/$O/fail_diag/learned_geo_$e.npz > $L/twocand_geo_$e.log 2>&1
  echo "  geometry $e exit $? $(date '+%F %T')"
done
C=$O/classical_b3_eiv
{ for n in 20 30; do $PY $L/paired_cmp.py $O/twocand_b3_n$n/per_transit.npz $C/b3_ln0.npz --models mix2 ctrl fin --variants true_env --n $n; done
  for n in 40 50; do $PY $L/paired_cmp.py $O/twocand_b3_n$n/per_transit.npz $C/b3_ln0_n$n.npz --models mix2 ctrl fin --variants true_env --n $n; done
} > $L/twocand_paired_b3.log 2>&1; echo "  paired exit $? $(date '+%F %T')"
echo "=== TWOCAND DONE $(date '+%F %T') ==="
