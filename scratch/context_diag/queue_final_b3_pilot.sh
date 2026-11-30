#!/usr/bin/env bash
# B3 / B3-env finals with the adopted geometry module (approved 24 Nov 2026, notes 13.30): the finals' recipe
# (queue_final_b3.sh) + the synthetic-pretrained estimator d96 4+2, detached (3.53 M). GPU lane 2, one run at a time.
#   B3 s0 first (the estimator's first B3 run; an interim validation check against the old final s0 is printed),
#   then B3-env s1-4 (s0 = B3E_small_win_pilot96_warm_r160k_ln5_det from the transplant, 24 Nov), then B3 s1-4.
# Evaluation = queue_final_b3.sh's suite (eval seed 0) for the new 5 seeds (label new) with the old finals (old),
# then paired comparisons against the matched classical / EIV per-transit files (classical_b3_eiv/).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
F3=data/calib_10k/hermite_distinct/processed_delay/geometry_split
F3E=data/calib_env/hermite_distinct/processed_delay/geometry_split
export TQDM_DISABLE=1
SMALL="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2 data.context.sample_mode=window"
CTX="data.context.min=10 data.context.max=50 data.context.eval=40"
GEO="model.frame=absolute model.spatial.ctx_geometry=true"
LN="data.calib_label_noise_m=5"
PIL="model.spatial.geo_type=pilot model.spatial.geo_pilot_d=96 model.spatial.geo_pilot_layers=4 model.spatial.geo_pilot_xlayers=2
 model.spatial.geo_pilot_init=$PWD/output/eval_paper/context_diag/pilot/est_fresh_ref1_160k_d96_l4x2_ft30k_out.pt model.spatial.geo_detach=true"
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
tr() {  # tr <train cell> <exp name> <seed> <overrides...>
  local dd=$1 name=$2 s=$3; shift 3
  TRAIN_DD=$dd $L/run_ctxreg_b2_r80k.sh $s $name "$@" > $L/train_${name}_s$s.log 2>&1
  echo "  trained $name s$s exit $? $(date '+%F %T')"
}
ev() {  # ev <data dir> <tag> <extra args> <models...>
  local dd=$1 tag=$2 extra=$3; shift 3
  $PY scripts/eval/eval_calibration.py --data-dir $dd --models "$@" --eval-seeds 0 $extra --out-dir $O/$tag > $L/$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
N3=B3_small_win_pilot96_warm_r160k_ln5_det; NE=B3E_small_win_pilot96_warm_r160k_ln5_det
SRC3=$PWD/$(ck B3_small_win_pe15_r80k 0); SRCE=$PWD/$(ck B3E_small_win_pe15_r80k 0)
b3()  { tr data/calib_10k/cells/g8000_t10 $N3 $1 $SMALL $CTX training.epochs=96 training.warmup_epochs=3 $GEO $LN training.init_from=$SRC3 $PIL; }
b3e() { tr data/calib_env/cells/g16000_t20 $NE $1 $SMALL $CTX training.epochs=24 training.warmup_epochs=1 $GEO $LN training.init_from=$SRCE $PIL; }
echo "queue start $(date '+%F %T')"
b3 0
ev $F3 pfin_b3_s0_check "--n-ctx 30 --save-per-transit" new=$(ck $N3 0) old=$(ck B3_small_win_geo_warm_r160k_ln5 0)
ev $F3 pfin_b3_s0_check40 "--n-ctx 40" new=$(ck $N3 0) old=$(ck B3_small_win_geo_warm_r160k_ln5 0)
for s in 1 2 3 4; do b3e $s; done
for s in 1 2 3 4; do b3 $s; done
echo "  TRAINING DONE $(date '+%F %T')"
for b in b3e b3; do
  if [ $b = b3e ]; then F=$F3E; N=$NE; OLDN=B3E_small_win_geo_warm_r160k_ln5; else F=$F3; N=$N3; OLDN=B3_small_win_geo_warm_r160k_ln5; fi
  NEW=""; OLD=""; GS=""
  for s in 0 1 2 3 4; do NEW="$NEW new=$(ck $N $s)"; OLD="$OLD old=$(ck $OLDN $s)"; GS="$GS s$s=$(ck $N $s)"; done
  for n in 20 30 40 50; do
    ev $F pfin_${b}_n$n "--n-ctx $n --ensemble --save-per-transit" $NEW $OLD
  done
  for n in 20 30; do
    for sd in 2 5; do ev $F pfin_${b}_n${n}_ln$sd "--n-ctx $n --label-noise $sd --ensemble --save-per-transit" $NEW $OLD; done
  done
  for k in 3 5; do ev $F pfin_${b}_n30_drop$k "--n-ctx 30 --drop $k --ensemble --save-per-transit" $NEW $OLD; done
  $PY $L/geo_eval.py --data-dir $F --models $GS --ns 20,30,40,50 --tag pfin_${b}_geo > $L/pfin_${b}_geo.log 2>&1
  echo "  pfin_${b}_geo exit $? $(date '+%F %T')"
  $PY $L/ctx_controls.py --data-dir $F --models $GS --max-gids 200 --tag pfin_${b}_controls \
      --conds calib_n30,calib_n20,empty,perm_y,foreign > $L/pfin_${b}_controls.log 2>&1
  echo "  pfin_${b}_controls exit $? $(date '+%F %T')"
  for t in pfin_${b}_n20 pfin_${b}_n30 pfin_${b}_n40 pfin_${b}_n20_ln2 pfin_${b}_n20_ln5 pfin_${b}_n30_ln2 pfin_${b}_n30_ln5; do
    $PY $L/split_check.py $O/$t/per_transit.npz
  done > $L/pfin_${b}_intervals.log 2>&1
done
# paired against the matched classical / EIV runs (same transits, donors and GPS-noise draws; classical_b3_eiv/)
C=$O/classical_b3_eiv
{
for b in b3 b3e; do
  if [ $b = b3 ]; then V0="true_env"; V="true_env true_env_eiv"; else V0="full"; V="full full_eiv"; fi
  for n in 20 30; do
    $PY $L/paired_cmp.py $O/pfin_${b}_n$n/per_transit.npz $C/${b}_ln0.npz --models new new_ens --variants $V0 --n $n
    for sd in 2 5; do
      $PY $L/paired_cmp.py $O/pfin_${b}_n${n}_ln$sd/per_transit.npz $C/${b}_ln$sd.npz --models new new_ens --variants $V --n $n
    done
  done
  for n in 40 50; do
    $PY $L/paired_cmp.py $O/pfin_${b}_n$n/per_transit.npz $C/${b}_ln0_n$n.npz --models new new_ens --variants $V0 --n $n
  done
done
} > $L/pfin_paired.log 2>&1
echo "  paired exit $? $(date '+%F %T')"
echo "=== FINAL B3 PILOT DONE $(date '+%F %T') ==="
