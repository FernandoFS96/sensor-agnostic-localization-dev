#!/usr/bin/env bash
# B3 / B3-env final runs (approved 21 Nov 2026, notes 13.29): the 2.57 M model with the geometry stage
# (sensor positions estimated from the calibration points), warm start, final recipe = 160k steps +
# calibration-label noise (data.calib_label_noise_m=5), no refinement pass, 5 seeds per benchmark.
#   B3-env: B3E_small_win_geo_warm_r160k_ln5 s0-4, warm from B3E_small_win_pe15_r80k s0 (as the 160k runs
#           of 19 Nov; cell g16000_t20, 24 epochs x 6667 steps, warm-up 1 epoch).
#   B3:     first the missing 2.57 M warm-start source B3_small_win_pe15_r80k s0 (true positions with
#           15 m error, the B3-env source recipe: window context, 48 epochs x 1667 steps = 80k, warm-up 3),
#           then B3_small_win_geo_warm_r160k_ln5 s0-4 (cell g8000_t10, 96 epochs x 1667 = 160k, warm-up 3).
# Two lanes (B3-env | B3), one run each at a time. Evaluation (eval seed 0, as for every B3-type result):
# calibration curve 20 / 30 / 40 / 50 points (ensembles; per-transit at 20 / 30), GPS label noise 2 / 5 m at
# 20 / 30 (ensembles, per-transit), sensor-position error of the geometry stage (geo_eval), sensors lost 3 / 5
# at 30, context controls; references: the earlier warm models (B3: C 80k s0-1; B3-env: 2.57 M 160k s0-1).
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
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
tr() {  # tr <train cell> <exp name> <seed> <overrides...>
  local dd=$1 name=$2 s=$3; shift 3
  TRAIN_DD=$dd $L/run_ctxreg_b2_r80k.sh $s $name "$@" > $L/train_${name}_s$s.log 2>&1
  echo "  trained $name s$s exit $? $(date '+%F %T')"
}
NE=B3E_small_win_geo_warm_r160k_ln5; N3=B3_small_win_geo_warm_r160k_ln5; S3=B3_small_win_pe15_r80k
echo "queue start $(date '+%F %T')"
SRCE=$PWD/$(ck B3E_small_win_pe15_r80k 0)
( for s in 0 1 2 3 4; do
    tr data/calib_env/cells/g16000_t20 $NE $s $SMALL $CTX training.epochs=24 training.warmup_epochs=1 $GEO $LN training.init_from=$SRCE
  done ) &
( tr data/calib_10k/cells/g8000_t10 $S3 0 $SMALL $CTX training.epochs=48 training.warmup_epochs=3 data.sensor_pos_err_m=15
  SRC3=$PWD/$(ck $S3 0)
  [ -f "$SRC3" ] || { echo "  !! B3 warm-start source missing, B3 lane stopped"; exit 1; }
  for s in 0 1 2 3 4; do
    tr data/calib_10k/cells/g8000_t10 $N3 $s $SMALL $CTX training.epochs=96 training.warmup_epochs=3 $GEO $LN training.init_from=$SRC3
  done ) &
wait
echo "  TRAINING DONE $(date '+%F %T')"
ev() {  # ev <data dir> <tag> <extra args> <models...>
  local dd=$1 tag=$2 extra=$3; shift 3
  $PY scripts/eval/eval_calibration.py --data-dir $dd --models "$@" --eval-seeds 0 $extra --out-dir $O/$tag > $L/$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
for b in b3e b3; do
  if [ $b = b3e ]; then F=$F3E; N=$NE; REF="old=$(ck B3E_small_win_geo_warm_r160k 0) old=$(ck B3E_small_win_geo_warm_r160k 1)"
  else F=$F3; N=$N3; REF="old=$(ck B3_ctxreg_lean_geo_warm_r80k 0) old=$(ck B3_ctxreg_lean_geo_warm_r80k 1)"; fi
  NEW=""; GS=""
  for s in 0 1 2 3 4; do NEW="$NEW new=$(ck $N $s)"; GS="$GS s$s=$(ck $N $s)"; done
  for n in 20 30; do
    ev $F fin_${b}_n$n "--n-ctx $n --ensemble --save-per-transit" $NEW $REF
    for sd in 2 5; do
      ev $F fin_${b}_n${n}_ln$sd "--n-ctx $n --label-noise $sd --ensemble --save-per-transit" $NEW $REF
    done
  done
  for n in 40 50; do ev $F fin_${b}_n$n "--n-ctx $n --ensemble" $NEW $REF; done
  for k in 3 5; do ev $F fin_${b}_n30_drop$k "--n-ctx 30 --drop $k" $NEW $REF; done
  $PY $L/geo_eval.py --data-dir $F --models $GS --ns 20,30,40,50 --tag fin_${b}_geo > $L/fin_${b}_geo.log 2>&1
  echo "  fin_${b}_geo exit $? $(date '+%F %T')"
  $PY $L/ctx_controls.py --data-dir $F --models $GS --max-gids 200 --tag fin_${b}_controls \
      --conds calib_n30,calib_n20,empty,perm_y,foreign > $L/fin_${b}_controls.log 2>&1
  echo "  fin_${b}_controls exit $? $(date '+%F %T')"
  for t in fin_${b}_n20 fin_${b}_n30 fin_${b}_n20_ln2 fin_${b}_n20_ln5 fin_${b}_n30_ln2 fin_${b}_n30_ln5; do
    $PY $L/split_check.py $O/$t/per_transit.npz
  done > $L/fin_${b}_intervals.log 2>&1
done
echo "=== FINAL B3 DONE $(date '+%F %T') ==="
