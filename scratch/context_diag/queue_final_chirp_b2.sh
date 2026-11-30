#!/usr/bin/env bash
# Chirp B2 final runs (approved 20 Nov 2026, notes 13.28): the 2.57 M model (d192, 6 layers, feed-forward 2x,
# window calibration training) and its same-size gate-closed ablation, 3 seeds each, final recipe =
# 160k steps (training.epochs=400, warm-up 10) + calibration-label noise (data.calib_label_noise_m=5:
# sd ~ U(0, 5) m per deployment on the context positions, targets exact; the ablation reads no context,
# the option is kept for an identical recipe). Starts after the label-noise refinement pilot; a 2-epoch
# smoke test of the new option first (the queue stops if it fails). Two training runs at a time.
# Evaluation (float32, eval seeds 0,1,2) against the 80k references (2.57 M without label noise, C):
# 10 calibration points (headline, ensembles, per-transit for intervals), 1 and 40 points, GPS label
# noise 2 / 5 m, random-start window, sensors lost 3/5/7, drift copies (d0 / d3h1 / d10h3), controls.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
CHIRP=data/pathD_chirp/hermite_distinct/processed_delay/geometry_split
export TQDM_DISABLE=1
SMALL="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0 data.context.sample_mode=window
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2"
FIN="training.epochs=400 data.calib_label_noise_m=5"
NM=PD_B_lean_win_d192_l6_f2_chirp_r160k_ln5
NA=PD_B_nogate_win_d192_l6_f2_chirp_r160k_ln5
job() {  # job <exp name> <seed> [extra overrides]
  local name=$1 s=$2; shift 2
  TRAIN_DD=$CHIRP $L/run_ctxreg_b2_r80k.sh $s $name $SMALL $FIN "$@" > $L/train_${name}_s$s.log 2>&1
  echo "  trained $name s$s exit $? $(date '+%F %T')"
}
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
ev() {  # ev <tag> <extra args> <models...>
  local tag=$1 extra=$2; shift 2
  $PY scripts/eval/eval_calibration.py --data-dir $CHIRP --models "$@" $extra --out-dir $O/$tag > $L/$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
echo "queue start $(date '+%F %T')"
until grep -q "PILOT LN5 REF1 DONE" $L/queue_pilot_ln5_ref1.log 2>/dev/null; do
  pgrep -f queue_pilot_ln5_ref1.sh >/dev/null || { echo "  !! pilot queue exited without its DONE line"; break; }; sleep 60; done
echo "  GPU free $(date '+%F %T')"
# ---- smoke test of data.calib_label_noise_m ----
TRAIN_DD=$CHIRP $L/run_ctxreg_b2_r80k.sh 0 SMOKE_calib_ln5 $SMALL data.calib_label_noise_m=5 training.epochs=2 \
    training.warmup_epochs=1 > $L/train_SMOKE_calib_ln5.log 2>&1
rc=$?
grep -q "calibration-label noise ON" $L/train_SMOKE_calib_ln5.log && grep -q "=== DONE" $L/train_SMOKE_calib_ln5.log \
  && ! grep -q "Traceback" $L/train_SMOKE_calib_ln5.log || { echo "  !! SMOKE TEST FAILED (exit $rc), queue stopped $(date '+%F %T')"; exit 1; }
rm -rf output/hydra/training/*/SMOKE_calib_ln5
echo "  smoke test ok $(date '+%F %T')"
# ---- training: two lanes (model ~3.2 h, ablation ~2 h when paired) ----
( job $NM 0; job $NM 1; job $NA 2 model.spatial.ctx_gate=false ) &
( job $NA 0 model.spatial.ctx_gate=false; job $NA 1 model.spatial.ctx_gate=false; job $NM 2 ) &
wait
echo "  TRAINING DONE $(date '+%F %T')"
# ---- evaluation ----
NEW="new=$(ck $NM 0) new=$(ck $NM 1) new=$(ck $NM 2)"
ABL="nogate=$(ck $NA 0) nogate=$(ck $NA 1) nogate=$(ck $NA 2)"
REF="small80=$(ck PD_B_lean_win_d192_l6_f2_chirp 0) small80=$(ck PD_B_lean_win_d192_l6_f2_chirp 1)
 C80=$(ck PD_B_ctxreg_attn_lean_chirp_r80k 0) C80=$(ck PD_B_ctxreg_attn_lean_chirp_r80k 1)"
E="--ensemble --save-per-transit"
ev fin_b2c_n10        "$E --n-ctx 10" $NEW $ABL $REF
ev fin_b2c_n1         "$E --n-ctx 1" $NEW $REF
ev fin_b2c_n40        "$E --n-ctx 40" $NEW $REF
for sd in 2 5; do
  ev fin_b2c_n10_ln$sd "$E --n-ctx 10 --label-noise $sd" $NEW $REF
done
ev fin_b2c_n10_random "--n-ctx 10 --ctx-start random" $NEW $REF
for k in 3 5 7; do
  ev fin_b2c_n10_drop$k "--n-ctx 10 --drop $k" $NEW $ABL $REF
done
for tag in d0 d3h1 d10h3; do
  ev fin_b2c_drift_${tag}_n10 "--n-ctx 10 --ctx-data-dir data/drift/pathD_chirp_$tag/hermite_distinct/processed_delay/geometry_split" $NEW $REF
done
$PY $L/ctx_controls.py --data-dir $CHIRP --models s0=$(ck $NM 0) s1=$(ck $NM 1) s2=$(ck $NM 2) --tag fin_b2c_controls \
    --conds calib_n10,empty,foreign,perm_y,shift_y10 > $L/fin_b2c_controls.log 2>&1
echo "  controls exit $? $(date '+%F %T')"
$PY $L/split_check.py $O/fin_b2c_n10/per_transit.npz > $L/fin_b2c_intervals.log 2>&1
echo "=== FINAL CHIRP B2 DONE $(date '+%F %T') ==="
