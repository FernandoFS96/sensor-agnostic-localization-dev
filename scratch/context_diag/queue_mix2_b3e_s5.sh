#!/usr/bin/env bash
# One extra B3-env two-candidate seed (user request 1 December 17:50): is seed 4's poor run (best val 6.81 vs 3.94-4.78,
# test 7.59 m at 30 points vs 4.75-5.42) a one-seed problem? Recipe = queue_mix2_b3.sh's b3e() unchanged, seed 5.
# Then the same exact-label evaluations as the suite (eval seed 0, n 20/30/40/50, same transits), seed 5 alone; the
# five earlier seeds are already in mfin_b3e_n*. The table decision waits for this.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
F3E=data/calib_env/hermite_distinct/processed_delay/geometry_split
export TQDM_DISABLE=1
SMALL="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2 data.context.sample_mode=window"
CTX="data.context.min=10 data.context.max=50 data.context.eval=40"
GEO="model.frame=absolute model.spatial.ctx_geometry=true"
LN="data.calib_label_noise_m=5"
MIXEST=$PWD/$O/pilot/est_fresh_ref1_160k_d96_l4x2_ft30k_out_mix2_ft60k.pt
PIL="model.spatial.geo_type=pilot model.spatial.geo_pilot_d=96 model.spatial.geo_pilot_layers=4 model.spatial.geo_pilot_xlayers=2
 model.spatial.geo_pilot_init=$MIXEST model.spatial.geo_detach=true model.spatial.geo_pilot_mix=2"
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
NME=B3E_small_win_pilot96mix2_warm_r160k_ln5_det
SRCE=$PWD/$(ck B3E_small_win_pe15_r80k 0)
S=5
echo "B3-env two-candidate seed $S start $(date '+%F %T')"
TRAIN_DD=data/calib_env/cells/g16000_t20 $L/run_ctxreg_b2_r80k.sh $S $NME $SMALL $CTX training.epochs=24 training.warmup_epochs=1 \
  $GEO $LN training.init_from=$SRCE $PIL > $L/train_${NME}_s$S.log 2>&1
echo "  trained $NME s$S exit $? $(date '+%F %T')"
for n in 20 30 40 50; do
  $PY scripts/eval/eval_calibration.py --data-dir $F3E --models mix2=$(ck $NME $S) --eval-seeds 0 --n-ctx $n --save-per-transit \
    --out-dir $O/mfin_b3e_s${S}_n$n > $L/mfin_b3e_s${S}_n$n.log 2>&1
  echo "  mfin_b3e_s${S}_n$n exit $? $(date '+%F %T')"
done
echo "=== B3E S$S DONE $(date '+%F %T') ==="
