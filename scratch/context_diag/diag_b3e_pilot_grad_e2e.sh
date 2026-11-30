#!/usr/bin/env bash
# Relaunch of the end-to-end half (the first launch lost it to a start-up race in the stop loop; sleep added).
# Diagnostic (24 Nov 2026, notes 13.29): does the localizer's gradient degrade the transplanted estimator?
# B3-env, the finals' exact recipe (queue_final_b3.sh: g16000_t20, 24 epochs, warm-up 1, label noise 5, warm start
# from B3E_small_win_pe15_r80k s0) + geo_type=pilot d192 (est_fresh_ref1_160k_ft30k_out), end to end vs
# geo_detach=true, side by side; each stopped after epoch 3 (the per-epoch geometry error and val MAE are the result).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; O=output/eval_paper/context_diag/pilot
SMALL="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2 data.context.sample_mode=window"
CTX="data.context.min=10 data.context.max=50 data.context.eval=40"
GEO="model.frame=absolute model.spatial.ctx_geometry=true"
PIL="model.spatial.geo_type=pilot model.spatial.geo_pilot_d=192 model.spatial.geo_pilot_layers=4
 model.spatial.geo_pilot_xlayers=2 model.spatial.geo_pilot_init=$PWD/$O/est_fresh_ref1_160k_ft30k_out.pt"
SRCE=$PWD/$(ls -d output/hydra/training/*/B3E_small_win_pe15_r80k/seed_0 | tail -1)/best.pt
echo "start $(date '+%F %T')"
for v in e2e; do
  X=""; [ $v = detach ] && X="model.spatial.geo_detach=true"
  TRAIN_DD=data/calib_env/cells/g16000_t20 setsid $L/run_ctxreg_b2_r80k.sh 0 DIAG_b3e_pilot_$v $SMALL $CTX training.epochs=24 \
      training.warmup_epochs=1 $GEO data.calib_label_noise_m=5 training.init_from=$SRCE $PIL $X > $L/diag_b3e_pilot_$v.log 2>&1 &
done
for v in e2e; do
  sleep 120; until grep -q "ep3 geometry" $L/diag_b3e_pilot_$v.log 2>/dev/null || ! pgrep -f "exp_name=DIAG_b3e_pilot_$v" > /dev/null; do sleep 30; done
  pkill -f "exp_name=DIAG_b3e_pilot_$v"; echo "  $v stopped $(date '+%F %T')"
done
echo "=== DIAG PILOT GRAD E2E DONE $(date '+%F %T') ==="
