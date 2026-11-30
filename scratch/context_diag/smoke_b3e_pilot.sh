#!/usr/bin/env bash
# Smoke test of the geometry estimator inside the model (geo_type=pilot, 24 Nov 2026): the B3-env finals' overrides
# (queue_final_b3.sh + run_ctxreg_b2_r80k.sh) on a small subset, 2 epochs. Usage: smoke_b3e_pilot.sh <d> <layers> <xlayers> <pilot ckpt> <tag> [pe15|none]
# (none: no warm start, so the label statistics are the subset's own: the estimator check; with pe15 the trainer stops)
cd /home/fer/tesis/sensor-agnostic-underwater-localization
d=$1; l=$2; x=$3; pil=$4; tag=$5; init=${6:-pe15}
SRCE=$PWD/$(ls -d output/hydra/training/*/B3E_small_win_pe15_r80k/seed_0 | tail -1)/best.pt; INIT="training.init_from=$SRCE"; [ "$init" = none ] && INIT=""
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TQDM_DISABLE=1
/home/fer/miniconda3/envs/torch/bin/python scripts/train/train_np_geometry.py \
    data.data_dir=data/calib_env/cells/g4000_t10 \
    data.max_train_geometries=400 data.max_train_trajectories=null data.max_val_trajectories=2 \
    model=spatial_ctxreg data.rot_aug=true data.context.per_sample=true data.context.calibration=true \
    data.sensor_drop.mode=bernoulli training.lr=3e-4 wandb.enabled=false exp_name=$tag seed=0 \
    training.batch_size=48 training.early_stop_patience=0 \
    model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0 \
    "model.spatial.ctx_attn_layers=[1,2,5,6]" model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2 \
    data.context.sample_mode=window data.context.min=10 data.context.max=50 data.context.eval=40 \
    training.epochs=2 training.warmup_epochs=1 model.frame=absolute model.spatial.ctx_geometry=true \
    data.calib_label_noise_m=5 $INIT \
    model.spatial.geo_type=pilot model.spatial.geo_pilot_d=$d model.spatial.geo_pilot_layers=$l \
    model.spatial.geo_pilot_xlayers=$x model.spatial.geo_pilot_init=$pil
echo "=== SMOKE DONE exit $? $(date '+%F %T')"
