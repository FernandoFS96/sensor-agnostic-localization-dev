# Tone B2 recipe of notes/fska_pfn/experiments.md: the archived PD_B_lean_win_d192_l6_f2_r320k_ln5 config (800 epochs = 320k updates). Sourced by the FSKA queues.
PY=/home/fer/miniconda3/envs/torch/bin/python
B2=data/pathD/hermite_distinct/processed/geometry_split
RUNS=output/fska_pfn/b2_v1
common=(
  model=spatial_ctxreg "data.data_dir=$B2"
  data.max_train_geometries=null data.max_train_trajectories=null
  data.max_val_trajectories=null data.rot_aug=true
  data.context.per_sample=true data.context.calibration=true
  data.context.sample_mode=window data.sensor_drop.mode=bernoulli
  data.calib_label_noise_m=5 model.spatial.ctx_gate=true
  model.spatial.ctx_mode=attn model.spatial.ctx_share=true
  model.spatial.ctx_pool_layers=0 'model.spatial.ctx_attn_layers=[1,2,5,6]'
  model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2
  training.epochs=800 training.batch_size=48 training.lr=3e-4
  training.warmup_epochs=10 training.early_stop_patience=0 wandb.enabled=false
)
spectral=(model.spatial.spectral_pairs=32 model.spatial.spectral_flow_depth=3
          model.spatial.spectral_kl_weight=0.001 model.spatial.spectral_eval_seed=173)
