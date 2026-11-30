#!/usr/bin/env bash
# B3-env with the soft environment head, seed 0 (proposed 22 Nov 2026, notes 13.29; launch only after approval).
# Waits for the 160k synthetic pilot (one job on the GPU), trains B3E_small_win_geo_warm_r160k_ln5_env s0 = the
# finals' recipe (queue_final_b3.sh: cell g16000_t20, 24 epochs x 6667 steps = 160k, warm-up 1, warm start from
# B3E_small_win_pe15_r80k s0, calibration-label noise U(0, 5) m) + model.spatial.geo_env_weight=1.0 and the
# simulator manifests as the head's labels. Then the go / no-go evaluation against the final s0 (same seed, same
# warm start), decided on the VALIDATION pool only:
#   geometry-stage sensor error at 20 / 30 / 40 / 50 points (geo_eval, val),
#   sound-speed slope and the head's own c / dz error (geo_env_diag, val, CPU),
#   localization at 20 / 30 / 40 points (eval_calibration, per transit; validation rows in the summary).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
F3E=data/calib_env/hermite_distinct/processed_delay/geometry_split
export TQDM_DISABLE=1
SMALL="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2 data.context.sample_mode=window"
CTX="data.context.min=10 data.context.max=50 data.context.eval=40"
GEO="model.frame=absolute model.spatial.ctx_geometry=true"
LN="data.calib_label_noise_m=5"
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
NE=B3E_small_win_geo_warm_r160k_ln5_env
echo "queue start $(date '+%F %T'); waiting for the pilot"
while ! grep -q "PILOT 160K DONE" $L/queue_pilot_160k.log 2> /dev/null \
      && pgrep -f "pilot_geom.py --pool 0 --steps 160000" > /dev/null; do sleep 60; done
echo "  pilot gone $(date '+%F %T')"
SRCE=$PWD/$(ck B3E_small_win_pe15_r80k 0)
TRAIN_DD=data/calib_env/cells/g16000_t20 $L/run_ctxreg_b2_r80k.sh 0 $NE $SMALL $CTX training.epochs=24 \
    training.warmup_epochs=1 $GEO $LN training.init_from=$SRCE model.spatial.geo_env_weight=1.0 \
    "data.env_manifests='data/calib_env/hermite_distinct/_manifest_*.pkl'" > $L/train_${NE}_s0.log 2>&1
echo "  trained $NE s0 exit $? $(date '+%F %T')"
FIN=$(ck B3E_small_win_geo_warm_r160k_ln5 0); NEW=$(ck $NE 0)
[ -f "$NEW" ] || { echo "  !! no checkpoint, stopping"; exit 1; }
$PY $L/geo_eval.py --data-dir $F3E --models fin=$FIN env=$NEW --ns 20,30,40,50 --pools val --tag env_s0_geo \
    > $L/env_s0_geo.log 2>&1
echo "  geo_eval exit $? $(date '+%F %T')"
for n in 20 30 40; do
  $PY scripts/eval/eval_calibration.py --data-dir $F3E --models fin=$FIN env=$NEW --eval-seeds 0 --n-ctx $n \
      --save-per-transit --out-dir $O/env_s0_n$n > $L/env_s0_n$n.log 2>&1
  echo "  env_s0_n$n exit $? $(date '+%F %T')"
done
# CPU, alongside nothing (the GPU is free by now, but geo_env_diag runs on the CPU)
CUDA_VISIBLE_DEVICES= $PY $L/geo_env_diag.py --data-dir $F3E --raw data/calib_env/hermite_distinct --pools val \
    --models fin=$FIN env=$NEW --windows 0:30,0:40 --threads 16 > $L/env_s0_envdiag.log 2>&1
echo "  geo_env_diag exit $? $(date '+%F %T')"
$PY - > $L/env_s0_summary.log 2>&1 <<'EOF'
# Validation pool only: per-transit MAE of env vs fin, paired by transit; deployment bootstrap of the mean difference.
import numpy as np
O = "output/eval_paper/context_diag"
rng = np.random.default_rng(0)
for n in (20, 30, 40):
    Z = np.load(f"{O}/env_s0_n{n}/per_transit.npz"); v = Z["pool"] == "val"
    key = lambda m: {(a, b, c): e for a, b, c, e in zip(Z["eval_seed"][v & (Z["model"] == m)], Z["gid"][v & (Z["model"] == m)],
                                                      Z["traj"][v & (Z["model"] == m)], Z["mae"][v & (Z["model"] == m)])}
    f, e = key("fin"), key("env"); ks = sorted(set(f) & set(e))
    F = np.array([f[k] for k in ks]); E = np.array([e[k] for k in ks]); G = np.array([k[1] for k in ks])
    d = E - F; u = np.unique(G); idx = {g: np.where(G == g)[0] for g in u}
    bs = [np.mean(np.concatenate([d[idx[g]] for g in rng.choice(u, len(u))])) for _ in range(2000)]
    s = lambda x: f"{x.mean():6.2f} (median {np.median(x):5.2f}, p90 {np.percentile(x, 90):6.2f})"
    print(f"n={n} val, {len(ks)} transits / {len(u)} deployments: fin {s(F)} | env {s(E)} | env - fin {d.mean():+.2f} "
          f"[{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}], env better on {np.mean(d < 0):.0%}")
EOF
echo "=== B3E ENV S0 DONE $(date '+%F %T') ==="
