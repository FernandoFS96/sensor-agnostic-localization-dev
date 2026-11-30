#!/usr/bin/env bash
# Option B (approved 24 Nov 2026, notes 13.29): the synthetic-trained geometry estimator transplanted into the B3-env
# model, detached (geo_detach=true: the estimator is trained by its own loss on the real records), both sizes, seed 0,
# side by side. Recipe = the B3-env finals' (queue_final_b3.sh: g16000_t20, 24 epochs x 6667 steps, warm-up 1, GPS
# label noise U(0, 5) m, warm start from B3E_small_win_pe15_r80k s0) + geo_type=pilot:
#   B3E_small_win_pilot192_warm_r160k_ln5_det  estimator d192 4+2 (4.09 M, est_fresh_ref1_160k_ft30k_out), 6.58 M
#   B3E_small_win_pilot96_warm_r160k_ln5_det   estimator d96 4+2 (1.03 M, est_fresh_ref1_160k_d96_l4x2_ft30k_out), 3.53 M
# Then the go / no-go evaluation against the final s0 (same seed, same warm start; decided on VALIDATION only):
# localization at 20 / 30 / 40 points and at 30 with 5 m GPS noise (eval_calibration, eval seed 0, per transit),
# geometry sensor error (geo_eval, val), paired validation summary (deployment bootstrap) -> pdet_summary.log.
# Rule: adopted if better than the final s0 at 30 and 40 points; d96 chosen unless d192 is significantly better
# (bootstrap interval excluding 0) at 30 or 40 points.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag; P=$O/pilot
F3E=data/calib_env/hermite_distinct/processed_delay/geometry_split
export TQDM_DISABLE=1
SMALL="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2 data.context.sample_mode=window"
CTX="data.context.min=10 data.context.max=50 data.context.eval=40"
GEO="model.frame=absolute model.spatial.ctx_geometry=true"
LN="data.calib_label_noise_m=5"
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
SRCE=$PWD/$(ck B3E_small_win_pe15_r80k 0)
N192=B3E_small_win_pilot192_warm_r160k_ln5_det; N96=B3E_small_win_pilot96_warm_r160k_ln5_det
echo "queue start $(date '+%F %T')"
run() {  # run <name> <d> <pilot ckpt>
  TRAIN_DD=data/calib_env/cells/g16000_t20 $L/run_ctxreg_b2_r80k.sh 0 $1 $SMALL $CTX training.epochs=24 \
      training.warmup_epochs=1 $GEO $LN training.init_from=$SRCE model.spatial.geo_type=pilot \
      model.spatial.geo_pilot_d=$2 model.spatial.geo_pilot_layers=4 model.spatial.geo_pilot_xlayers=2 \
      model.spatial.geo_pilot_init=$PWD/$P/$3 model.spatial.geo_detach=true > $L/train_$1_s0.log 2>&1
  echo "  trained $1 s0 exit $? $(date '+%F %T')"
}
( run $N192 192 est_fresh_ref1_160k_ft30k_out.pt ) &
( run $N96 96 est_fresh_ref1_160k_d96_l4x2_ft30k_out.pt ) &
wait
echo "  TRAINING DONE $(date '+%F %T')"
FIN=$(ck B3E_small_win_geo_warm_r160k_ln5 0); A=$(ck $N192 0); B=$(ck $N96 0)
for f in "$A" "$B"; do [ -f "$f" ] || { echo "  !! missing checkpoint $f, stopping"; exit 1; }; done
for n in 20 30 40; do
  $PY scripts/eval/eval_calibration.py --data-dir $F3E --models fin=$FIN p192=$A p96=$B --eval-seeds 0 --n-ctx $n \
      --save-per-transit --out-dir $O/pdet_n$n > $L/pdet_n$n.log 2>&1
  echo "  pdet_n$n exit $? $(date '+%F %T')"
done
$PY scripts/eval/eval_calibration.py --data-dir $F3E --models fin=$FIN p192=$A p96=$B --eval-seeds 0 --n-ctx 30 \
    --label-noise 5 --save-per-transit --out-dir $O/pdet_n30_ln5 > $L/pdet_n30_ln5.log 2>&1
echo "  pdet_n30_ln5 exit $? $(date '+%F %T')"
$PY $L/geo_eval.py --data-dir $F3E --models fin=$FIN p192=$A p96=$B --ns 20,30,40,50 --pools val --tag pdet_geo \
    > $L/pdet_geo.log 2>&1
echo "  pdet_geo exit $? $(date '+%F %T')"
$PY - > $L/pdet_summary.log 2>&1 <<'PYEOF'
# Validation pool only: per-transit MAE, paired by transit; deployment bootstrap of the mean difference.
import numpy as np
O = "output/eval_paper/context_diag"
rng = np.random.default_rng(0)
s = lambda x: f"{x.mean():6.2f} (median {np.median(x):5.2f}, p90 {np.percentile(x, 90):6.2f})"
for tag in ("pdet_n20", "pdet_n30", "pdet_n40", "pdet_n30_ln5"):
    Z = np.load(f"{O}/{tag}/per_transit.npz"); v = Z["pool"] == "val"
    key = lambda m: {(a, b, c): e for a, b, c, e in zip(Z["eval_seed"][v & (Z["model"] == m)], Z["gid"][v & (Z["model"] == m)],
                                                      Z["traj"][v & (Z["model"] == m)], Z["mae"][v & (Z["model"] == m)])}
    M = {m: key(m) for m in ("fin", "p192", "p96")}
    ks = sorted(set(M["fin"]) & set(M["p192"]) & set(M["p96"]))
    V = {m: np.array([M[m][k] for k in ks]) for m in M}; G = np.array([k[1] for k in ks])
    u = np.unique(G); idx = {g: np.where(G == g)[0] for g in u}
    print(f"{tag} val, {len(ks)} transits / {len(u)} deployments: " + " | ".join(f"{m} {s(V[m])}" for m in V))
    for a, b in (("p192", "fin"), ("p96", "fin"), ("p96", "p192")):
        d = V[a] - V[b]
        bs = [np.mean(np.concatenate([d[idx[g]] for g in rng.choice(u, len(u))])) for _ in range(2000)]
        print(f"    {a} - {b} {d.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}], "
              f"{a} better on {np.mean(d < 0):.0%} of transits")
PYEOF
echo "=== B3E PILOT DET DONE $(date '+%F %T') ==="
