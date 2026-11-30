#!/usr/bin/env bash
# (1) Same-transit fallback with the chirp B2 finals (appendix G; approved 25 Nov 2026): calibrate on the target's own
#     first n points, score the points after them; n = 1, 10, 30; model and gate-closed ablation, 3 seeds each; eval seeds
#     as the chirp finals (default). Classical counterpart: st_b2c_classical_n{1,10,30}.log (13.24).
# (2) Early look at the tone B2 finals (3 model seeds trained; the queue's own suite runs after the bound): 10 points,
#     exact labels and GPS noise 2 / 5 m, eval seed 0 (the strong MFP's GPS-noise runs use eval seed 0 transits).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
export TQDM_DISABLE=1
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
CHIRP=data/pathD_chirp/hermite_distinct/processed_delay/geometry_split
NM=PD_B_lean_win_d192_l6_f2_chirp_r160k_ln5; NA=PD_B_nogate_win_d192_l6_f2_chirp_r160k_ln5
NEW="new=$(ck $NM 0) new=$(ck $NM 1) new=$(ck $NM 2)"; ABL="nogate=$(ck $NA 0) nogate=$(ck $NA 1) nogate=$(ck $NA 2)"
for n in 1 10 30; do
  $PY scripts/eval/eval_calibration.py --data-dir $CHIRP --models $NEW $ABL --n-ctx $n --self-donor --score-after-ctx \
      --out-dir $O/fin_b2c_st_n$n > $L/fin_b2c_st_n$n.log 2>&1
  echo "  fin_b2c_st_n$n exit $? $(date '+%F %T')"
done
D2=data/pathD/hermite_distinct/processed/geometry_split; N=PD_B_lean_win_d192_l6_f2_r160k_ln5
TN="new=$(ck $N 0) new=$(ck $N 1) new=$(ck $N 2)"
for sd in 0 2 5; do
  extra=""; [ $sd -gt 0 ] && extra="--label-noise $sd"
  $PY scripts/eval/eval_calibration.py --data-dir $D2 --models $TN --eval-seeds 0 --n-ctx 10 --ensemble $extra \
      --out-dir $O/peek_b2_ln$sd > $L/peek_b2_ln$sd.log 2>&1
  echo "  peek_b2_ln$sd exit $? $(date '+%F %T')"
done
echo "=== DONE $(date '+%F %T') ==="
