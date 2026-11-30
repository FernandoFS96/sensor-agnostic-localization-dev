#!/usr/bin/env bash
# B3 / B3-env classical at 40 / 50 calibration points on the SAME transits as the learned evaluation (approved
# 22 Nov 2026, notes 13.29): completes the matched calibration curve 20 / 30 / 40 / 50 (exact labels; 20 / 30
# are in queue_b3_classical_eiv.sh). Then the learned fin_*_n40 / n50 evaluations again with --save-per-transit
# (the queue_final_b3.sh runs did not save it) and the paired comparisons. One job per benchmark and size.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
C=$O/classical_b3_eiv
F3=data/calib_10k/hermite_distinct/processed_delay/geometry_split
F3E=data/calib_env/hermite_distinct/processed_delay/geometry_split
export TQDM_DISABLE=1
echo "start $(date '+%F %T')"
run() {  # run <threads> <tag> <args...>
  local th=$1 tag=$2; shift 2
  OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th OPENBLAS_NUM_THREADS=$th nice -n 10 $PY -u $L/geo_classical_env.py "$@" \
      --eval-protocol --eval-seeds 0 --save-per-transit $C/$tag.npz > $L/eivp_$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
for n in 40 50; do
  run 8 b3_ln0_n$n --data-dir $F3 --fixed-env 1500,49 --n $n --variants true_env &
  run 16 b3e_ln0_n$n --data-dir $F3E --raw data/calib_env/hermite_distinct --n $n --variants full &
done
# ---- learned 40 / 50 again with per-transit output (GPU, alongside) ----
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
for b in b3e b3; do
  if [ $b = b3e ]; then F=$F3E; N=B3E_small_win_geo_warm_r160k_ln5; REF="old=$(ck B3E_small_win_geo_warm_r160k 0) old=$(ck B3E_small_win_geo_warm_r160k 1)"
  else F=$F3; N=B3_small_win_geo_warm_r160k_ln5; REF="old=$(ck B3_ctxreg_lean_geo_warm_r80k 0) old=$(ck B3_ctxreg_lean_geo_warm_r80k 1)"; fi
  NEW=""; for s in 0 1 2 3 4; do NEW="$NEW new=$(ck $N $s)"; done
  for n in 40 50; do
    $PY scripts/eval/eval_calibration.py --data-dir $F --models $NEW $REF --eval-seeds 0 --n-ctx $n --ensemble \
        --save-per-transit --out-dir $O/fin_${b}_n${n}_pt > $L/fin_${b}_n${n}_pt.log 2>&1
    echo "  fin_${b}_n${n}_pt exit $? $(date '+%F %T')"
  done
done
wait
echo "  CLASSICAL DONE $(date '+%F %T')"
for b in b3 b3e; do
  if [ $b = b3 ]; then V=true_env; else V=full; fi
  for n in 40 50; do
    $PY $L/paired_cmp.py $O/fin_${b}_n${n}_pt/per_transit.npz $C/${b}_ln0_n$n.npz --models new new_ens old old_ens --variants $V --n $n
  done
done > $L/post_classical_n4050.log 2>&1
echo "=== B3 CLASSICAL N4050 DONE $(date '+%F %T') ==="
