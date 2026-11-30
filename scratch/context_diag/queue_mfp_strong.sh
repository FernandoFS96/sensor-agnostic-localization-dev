#!/usr/bin/env bash
# Stronger-search MFP on the full tone benchmarks (approved 24 Nov 2026, notes 13.30): the audit's "search10"
# setting (400 random draws + Nelder-Mead 200 evaluations from the 4 best, ~1200 forward-model evaluations per
# environment fit, 10 calibration points of another transit) on all 800 B2 held-out deployments and on the same
# 800 B1+B2 deployments as before (b2_focal --n 800); then the GPS-noise test (calibration positions with N(0, sd)
# per axis, sd 2 and 5 m, as the learned models' --label-noise) on both. CPU fits (nice 5, 40 processes) beside
# the GPU training; MFP localization on the GPU (minutes). Fit time is logged per deployment (the cost argument).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; M=scripts/eval/mfp
S="--n-rand 400 --n-nm 200 --n-starts 4 --procs 40"
B12=data/b1b2/hermite_distinct
echo "start $(date '+%F %T')"
run() {  # run <tag> <focal args> <mfp args>
  local tag=$1
  nice -n 5 $PY -u $M/b2_focal.py $S --out mfps_$tag.npz $2 > $L/mfps_fit_$tag.log 2>&1
  echo "  fit $tag exit $? $(date '+%F %T'): $(grep 'median |error|' $L/mfps_fit_$tag.log)"
  $PY -u $M/b2_mfp.py --env focal --focal mfps_$tag.npz --tag "strong search, $tag" $3 > $L/mfps_mfp_$tag.log 2>&1
  echo "  mfp $tag exit $? $(date '+%F %T'): $(grep 'MAE all points' $L/mfps_mfp_$tag.log)"
}
run b2 "" ""
run b1b2 "--data-root $B12 --n 800" "--data-dir $B12/processed/geometry_split --n 800"
for e in 2 5; do
  run b2_ln$e "--label-noise $e" ""
  run b1b2_ln$e "--data-root $B12 --n 800 --label-noise $e" "--data-dir $B12/processed/geometry_split --n 800"
done
echo "=== MFP STRONG DONE $(date '+%F %T') ==="
