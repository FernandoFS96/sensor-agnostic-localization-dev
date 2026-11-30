#!/usr/bin/env bash
# Widened-box MFP for the two out-of-prior mismatch conditions (approved by the user 25 Nov 2026, notes 13.32): the
# operator widens the search box to include the measured depth / sound speed; the union of B2's prior and the
# condition's range (f5a: h0 30-150 m; f5b: c 1470-1560 m/s), everything else as in queue_mismatch.sh (strong search,
# every 4th deployment, eval seed 0, 10 points). Then the tone summary with these files in place of the clipped ones.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag/mismatch
M=scripts/eval/mfp; LG=$L/mismatch_logs
S="--n-rand 400 --n-nm 200 --n-starts 4 --procs 40"
declare -A BOX=( [f5a]="h0=30:150" [f5b]="c=1470:1560" )
echo "start $(date '+%F %T')"
for t in f5a f5b; do
  D=data/mismatch/pathD_$t/hermite_distinct
  nice -n 5 $PY -u $M/b2_focal.py $S --every 4 --data-root $D --box ${BOX[$t]} --out mm_tone_${t}_wide.npz \
      > $LG/mfp_fit_${t}_wide.log 2>&1
  $PY -u $M/b2_mfp.py --env focal --focal mm_tone_${t}_wide.npz --data-dir $D/processed/geometry_split \
      --tag "mismatch $t, strong search, widened box ${BOX[$t]}" --save-per-transit $O/mfp_focal_${t}_wide.npz \
      > $LG/mfp_focal_${t}_wide.log 2>&1
  echo "  MFP wide $t exit $? $(date '+%F %T'): $(grep 'MAE all points' $LG/mfp_focal_${t}_wide.log | cut -c1-150)"
done
$PY $L/mismatch_summary.py --signals tone --mfp-alt f5a=f5a_wide f5b=f5b_wide > $L/mismatch_summary_tone_wide.log 2>&1
echo "=== MFP WIDE DONE $(date '+%F %T') ==="
