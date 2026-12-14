#!/usr/bin/env bash
# The all-block attention interventions of queue_interv_b2.sh (fix_uniform, all_uniform; values, output maps,
# residuals and masks unchanged) on the other kernel arms trained for 40k updates: stationary_rff (pilot),
# paired_offset and fska_scaled (this milestone). Do their learned weights matter for the predictions?
# Validation only; nominal, d0 and h1 donors, one invocation per condition (notes/fska_pfn/selection_b2_results.md).
# Usage (after queue_sel_b2.sh): setsid nohup scratch/fska_pfn/queue_interv_arms_b2.sh > output/fska_pfn/b2_v2_selection/interv_arms.log 2>&1 &
cd /home/fer/tesis/sensor-agnostic-underwater-localization
source scratch/fska_pfn/common_b2.sh
P=output/fska_pfn/b2_v2_selection
export TQDM_DISABLE=1
declare -A CK=([stationary_rff]=output/fska_pfn/b2_v1/pilot/train/stationary_rff/seed_0/best.pt
               [paired_offset]=$P/train/paired_offset/seed_0/best.pt [fska_scaled]=$P/train/fska_scaled/seed_0/best.pt)
M=()
for base in stationary_rff paired_offset fska_scaled; do
  M+=("$base=${CK[$base]}" "${base}_fixu=${CK[$base]}::fix_uniform" "${base}_allu=${CK[$base]}::all_uniform")
done
D=data/drift/pathD_%s/hermite_distinct/processed/geometry_split
EV=(--data-dir $B2 --split val --ctx-start first --eval-seeds 0,1,2 --cap-traj 6 --batch 64 --save-per-transit --n-ctx 10)
echo "=== START $(date '+%F %T') git $(git rev-parse --short HEAD) models ${#M[@]}"
for c in nominal d0 h1; do
  extra=(); [ $c != nominal ] && extra=(--ctx-data-dir $(printf $D $c))
  "$PY" scripts/eval/eval_calibration.py "${EV[@]}" "${extra[@]}" --models "${M[@]}" \
      --out-dir $P/val/interv_arms_$c > $P/logs/val_interv_arms_$c.log 2>&1
  echo "  val/interv_arms_$c exit $? $(date '+%F %T')"
done
echo "=== DONE $(date '+%F %T')"
