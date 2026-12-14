#!/usr/bin/env bash
# Evaluation-only attention interventions on trained models (notes/fska_pfn/selection_b2_results.md, 4 Dec 2026):
# the 40k softmax and fska of the pilot and the archived 320k softmax, each scored with its trained weights, with
# fix_uniform (deployment-token weight kept, the rest spread uniformly over the valid fixes, per query, head and
# block) and with all_uniform (every valid key, token included, the same weight); values, output maps, residuals
# and masks unchanged (ctxreg set_attn_intervention). One evaluator invocation per condition (nominal, regenerated
# zero-drift donors d0, +-1 m depth drift h1), so every variant gets the same targets and donors; validation only.
# BLOCKS=1: one block at a time (blocks before layers 1, 2, 5, 6) instead of all four together.
# Usage: setsid nohup scratch/fska_pfn/queue_interv_b2.sh > output/fska_pfn/b2_v2_selection/interv.log 2>&1 &
cd /home/fer/tesis/sensor-agnostic-underwater-localization
source scratch/fska_pfn/common_b2.sh
P=output/fska_pfn/b2_v2_selection
PILOT=output/fska_pfn/b2_v1/pilot
mkdir -p $P/logs
export TQDM_DISABLE=1
declare -A CK=([softmax]=$PILOT/train/softmax/seed_0/best.pt [fska]=$PILOT/train/fska/seed_0/best.pt
               [softmax320]=output/hydra/training/2026-11-27/PD_B_lean_win_d192_l6_f2_r320k_ln5/seed_0/best.pt)
M=(); SUF=""
for base in softmax softmax320 fska; do
  M+=("$base=${CK[$base]}")
  for mode in fix_uniform all_uniform; do
    short=${mode%%_uniform}u
    if [ -n "$BLOCKS" ]; then
      for l in 1 2 5 6; do M+=("${base}_${short}_b$l=${CK[$base]}::$mode@$l"); done
    else
      M+=("${base}_${short}=${CK[$base]}::$mode")
    fi
  done
done
[ -n "$BLOCKS" ] && SUF=_blocks
D=data/drift/pathD_%s/hermite_distinct/processed/geometry_split
EV=(--data-dir $B2 --split val --ctx-start first --eval-seeds 0,1,2 --cap-traj 6 --batch 64 --save-per-transit --n-ctx 10)
echo "=== START $(date '+%F %T') git $(git rev-parse --short HEAD) models ${#M[@]}"
for c in nominal d0 h1; do
  extra=(); [ $c != nominal ] && extra=(--ctx-data-dir $(printf $D $c))
  "$PY" scripts/eval/eval_calibration.py "${EV[@]}" "${extra[@]}" --models "${M[@]}" \
      --out-dir $P/val/interv${SUF}_$c > $P/logs/val_interv${SUF}_$c.log 2>&1
  echo "  val/interv${SUF}_$c exit $? $(date '+%F %T')"
done
echo "=== DONE $(date '+%F %T')"
