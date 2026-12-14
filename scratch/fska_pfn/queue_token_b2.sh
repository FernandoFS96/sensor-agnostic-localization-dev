#!/usr/bin/env bash
# Deployment-token weight follow-up (notes/fska_pfn/token_weight_b2_results.md, 8 Dec 2026): the three archived 320k
# softmax checkpoints (tone B2, seeds 0-2), validation deployments, 10 fixes, evaluation draws 0-2, one invocation per
# condition (nominal, regenerated zero-drift donors d0, +-1 m depth drift h1) so every variant has the same targets and
# donors. Variants (ctxreg set_attn_intervention; values, output maps, residuals and masks unchanged):
#   softmax   trained weights
#   fixu      fixes uniform, each target's own token weight (fix_uniform)
#   pass      fixes uniform, one token weight per pass, head and block: the mean over the calibration records run as
#             reference queries (deployable; fix_uniform_pass)
#   passrest  the same with the donor transit's 40 unlabelled records after the fixes as reference queries
#             (deployable; fix_uniform_pass_rest; no reference query finds its own record among the fixes)
#   passdiag  the same from the mean over the evaluated targets of the pass (diagnostic; fix_uniform_passdiag)
#   const     fixes uniform, one token weight per head and block, the mean on 400 training deployments, per checkpoint
#             and fix count (token_const.json from token_constants.py; fix_uniform_const)
#   allu      every valid key, token included, 1 / (n + 1) (all_uniform)
# BLOCKS="1 2 5 6" MODES="fix_uniform fix_uniform_pass fix_uniform_const": those variants one block at a time.
# Usage: setsid nohup scratch/fska_pfn/queue_token_b2.sh > output/fska_pfn/b2_v3_token/queue.log 2>&1 &
cd /home/fer/tesis/sensor-agnostic-underwater-localization
source scratch/fska_pfn/common_b2.sh
R=output/fska_pfn/b2_v3_token
mkdir -p $R/logs
export TQDM_DISABLE=1
H=output/hydra/training
CKS=($H/2026-11-27/PD_B_lean_win_d192_l6_f2_r320k_ln5/seed_0/best.pt
     $H/2026-11-28/PD_B_lean_win_d192_l6_f2_r320k_ln5/seed_1/best.pt
     $H/2026-11-28/PD_B_lean_win_d192_l6_f2_r320k_ln5/seed_2/best.pt)
declare -A SHORT=([fix_uniform]=fixu [fix_uniform_pass]=pass [fix_uniform_pass_rest]=passrest [fix_uniform_passdiag]=passdiag
                  [fix_uniform_const]=const [all_uniform]=allu)
M=(); SUF=""
for ck in "${CKS[@]}"; do M+=("softmax=$ck"); done
if [ -n "$BLOCKS" ]; then
  SUF=_blocks
  for mode in ${MODES:-fix_uniform fix_uniform_pass fix_uniform_const}; do
    for l in $BLOCKS; do for ck in "${CKS[@]}"; do M+=("${SHORT[$mode]}_b$l=$ck::$mode@$l"); done; done
  done
else
  for mode in fix_uniform fix_uniform_pass fix_uniform_pass_rest fix_uniform_passdiag fix_uniform_const all_uniform; do
    for ck in "${CKS[@]}"; do M+=("${SHORT[$mode]}=$ck::$mode"); done
  done
fi
D=data/drift/pathD_%s/hermite_distinct/processed/geometry_split
EV=(--data-dir $B2 --split val --ctx-start first --eval-seeds 0,1,2 --cap-traj 6 --batch 64 --save-per-transit
    --n-ctx 10 --token-const $R/token_const.json)
echo "=== START $(date '+%F %T') git $(git rev-parse --short HEAD) models ${#M[@]}"
for c in nominal d0 h1; do
  extra=(); [ $c != nominal ] && extra=(--ctx-data-dir $(printf $D $c))
  "$PY" scripts/eval/eval_calibration.py "${EV[@]}" "${extra[@]}" --models "${M[@]}" \
      --out-dir $R/val/token${SUF}_$c > $R/logs/val_token${SUF}_$c.log 2>&1
  echo "  val/token${SUF}_$c exit $? $(date '+%F %T')"
done
echo "=== DONE $(date '+%F %T')"
