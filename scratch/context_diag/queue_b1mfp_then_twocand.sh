#!/usr/bin/env bash
# B1 MFP per-transit rescoring between the 320k checks and the two-candidate test (user-approved 27 Nov 2026).
# Replaces queue_twocand.sh's own waiter (stopped while it was still only waiting): waits for the 320k checks' DONE marker,
# re-runs MFP with the true environment on B1 theta 0.1, all 50 points (the run behind mfp_b1_theta01_all.log, MAE 1.77 m)
# with --save-per-transit, the deployment-level paired test against the B1 finals (mfp_full_paired.py --bench b1), then
# starts queue_twocand.sh unchanged (its own wait passes at once), appending to queue_twocand.log.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
echo "b1 mfp chain start $(date '+%F %T')"
until grep -q "=== CHECK320 DONE" $L/queue_check320.log 2>/dev/null; do
  if ! pgrep -f "[q]ueue_check320.sh" > /dev/null; then
    echo "  queue_check320.sh is not running and printed no DONE marker: starting anyway $(date '+%F %T')"; break; fi
  sleep 300
done
echo "  GPU free, MFP starts $(date '+%F %T')"
$PY scripts/eval/mfp/b1_mfp.py --n 2000 --table b1_table_exact.npz --only-theta 0.1 --all-points \
  --save-per-transit $O/mfp_full/mfp_b1_theta01.npz --tag "exact environment, theta 0.1, all 50 points, per transit" \
  > $L/mfp_b1_theta01_pt.log 2>&1
echo "  mfp_b1_theta01_pt exit $? $(date '+%F %T'): $(grep 'MFP on' $L/mfp_b1_theta01_pt.log)"
echo "  earlier run (must match): $(grep 'MFP on' $L/mfp_b1_theta01_all.log)"
$PY $L/mfp_full_paired.py --bench b1 --models new new_ens nogate nogate_ens > $L/mfp_full_paired_b1.log 2>&1
echo "  paired b1 exit $? $(date '+%F %T')"
echo "=== B1 MFP CHAIN DONE $(date '+%F %T') ==="
bash $L/queue_twocand.sh >> $L/queue_twocand.log 2>&1
