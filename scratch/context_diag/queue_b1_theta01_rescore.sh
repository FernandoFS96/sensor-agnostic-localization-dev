#!/usr/bin/env bash
# B1 restricted to theta 0.1 (decision 24 Nov 2026, notes 13.30): re-score the AOR B1 models (calibration-trained
# PFN CL_B_pfn, S-AttnCNP CL_B_cnpF, S-RecCNP CL_A_rcnp; 3 seeds each; AOR calibration-context numbers 19.70 /
# 28.39 / 45.21 m over both thetas) with per-transit output and the theta 0.1 half summarized; and MFP with the
# true environment on the theta 0.1 transits, all 50 points (earlier 3.80 m: both thetas, points 11-50).
# Evaluation only (GPU, minutes), beside the training lanes.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
D1=data/pfn10kd/hermite_distinct/processed/geometry_split
s3() { local s out=""; for s in 0 1 2; do out="$out $2=$(ls -d output/hydra/training/*/$1/seed_$s | tail -1)/best.pt"; done; echo $out; }
echo "start $(date '+%F %T')"
$PY scripts/eval/eval_calibration.py --data-dir $D1 --models $(s3 CL_B_pfn pfn_aor) $(s3 CL_B_cnpF sattncnp_aor) $(s3 CL_A_rcnp sreccnp_aor) \
    --n-ctx 10 --save-per-transit --out-dir $O/aor_b1_n10 > $L/aor_b1_n10.log 2>&1
echo "  aor_b1_n10 exit $? $(date '+%F %T')"
{ $PY $L/split_check.py $O/aor_b1_n10/per_transit.npz; $PY $L/split_check.py --theta 0.1 $O/aor_b1_n10/per_transit.npz; } > $L/aor_b1_theta01.log 2>&1
$PY scripts/eval/mfp/b1_mfp.py --n 2000 --table b1_table_exact.npz --only-theta 0.1 --all-points \
    --tag "exact environment, theta 0.1, all 50 points" > $L/mfp_b1_theta01_all.log 2>&1
echo "  mfp_b1_theta01_all exit $? $(date '+%F %T'): $(grep 'MFP on' $L/mfp_b1_theta01_all.log)"
echo "=== B1 THETA 0.1 RESCORE DONE $(date '+%F %T') ==="
