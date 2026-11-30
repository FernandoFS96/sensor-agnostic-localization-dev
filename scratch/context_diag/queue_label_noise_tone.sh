#!/usr/bin/env bash
# Label-noise check on tone B2 (approved 19 November 2026, notes 13.18): GPS-like error, sd 2 and 5 m
# per axis, on the 10 calibration points' positions (targets exact); evaluation only.
#   learned (GPU, eval seeds 0,1,2): C prefix-trained s0/s1, C window-trained s0, the 2.57 M model s0/s1,
#            the original PFN s0/s1; 10 points at 0/2/5 m, 40 points at 0/5 m
#   classical (CPU): MFP with the environment fitted from the same kind of noisy calibration points
#            (b2_focal.py --label-noise, then b2_mfp.py --env focal); noise 0 = 13.51 m (existing)
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag; M=scripts/eval/mfp
B2=data/pathD/hermite_distinct/processed/geometry_split
export TQDM_DISABLE=1
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
MODELS="C=$(ck PD_B_ctxreg_attn_lean_r80k 0) C=$(ck PD_B_ctxreg_attn_lean_r80k 1) Cwin=$(ck PD_B_lean_win_d256_l6_f4 0)
 small=$(ck PD_B_lean_win_d192_l6_f2 0) small=$(ck PD_B_lean_win_d192_l6_f2 1) pfn=$(ck PD_B_pfnset_r80k 0) pfn=$(ck PD_B_pfnset_r80k 1)"
echo "start $(date '+%F %T')"
for e in 2 5; do
  ( nice -n 5 $PY -u $M/b2_focal.py --procs 24 --label-noise $e --out b2_focal_lab$e.npz > $L/lab_tone_focal_fit$e.log 2>&1
    $PY -u $M/b2_mfp.py --env focal --focal b2_focal_lab$e.npz --tag "focal env, label noise $e m" > $L/lab_tone_mfp$e.log 2>&1
    echo "  MFP label noise $e done $(date '+%F %T')" ) &
done
( for e in 0 2 5; do
    $PY scripts/eval/eval_calibration.py --data-dir $B2 --n-ctx 10 --label-noise $e --models $MODELS \
        --out-dir $O/lab_tone_n10_e$e > $L/lab_tone_n10_e$e.log 2>&1
  done
  for e in 0 5; do
    $PY scripts/eval/eval_calibration.py --data-dir $B2 --n-ctx 40 --label-noise $e --models $MODELS \
        --out-dir $O/lab_tone_n40_e$e > $L/lab_tone_n40_e$e.log 2>&1
  done; echo "  learned done $(date '+%F %T')" ) &
wait
echo "=== LABEL NOISE TONE DONE $(date '+%F %T') ==="
