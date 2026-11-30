#!/usr/bin/env bash
# Evaluation only: error in the sensor positions given to the model (sd 2 / 5 / 8 m, same wrong
# positions for the calibration and the target transit), 80k-recipe checkpoints trained WITHOUT
# position error. Tone B2 (lean C, gate closed, original PFN) and chirp B2 (lean C, gate closed).
# Also 1 and 40 context points at 5 m for the context models.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
PY=/home/fer/miniconda3/envs/torch/bin/python; L=scratch/context_diag; T=output/hydra/training
O=output/eval_paper/context_diag
TONE=data/pathD/hermite_distinct/processed/geometry_split
CHIRP=data/pathD_chirp/hermite_distinct/processed_delay/geometry_split
MT="lean=$T/2026-11-16/PD_B_ctxreg_attn_lean_r80k/seed_0/best.pt lean=$T/2026-11-16/PD_B_ctxreg_attn_lean_r80k/seed_1/best.pt
    nogate=$T/2026-11-14/PD_B_ctxreg_nogate_r80k/seed_0/best.pt nogate=$T/2026-11-15/PD_B_ctxreg_nogate_r80k/seed_1/best.pt
    pfn=$T/2026-11-15/PD_B_pfnset_r80k/seed_0/best.pt pfn=$T/2026-11-15/PD_B_pfnset_r80k/seed_1/best.pt"
MC="lean=$T/2026-11-16/PD_B_ctxreg_attn_lean_chirp_r80k/seed_0/best.pt lean=$T/2026-11-16/PD_B_ctxreg_attn_lean_chirp_r80k/seed_1/best.pt
    nogate=$T/2026-11-16/PD_B_ctxreg_nogate_chirp_r80k/seed_0/best.pt nogate=$T/2026-11-16/PD_B_ctxreg_nogate_chirp_r80k/seed_1/best.pt"
export TQDM_DISABLE=1
for e in 2 5 8; do
  $PY scripts/eval/eval_calibration.py --data-dir $TONE --models $MT --pos-err $e --eval-seeds 0 --out-dir $O/b2_poserr_r80k_e$e > $L/b2_poserr_r80k_e$e.log 2>&1
  $PY scripts/eval/eval_calibration.py --data-dir $CHIRP --models $MC --pos-err $e --eval-seeds 0 --out-dir $O/b2c_poserr_r80k_e$e > $L/b2c_poserr_r80k_e$e.log 2>&1
done
for n in 1 40; do
  $PY scripts/eval/eval_calibration.py --data-dir $TONE --models $MT --pos-err 5 --n-ctx $n --eval-seeds 0 --out-dir $O/b2_poserr_r80k_e5_n$n > $L/b2_poserr_r80k_e5_n$n.log 2>&1
  $PY scripts/eval/eval_calibration.py --data-dir $CHIRP --models $MC --pos-err 5 --n-ctx $n --eval-seeds 0 --out-dir $O/b2c_poserr_r80k_e5_n$n > $L/b2c_poserr_r80k_e5_n$n.log 2>&1
done
echo "=== POSERR DONE $(date '+%F %T') ==="
