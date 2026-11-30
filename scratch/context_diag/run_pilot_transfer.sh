#!/usr/bin/env bash
# Zero-training transfer of the 160k synthetic pilot to the real B3-env / B3 validation windows (23 Nov 2026,
# notes 13.29; CPU, alongside the env-head training on the GPU).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
nice -n 10 $PY $L/pilot_transfer.py --data-dir data/calib_env/hermite_distinct/processed_delay/geometry_split \
    --real $(ck B3E_small_win_geo_warm_r160k_ln5 0) --threads 12 --tag b3e > $L/pilot_transfer_b3e.log 2>&1 &
nice -n 10 $PY $L/pilot_transfer.py --data-dir data/calib_10k/hermite_distinct/processed_delay/geometry_split \
    --real $(ck B3_small_win_geo_warm_r160k_ln5 0) --threads 12 --tag b3 > $L/pilot_transfer_b3.log 2>&1 &
wait
echo "=== PILOT TRANSFER DONE $(date '+%F %T') ==="
