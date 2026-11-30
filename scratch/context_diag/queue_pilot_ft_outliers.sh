#!/usr/bin/env bash
# Step 1 of the transplant path (approved 23 Nov 2026, notes 13.29): fine-tune the 160k synthetic pilot with the
# outliers of the real TRAINING records (missing-detection codes on first arrivals, late peaks; measured by
# first_outlier_check.py), 30k steps, lr 1e-4, then the zero-training transfer check on the real validation windows
# again (least squares skipped: same windows as pilot_transfer_{b3e,b3}.log).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag/pilot
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
echo "start $(date '+%F %T')"
$PY -u $L/pilot_geom.py --pool 0 --steps 30000 --refine 1 --lr 1e-4 --outliers $O/outliers_b3env_train.npz \
    --init $O/est_fresh_ref1_160k.pt --tag fresh_ref1_160k_ft30k_out > $L/pilot_geom_fresh_ref1_160k_ft30k_out.log 2>&1
echo "  fine-tune exit $? $(date '+%F %T')"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
$PY $L/pilot_transfer.py --data-dir data/calib_env/hermite_distinct/processed_delay/geometry_split \
    --real $(ck B3E_small_win_geo_warm_r160k_ln5 0) --pilot $O/est_fresh_ref1_160k_ft30k_out.pt --skip-ls --threads 12 \
    --tag b3e_ft > $L/pilot_transfer_b3e_ft.log 2>&1 &
$PY $L/pilot_transfer.py --data-dir data/calib_10k/hermite_distinct/processed_delay/geometry_split \
    --real $(ck B3_small_win_geo_warm_r160k_ln5 0) --pilot $O/est_fresh_ref1_160k_ft30k_out.pt --skip-ls --threads 12 \
    --tag b3_ft > $L/pilot_transfer_b3_ft.log 2>&1 &
wait
echo "=== PILOT FT OUTLIERS DONE $(date '+%F %T') ==="
