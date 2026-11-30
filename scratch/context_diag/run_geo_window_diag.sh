#!/usr/bin/env bash
cd /home/fer/tesis/sensor-agnostic-underwater-localization; export TQDM_DISABLE=1
/home/fer/miniconda3/envs/torch/bin/python scratch/context_diag/geo_window_diag.py --data-dir data/calib_10k/hermite_distinct/processed_delay/geometry_split --tag b3   --models s0=output/hydra/training/2026-11-21/B3_small_win_geo_warm_r160k_ln5/seed_0/best.pt s1=output/hydra/training/2026-11-21/B3_small_win_geo_warm_r160k_ln5/seed_1/best.pt > scratch/context_diag/geo_window_diag_b3.log 2>&1
echo "  b3 exit $? $(date '+%F %T')"
/home/fer/miniconda3/envs/torch/bin/python scratch/context_diag/geo_window_diag.py --data-dir data/calib_env/hermite_distinct/processed_delay/geometry_split --tag b3e   --models s0=output/hydra/training/2026-11-21/B3E_small_win_geo_warm_r160k_ln5/seed_0/best.pt s2=output/hydra/training/2026-11-21/B3E_small_win_geo_warm_r160k_ln5/seed_2/best.pt > scratch/context_diag/geo_window_diag_b3e.log 2>&1
echo "  b3e exit $? $(date '+%F %T')"
echo "=== GEO WINDOW DIAG DONE $(date '+%F %T') ==="
