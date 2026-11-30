#!/usr/bin/env bash
# Split check + per-transit outputs for intervals (approved 20 Nov 2026, notes 13.22); GPU, after
# queue_fallback_gpu.sh. Headline settings per benchmark, main models, eval_calibration.py --save-per-transit;
# then split_check.py (val-only vs test-only vs pooled, deployment-bootstrap 95% intervals).
# Also the learned B3 / B3-env models with GPS-like calibration-label noise 2 and 5 m at n 20 / 30
# (the counterpart of the errors-in-variables classical runs, queue_eiv_real.sh).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
TONE=data/pathD/hermite_distinct/processed/geometry_split
CHIRP=data/pathD_chirp/hermite_distinct/processed_delay/geometry_split
B12=data/b1b2/hermite_distinct/processed/geometry_split
B1=data/pfn10kd/hermite_distinct/processed/geometry_split
B3=data/calib_10k/hermite_distinct/processed_delay/geometry_split
B3E=data/calib_env/hermite_distinct/processed_delay/geometry_split
export TQDM_DISABLE=1
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
ev() {  # ev <data dir> <tag> <extra args> <models...>
  local dd=$1 tag=$2 extra=$3; shift 3
  $PY scripts/eval/eval_calibration.py --data-dir $dd --models "$@" $extra --save-per-transit --out-dir $O/$tag > $L/$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
MT="C=$(ck PD_B_ctxreg_attn_lean_r80k 0) C=$(ck PD_B_ctxreg_attn_lean_r80k 1) small=$(ck PD_B_lean_win_d192_l6_f2 0) small=$(ck PD_B_lean_win_d192_l6_f2 1)
 nogate=$(ck PD_B_nogate_win_d192_l6_f2 0) nogate=$(ck PD_B_nogate_win_d192_l6_f2 1) pfn=$(ck PD_B_pfnset_r80k 0) pfn=$(ck PD_B_pfnset_r80k 1)"
MC="C=$(ck PD_B_ctxreg_attn_lean_chirp_r80k 0) C=$(ck PD_B_ctxreg_attn_lean_chirp_r80k 1) small=$(ck PD_B_lean_win_d192_l6_f2_chirp 0) small=$(ck PD_B_lean_win_d192_l6_f2_chirp 1)
 nogate=$(ck PD_B_nogate_win_d192_l6_f2_chirp 0) nogate=$(ck PD_B_nogate_win_d192_l6_f2_chirp 1) nogate=$(ck PD_B_nogate_win_d192_l6_f2_chirp 2)"
M12="small=$(ck B12_small_win_g8k 0) small=$(ck B12_small_win_g8k 1) C=$(ck B12_lean_win_g8k 0) nogate=$(ck B12_nogate_win_g8k 0) nogate=$(ck B12_nogate_win_g8k 1)"
M1="attn=$(ck CL_B_ctxreg_attn_r80k 0) attn=$(ck CL_B_ctxreg_attn_r80k 1) nogate=$(ck CL_B_ctxreg_nogate_r80k 0) nogate=$(ck CL_B_ctxreg_nogate_r80k 1)"
MB3="warm=$(ck B3_ctxreg_lean_geo_warm_r80k 0) warm=$(ck B3_ctxreg_lean_geo_warm_r80k 1)"
MB3E="warm=$(ck B3E_small_win_geo_warm_r160k 0) warm=$(ck B3E_small_win_geo_warm_r160k 1)"
echo "queue start $(date '+%F %T')"
until grep -q "FALLBACK GPU DONE" $L/queue_fallback_gpu.log 2>/dev/null; do
  pgrep -f queue_fallback_gpu.sh >/dev/null || { echo "  !! queue_fallback_gpu.sh exited without its DONE line"; break; }; sleep 60; done
echo "  GPU free $(date '+%F %T')"
ev $TONE  split_b2_n10  "--n-ctx 10" $MT
ev $CHIRP split_b2c_n10 "--n-ctx 10" $MC
ev $B12   split_b12_n10 "--n-ctx 10" $M12
ev $B1    split_b1_n10  "--n-ctx 10" $M1
for n in 20 30; do
  ev $B3  split_b3_n$n  "--n-ctx $n --eval-seeds 0" $MB3
  ev $B3E split_b3e_n$n "--n-ctx $n --eval-seeds 0" $MB3E
  for sd in 2 5; do
    ev $B3  ln_b3_n${n}_ln$sd  "--n-ctx $n --eval-seeds 0 --label-noise $sd" $MB3
    ev $B3E ln_b3e_n${n}_ln$sd "--n-ctx $n --eval-seeds 0 --label-noise $sd" $MB3E
  done
done
for t in split_b2_n10 split_b2c_n10 split_b12_n10 split_b3_n20 split_b3_n30 split_b3e_n20 split_b3e_n30; do
  $PY $L/split_check.py $O/$t/per_transit.npz
done > $L/split_check.log 2>&1
$PY $L/split_check.py $O/split_b1_n10/per_transit.npz --theta 0.1 >> $L/split_check.log 2>&1
echo "=== SPLIT CHECK DONE $(date '+%F %T') ==="
