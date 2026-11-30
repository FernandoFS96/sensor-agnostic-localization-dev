#!/usr/bin/env bash
# Approved 20 Nov 2026 (notes 13.25). GPU, one job at a time.
#  1. seed ensembles (eval_calibration.py --ensemble: <label>_ens = Gaussian mixture of the seeds,
#     <label>_ensm = same mean with the seeds' variances averaged) at each benchmark's headline setting,
#     with --save-per-transit for intervals; tone and chirp B2 also at 1 point and 5 sensors lost.
#  2. tone drift split: C and 2.57 M with the calibration pass from the sound-speed-only (c3, c10) and
#     depth-only (h1, h3) copies (queue_drift_split_cpu.sh), n 10 and 40.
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
  $PY scripts/eval/eval_calibration.py --data-dir $dd --models "$@" $extra --out-dir $O/$tag > $L/$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
MT="C=$(ck PD_B_ctxreg_attn_lean_r80k 0) C=$(ck PD_B_ctxreg_attn_lean_r80k 1) small=$(ck PD_B_lean_win_d192_l6_f2 0) small=$(ck PD_B_lean_win_d192_l6_f2 1)
 nogate=$(ck PD_B_nogate_win_d192_l6_f2 0) nogate=$(ck PD_B_nogate_win_d192_l6_f2 1) pfn=$(ck PD_B_pfnset_r80k 0) pfn=$(ck PD_B_pfnset_r80k 1)"
MC="C=$(ck PD_B_ctxreg_attn_lean_chirp_r80k 0) C=$(ck PD_B_ctxreg_attn_lean_chirp_r80k 1) small=$(ck PD_B_lean_win_d192_l6_f2_chirp 0) small=$(ck PD_B_lean_win_d192_l6_f2_chirp 1)
 nogate=$(ck PD_B_nogate_win_d192_l6_f2_chirp 0) nogate=$(ck PD_B_nogate_win_d192_l6_f2_chirp 1) nogate=$(ck PD_B_nogate_win_d192_l6_f2_chirp 2)"
M12="small=$(ck B12_small_win_g8k 0) small=$(ck B12_small_win_g8k 1) nogate=$(ck B12_nogate_win_g8k 0) nogate=$(ck B12_nogate_win_g8k 1)"
M1="attn=$(ck CL_B_ctxreg_attn_r80k 0) attn=$(ck CL_B_ctxreg_attn_r80k 1) nogate=$(ck CL_B_ctxreg_nogate_r80k 0) nogate=$(ck CL_B_ctxreg_nogate_r80k 1)"
MB3="warm=$(ck B3_ctxreg_lean_geo_warm_r80k 0) warm=$(ck B3_ctxreg_lean_geo_warm_r80k 1)"
MB3E="warm=$(ck B3E_small_win_geo_warm_r160k 0) warm=$(ck B3E_small_win_geo_warm_r160k 1)"
MTD="C=$(ck PD_B_ctxreg_attn_lean_r80k 0) C=$(ck PD_B_ctxreg_attn_lean_r80k 1) small=$(ck PD_B_lean_win_d192_l6_f2 0) small=$(ck PD_B_lean_win_d192_l6_f2 1)"
E="--ensemble --save-per-transit"
echo "queue start $(date '+%F %T')"
ev $TONE  ens_b2_n10        "$E --n-ctx 10" $MT
ev $TONE  ens_b2_n1         "$E --n-ctx 1" $MT
ev $TONE  ens_b2_n10_drop5  "$E --n-ctx 10 --drop 5" $MT
ev $CHIRP ens_b2c_n10       "$E --n-ctx 10" $MC
ev $CHIRP ens_b2c_n1        "$E --n-ctx 1" $MC
ev $CHIRP ens_b2c_n10_drop5 "$E --n-ctx 10 --drop 5" $MC
ev $B12   ens_b12_n10       "$E --n-ctx 10" $M12
ev $B1    ens_b1_n10        "$E --n-ctx 10" $M1
for n in 20 30; do
  ev $B3  ens_b3_n$n  "$E --n-ctx $n --eval-seeds 0" $MB3
  ev $B3E ens_b3e_n$n "$E --n-ctx $n --eval-seeds 0" $MB3E
done
echo "  ENSEMBLES DONE $(date '+%F %T')"
until grep -q "DRIFT SPLIT DATA DONE" $L/queue_drift_split_cpu.log 2>/dev/null; do
  pgrep -f queue_drift_split_cpu.sh >/dev/null || { echo "  !! drift-split CPU queue exited without its DONE line"; break; }; sleep 60; done
for tag in c3 c10 h1 h3; do
  for n in 10 40; do
    ev $TONE drift_b2_${tag}_n$n "--n-ctx $n --ctx-data-dir data/drift/pathD_$tag/hermite_distinct/processed/geometry_split" $MTD
  done
done
echo "=== ENS DRIFTSPLIT DONE $(date '+%F %T') ==="
