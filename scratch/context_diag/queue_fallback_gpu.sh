#!/usr/bin/env bash
# GPU part of the fallback and drift tests (approved 20 Nov 2026, notes 13.21); starts after the 160k B2 test.
#  1. same-transit fallback (eval_calibration.py --self-donor --score-after-ctx: calibration = the target's
#     own first n points, MAE over the points after them):
#     tone B2, B1+B2, chirp B2 at n 1 / 10 / 30 (models C, 2.57 M, gate-closed ablation);
#     B3 and B3-env at n 20 / 30 (warm geometry-stage models, positions unknown).
#  2. drift test (eval_calibration.py --ctx-data-dir: the same donor transit recorded under a drifted
#     environment) on tone B2 and chirp B2 for the original data and the copies d0 / d3h1 / d10h3, n 10 / 40,
#     models C and 2.57 M (the ablation reads no context, so drift cannot change it).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
TONE=data/pathD/hermite_distinct/processed/geometry_split
CHIRP=data/pathD_chirp/hermite_distinct/processed_delay/geometry_split
B12=data/b1b2/hermite_distinct/processed/geometry_split
B3=data/calib_10k/hermite_distinct/processed_delay/geometry_split
B3E=data/calib_env/hermite_distinct/processed_delay/geometry_split
export TQDM_DISABLE=1
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
ev() {  # ev <data dir> <tag> <extra args> <models...>
  local dd=$1 tag=$2 extra=$3; shift 3
  $PY scripts/eval/eval_calibration.py --data-dir $dd --models "$@" $extra --out-dir $O/$tag > $L/$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
MT="C=$(ck PD_B_ctxreg_attn_lean_r80k 0) C=$(ck PD_B_ctxreg_attn_lean_r80k 1) small=$(ck PD_B_lean_win_d192_l6_f2 0) small=$(ck PD_B_lean_win_d192_l6_f2 1)"
AT="nogate=$(ck PD_B_nogate_win_d192_l6_f2 0) nogate=$(ck PD_B_nogate_win_d192_l6_f2 1)"
MC="C=$(ck PD_B_ctxreg_attn_lean_chirp_r80k 0) C=$(ck PD_B_ctxreg_attn_lean_chirp_r80k 1) small=$(ck PD_B_lean_win_d192_l6_f2_chirp 0) small=$(ck PD_B_lean_win_d192_l6_f2_chirp 1)"
AC="nogate=$(ck PD_B_nogate_win_d192_l6_f2_chirp 0) nogate=$(ck PD_B_nogate_win_d192_l6_f2_chirp 1) nogate=$(ck PD_B_nogate_win_d192_l6_f2_chirp 2)"
M12="small=$(ck B12_small_win_g8k 0) small=$(ck B12_small_win_g8k 1) C=$(ck B12_lean_win_g8k 0) nogate=$(ck B12_nogate_win_g8k 0) nogate=$(ck B12_nogate_win_g8k 1)"
MB3="warm=$(ck B3_ctxreg_lean_geo_warm_r80k 0) warm=$(ck B3_ctxreg_lean_geo_warm_r80k 1)"
MB3E="warm=$(ck B3E_small_win_geo_warm_r160k 0) warm=$(ck B3E_small_win_geo_warm_r160k 1)"
echo "queue start $(date '+%F %T')"
until grep -q "LN B2LONG DONE" $L/queue_ln_b2long.log 2>/dev/null; do
  pgrep -f queue_ln_b2long.sh >/dev/null || { echo "  !! queue_ln_b2long.sh exited without its DONE line"; break; }; sleep 60; done
echo "  GPU free $(date '+%F %T')"
ST="--self-donor --score-after-ctx"
for n in 1 10 30; do
  ev $TONE  st_b2_n$n   "$ST --n-ctx $n" $MT $AT
  ev $CHIRP st_b2c_n$n  "$ST --n-ctx $n" $MC $AC
  ev $B12   st_b12_n$n  "$ST --n-ctx $n --eval-seeds 0" $M12
done
for n in 20 30; do
  ev $B3  st_b3_n$n  "$ST --n-ctx $n --eval-seeds 0" $MB3
  ev $B3E st_b3e_n$n "$ST --n-ctx $n --eval-seeds 0" $MB3E
done
echo "  SAME-TRANSIT DONE $(date '+%F %T')"
until grep -q "DRIFT DATA DONE" $L/queue_fallback_cpu.log 2>/dev/null; do
  pgrep -f queue_fallback_cpu.sh >/dev/null || { echo "  !! CPU queue exited without the drift data"; break; }; sleep 60; done
for n in 10 40; do
  ev $TONE  drift_b2_orig_n$n  "--n-ctx $n" $MT
  ev $CHIRP drift_b2c_orig_n$n "--n-ctx $n" $MC
  for tag in d0 d3h1 d10h3; do
    ev $TONE  drift_b2_${tag}_n$n  "--n-ctx $n --ctx-data-dir data/drift/pathD_$tag/hermite_distinct/processed/geometry_split" $MT
    ev $CHIRP drift_b2c_${tag}_n$n "--n-ctx $n --ctx-data-dir data/drift/pathD_chirp_$tag/hermite_distinct/processed_delay/geometry_split" $MC
  done
done
echo "=== FALLBACK GPU DONE $(date '+%F %T') ==="
