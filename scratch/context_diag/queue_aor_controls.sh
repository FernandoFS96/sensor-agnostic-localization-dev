#!/usr/bin/env bash
# AOR control protocol, input side, on the follow-up's final models (open issue 5; user request 29 Nov 2026).
# eval_calibration.py --controls on the final suites' transits (eval seed 0, --save-per-transit): target acoustics
# replaced by noise of the same overall sd (always computed) or by zeros, target points fed in a random order
# (order_tgt), context and target points both in a random order (order, the AOR control), plus the no-acoustics
# reference (every target at the mean calibration position). Context acoustics and positions intact throughout.
# The data-side control (retraining without repeated trajectories) is met by design: every deployment has its own
# trajectories in every benchmark used here, and the calibration context comes from another transit.
# Models = the paper's finals: each tone / chirp B2 model at its better validated budget (budget_merge.py
# --choice-only), B1 160k (theta 0.1 in the summary), B3 / B3-env pilot finals (5 seeds, 30 calibration points);
# optional add-on benchmarks b3m / b3em = the two-candidate seeds. Outputs aorc_<bench>/, logs aorc_<bench>.log;
# summary aor_controls_summary.py -> aor_controls_summary.log.
# Usage: queue_aor_controls.sh [bench ...]   benches: b2 b12 b1 b2c b3 b3e b3m b3em (default: b2 b1 b3 b3e)
# DRY=1 prints the commands only.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
export TQDM_DISABLE=1
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
seeds() { local s out=""; for s in $(seq 0 $(($2 - 1))); do out="$out $3=$(ck $1 $s)"; done; echo $out; }
pick() { $PY $L/budget_merge.py --bench $1 --choice-only | awk -v f=$2 '$1 == "CHOICE" && $2 == f {print $3}'; }
ctrl() {  # ctrl <bench> <data dir> <n ctx> <extra args> <models...>
  local bn=$1 dd=$2 n=$3 extra=$4; shift 4
  if [ -n "$DRY" ]; then echo "  aorc_$bn: --data-dir $dd --n-ctx $n $extra --models $*"; return; fi
  # set -f: $extra may carry the manifest glob, which eval_calibration.py expands itself (it must reach it unexpanded)
  ( set -f; $PY scripts/eval/eval_calibration.py --data-dir $dd --models "$@" --eval-seeds 0 --n-ctx $n --save-per-transit \
      --controls $extra --out-dir $O/aorc_$bn > $L/aorc_$bn.log 2>&1 )
  echo "  aorc_$bn exit $? $(date '+%F %T')"
}
tone() {  # tone <bench> <name prefix> <data dir> <manifest glob>
  local bn=$1 pre=$2 dd=$3 man=$4 bn_ b_n b_a b_b
  b_n=$(pick $bn new); b_a=$(pick $bn nogate); b_b=$(pick $bn bound)
  [ "$b_n$b_a$b_b" = "${b_n#none}${b_a#none}${b_b#none}" ] || { echo "  !! $bn: a budget choice is pending (some seeds unfinished), skipped"; return; }
  [ -z "$b_n" ] || [ -z "$b_a" ] || [ -z "$b_b" ] && { echo "  !! $bn: budget choice incomplete ($b_n / $b_a / $b_b), skipped"; return; }
  echo "  $bn budgets: context $b_n, ablation $b_a, bound $b_b"
  ctrl $bn $dd 10 "--env-manifests $man" $(seeds ${pre}_lean_win_d192_l6_f2_r${b_n}_ln5 3 new) \
       $(seeds ${pre}_nogate_win_d192_l6_f2_r${b_a}_ln5 3 nogate) $(seeds ${pre}_bound_win_d192_l6_f2_r${b_b}_ln5 2 bound)
}
run() {
  case $1 in
    b2)  tone b2 PD_B data/pathD/hermite_distinct/processed/geometry_split "data/pathD/hermite_distinct/_manifest_*.pkl" ;;
    b12) tone b12 B12 data/b1b2/hermite_distinct/processed/geometry_split "data/b1b2/hermite_distinct/_manifest_*.pkl" ;;
    b1)  ctrl b1 data/pfn10kd/hermite_distinct/processed/geometry_split 10 "" \
           $(seeds CL_B_lean_win_d192_l6_f2_r160k_ln5_th01 3 new) $(seeds CL_B_nogate_win_d192_l6_f2_r160k_ln5_th01 3 nogate) ;;
    b2c) local b_n=$(pick b2c new) b_a=$(pick b2c nogate)
         [ "$b_n$b_a" = "${b_n#none}${b_a#none}" ] || { echo "  !! b2c: a budget choice is pending (some seeds unfinished), skipped"; return; }
         [ -z "$b_n" ] || [ -z "$b_a" ] && { echo "  !! b2c: budget choice incomplete ($b_n / $b_a), skipped"; return; }
         echo "  b2c budgets: context $b_n, ablation $b_a"
         ctrl b2c data/pathD_chirp/hermite_distinct/processed_delay/geometry_split 10 "" \
           $(seeds PD_B_lean_win_d192_l6_f2_chirp_r${b_n}_ln5 3 new) $(seeds PD_B_nogate_win_d192_l6_f2_chirp_r${b_a}_ln5 3 nogate) ;;
    b3)   ctrl b3 data/calib_10k/hermite_distinct/processed_delay/geometry_split 30 "" $(seeds B3_small_win_pilot96_warm_r160k_ln5_det 5 fin) ;;
    b3e)  ctrl b3e data/calib_env/hermite_distinct/processed_delay/geometry_split 30 "" $(seeds B3E_small_win_pilot96_warm_r160k_ln5_det 5 fin) ;;
    b3m)  ctrl b3m data/calib_10k/hermite_distinct/processed_delay/geometry_split 30 "" $(seeds B3_small_win_pilot96mix2_warm_r160k_ln5_det 5 mix2) ;;
    b3em) ctrl b3em data/calib_env/hermite_distinct/processed_delay/geometry_split 30 "" $(seeds B3E_small_win_pilot96mix2_warm_r160k_ln5_det 5 mix2) ;;
    *) echo "  !! unknown bench $1" ;;
  esac
}
BENCHES=${*:-b2 b1 b3 b3e}
echo "AOR controls start $(date '+%F %T')${DRY:+ (DRY)}: $BENCHES"
for bn in $BENCHES; do run $bn; done
[ -z "$DRY" ] && { $PY $L/aor_controls_summary.py > $L/aor_controls_summary.log 2>&1; echo "  summary exit $? $(date '+%F %T')"; }
echo "=== AOR CONTROLS DONE $(date '+%F %T') ==="
