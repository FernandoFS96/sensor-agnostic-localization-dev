#!/usr/bin/env bash
# B3-env two-candidate suite with seed 5 in place of seed 4 (user decision 1 December 22:50: report B3-env as B3, five
# seeds = 0, 1, 2, 3, 5). Same evaluations as queue_mix2_b3.sh's suite b3e (eval seed 0, same transits), new tags
# mfin_b3e5_* (the 0-4 outputs mfin_b3e_* are kept). Seed 5 sits at train_seed index 4 in every per-transit file, and the
# geometry file's s5_* keys are renamed s4_* so b3_extend_rule.py lines up. Then the AOR controls (aorc_b3em5) and their
# summary (aor_controls_summary_b3em5.log). fin = the single-candidate finals, seeds 0-4, unchanged.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
C=$O/classical_b3_eiv; F=data/calib_env/hermite_distinct/processed_delay/geometry_split
export TQDM_DISABLE=1
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
N=B3E_small_win_pilot96mix2_warm_r160k_ln5_det; NF=B3E_small_win_pilot96_warm_r160k_ln5_det
SEEDS="0 1 2 3 5"; b=b3e5; V0="full"; V="full full_eiv"
MIX=""; FIN=""; GS=""
for s in $SEEDS; do MIX="$MIX mix2=$(ck $N $s)"; GS="$GS s$s=$(ck $N $s)"; done
for s in 0 1 2 3 4; do FIN="$FIN fin=$(ck $NF $s)"; done
ev() {  # ev <tag> <extra args>
  local tag=$1 extra=$2
  $PY scripts/eval/eval_calibration.py --data-dir $F --models $MIX $FIN --eval-seeds 0 $extra --out-dir $O/$tag > $L/$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
py() { local log=$1; shift; $PY "$@" > $log 2>&1; echo "  $(basename $log .log) exit $? $(date '+%F %T')"; }
echo "B3-env swap suite start $(date '+%F %T'): mix2 seeds $SEEDS"
for n in 20 30 40 50; do ev mfin_${b}_n$n "--n-ctx $n --ensemble --save-per-transit"; done
for n in 20 30; do for sd in 2 5; do ev mfin_${b}_n${n}_ln$sd "--n-ctx $n --label-noise $sd --ensemble --save-per-transit"; done; done
for k in 3 5; do ev mfin_${b}_n30_drop$k "--n-ctx 30 --drop $k --ensemble --save-per-transit"; done
py $L/mfin_${b}_geo.log $L/geo_eval.py --data-dir $F --models $GS --ns 20,30,40,50 --tag mfin_${b}_geo
py $L/mfin_${b}_controls.log $L/ctx_controls.py --data-dir $F --models $GS --max-gids 200 --tag mfin_${b}_controls \
   --conds calib_n30,calib_n20,empty,perm_y,foreign
for t in mfin_${b}_n20 mfin_${b}_n30 mfin_${b}_n40 mfin_${b}_n20_ln2 mfin_${b}_n20_ln5 mfin_${b}_n30_ln2 mfin_${b}_n30_ln5; do
  $PY $L/split_check.py $O/$t/per_transit.npz
done > $L/mfin_${b}_intervals.log 2>&1
{ for n in 20 30; do
    $PY $L/paired_cmp.py $O/mfin_${b}_n$n/per_transit.npz $C/b3e_ln0.npz --models mix2 mix2_ens fin fin_ens --variants $V0 --n $n
    for sd in 2 5; do
      $PY $L/paired_cmp.py $O/mfin_${b}_n${n}_ln$sd/per_transit.npz $C/b3e_ln$sd.npz --models mix2 mix2_ens fin fin_ens --variants $V --n $n
    done
  done
  for n in 40 50; do
    $PY $L/paired_cmp.py $O/mfin_${b}_n$n/per_transit.npz $C/b3e_ln0_n$n.npz --models mix2 mix2_ens fin fin_ens --variants $V0 --n $n
  done
} > $L/mfin_paired_${b}.log 2>&1; echo "  mfin_paired_${b} exit $? $(date '+%F %T')"
GEO=$O/fail_diag/learned_geo_mix2_${b}.npz
py $L/mfin_${b}_failgeo.log $L/b3_fail_geo.py --data-dir $PWD/$F --exp $N --seeds 0,1,2,3,5 --ns 30,40 --out $PWD/$GEO
$PY - $GEO <<'EOF'
import sys, numpy as np
p = sys.argv[1]; z = dict(np.load(p)); keys = [k for k in z if k.startswith("s5_")]
for k in keys:
    z["s4_" + k[3:]] = z.pop(k)
np.savez_compressed(p, **z); print(f"  renamed {len(keys)} geometry keys s5_* -> s4_* (seed 5 at index 4)")
EOF
py $L/extend_mix2_${b}.log $L/b3_extend_rule.py --bench b3e --lt "mfin_${b}_n{}" --model mix2 --geo fail_diag/learned_geo_mix2_${b}.npz
py $L/straight_mix2_${b}.log $L/straight_across.py --data-dir $F --pt $O/mfin_${b}_n20/per_transit.npz $O/mfin_${b}_n30/per_transit.npz \
   --models mix2 fin --classical $C/b3e_ln0.npz:$V0 $C/b3e_ln0.npz:$V0 --fail 20 --label "b3e two-candidate, seeds 0-3 + 5"
$PY scripts/eval/eval_calibration.py --data-dir $F --models $MIX --eval-seeds 0 --n-ctx 30 --save-per-transit --controls \
  --out-dir $O/aorc_b3em5 > $L/aorc_b3em5.log 2>&1; echo "  aorc_b3em5 exit $? $(date '+%F %T')"
py $L/aor_controls_summary_b3em5.log $L/aor_controls_summary.py b3e b3em5
echo "=== B3E SWAP DONE $(date '+%F %T') ==="
