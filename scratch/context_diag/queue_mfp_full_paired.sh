#!/usr/bin/env bash
# Full-set paired test, tone learned finals vs strong-search MFP (user-approved 26 Nov 2026). Re-scores the existing
# strong-search fits (queue_mfp_strong.sh; no new fits) with b2_mfp.py --save-per-transit (MFP localization on the GPU,
# ~15 min each beside the trainings), then pairs per deployment with mfp_full_paired.py: tone B2 now, B1+B2 once the
# B1+B2 finals (lane T of queue_final_tone_rest.sh) are done. Outputs output/eval_paper/context_diag/mfp_full/,
# logs mfpfull_<tag>.log, mfp_full_paired_{b2,b12}.log.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; M=scripts/eval/mfp; O=output/eval_paper/context_diag/mfp_full
B12=data/b1b2/hermite_distinct
mkdir -p $O
echo "start $(date '+%F %T')"
sc() {  # sc <tag> <extra b2_mfp args>: same call as queue_mfp_strong.sh's run(), plus --save-per-transit
  local tag=$1; shift
  nice -n 5 $PY -u $M/b2_mfp.py --env focal --focal mfps_$tag.npz --tag "strong search, $tag" --save-per-transit $O/mfps_$tag.npz "$@" \
    > $L/mfpfull_$tag.log 2>&1
  echo "  mfp $tag exit $? $(date '+%F %T'): $(grep 'MAE all points' $L/mfpfull_$tag.log)"
  echo "    earlier:   $(grep 'MAE all points' $L/mfps_mfp_$tag.log)"
}
for tag in b2 b2_ln2 b2_ln5; do sc $tag; done
$PY $L/mfp_full_paired.py --bench b2 > $L/mfp_full_paired_b2.log 2>&1; echo "  paired b2 exit $? $(date '+%F %T')"
for tag in b1b2 b1b2_ln2 b1b2_ln5; do sc $tag --data-dir $B12/processed/geometry_split --n 800; done
until grep -q "=== TONE B1+B2 DONE" $L/queue_final_tone.log || ! pgrep -f "[q]ueue_final_tone_rest.sh 892215" > /dev/null; do sleep 600; done
$PY $L/mfp_full_paired.py --bench b12 > $L/mfp_full_paired_b12.log 2>&1; echo "  paired b12 exit $? $(date '+%F %T')"
echo "=== MFP FULL PAIRED DONE $(date '+%F %T') ==="
