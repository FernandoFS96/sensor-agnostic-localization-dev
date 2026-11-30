#!/usr/bin/env bash
# Missing cells of the front-end factorial (agreed 25 Nov 2026, notes section 3.3): the Fourier position code and the
# frame / augmentation separated inside the NEW set encoder, B1 no-context regressor, same settings as `raw` (3.01 m):
#   fourier_cent  Fourier code of centroid-relative positions, rotation augmentation  (vs raw 3.01: the code alone)
#   raw_abs       raw coordinates, absolute frame, translation augmentation           (vs tone_npos 3.92: the frame alone)
# Rule fixed beforehand: the Fourier code "helps" only if fourier_cent beats 3.01 m by more than 0.1 m (the two seeds of
# raw differ by 0.01 m). 25 Nov 11:30 (user): fourier_cent moved forward to start now, next to the two finals (it is the
# cell that could change the models); raw_abs (attribution only) still starts after the mismatch queue ends, so the
# finals share the GPU with one extra job at a time. The October cache is gone, so the features are re-extracted first
# (float16, ~10 GB in the scratchpad).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
export PY=/home/fer/miniconda3/envs/torch/bin/python
export CACHE=/tmp/claude-1005/-home-fer-tesis/1a74dfc0-de22-431b-a998-17c015daca81/scratchpad/acoustic_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "start $(date '+%F %T')"
if [ ! -f $CACHE/train_raw.npy ]; then
  $PY scripts/eval/acoustic_regressor.py extract --cache $CACHE > scratch/acoustic/extract_fourier.log 2>&1
  echo "  extract exit $? $(date '+%F %T')"
fi
run() {   # tag, extra flags...
  local tag=$1; shift
  $PY scripts/eval/acoustic_regressor.py train --cache $CACHE --feat raw --steps 80000 "$@" \
      > scratch/acoustic/train_raw_$tag.log 2>&1
  local rc=$?
  echo "  $tag done $(date '+%F %T') (exit $rc): $(grep 'all held-out' scratch/acoustic/train_raw_$tag.log | cut -c1-120)"
}
run fourier_cent --tag fourier_cent --pos-code fourier --frame centroid --aug rot &
( while pgrep -f "[q]ueue_mismatch.sh" > /dev/null; do sleep 600; done
  echo "  raw_abs start $(date '+%F %T')"
  run raw_abs --tag raw_abs --pos-code raw --frame absolute --aug trans ) &
wait
echo "=== FRONTEND FOURIER DONE $(date '+%F %T') ==="
