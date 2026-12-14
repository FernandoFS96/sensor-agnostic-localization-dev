#!/usr/bin/env bash
# FSKA receiver pilot on tone B1 (notes/fska_pfn/receiver_b1_pilot.md, 9 Dec 2026): 2 x 2 design of the self-attention
# across receivers in the no-context raw-record regressor (scripts/eval/acoustic_regressor.py): kernel softmax | fska x
# projections learned | fixed (Q/K removed, fixed orthogonal V). Historical diagnostic recipe (raw records, centroid
# frame, rotation augmentation, width 256, 6 layers, 8 heads, Euclidean loss, batch 2048 points, AdamW 3e-4, OneCycle
# with 5% warm-up, final checkpoint) at 40k instead of 80k updates, seed 0; both B1 channel settings. Scored on the
# 1,000 VALIDATION deployments only (--split val); the cache holds only val and train. Four jobs at once on one GPU.
# Usage: setsid nohup scratch/fska_pfn/queue_b1_receiver.sh > output/fska_pfn/b1_receiver_v1/queue.log 2>&1 &
cd /home/fer/tesis/sensor-agnostic-underwater-localization
PY=/home/fer/miniconda3/envs/torch/bin/python
R=output/fska_pfn/b1_receiver_v1
mkdir -p $R/logs $R/runs
export TQDM_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== START $(date '+%F %T') git $(git rev-parse --short HEAD)"
run() {  # run <attn> <proj>
  "$PY" scripts/eval/acoustic_regressor.py train --cache $R/raw_cache --feat raw --steps ${STEPS:-40000} \
      --seed 0 --attn $1 --proj $2 --split val --save-per-transit --tag b1rx_$1_$2 --out-dir $R/runs \
      > $R/logs/train_$1_$2.log 2>&1
  echo "  $1 $2 exit $? $(date '+%F %T')"
}
for a in "softmax learned" "softmax fixed" "fska learned" "fska fixed"; do run $a & done
wait
echo "=== DONE $(date '+%F %T')"
