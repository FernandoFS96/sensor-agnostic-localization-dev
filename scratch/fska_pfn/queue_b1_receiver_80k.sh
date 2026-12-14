#!/usr/bin/env bash
# B1 receiver-attention follow-up at the historical 80k budget (notes/fska_pfn/receiver_b1_80k.md, 10 Dec 2026).
# Three seed-0 arms from scratch, fresh 80k OneCycle schedule (5% warm-up), the pilot's recipe otherwise
# (raw 201-sample records, centroid frame, rotation + reflection augmentation, width 256, 6 layers, 8 heads,
# Euclidean loss, batch 2048, AdamW 3e-4, bf16 training, float32 evaluation, final checkpoint):
#   A  simplified FSKA      --attn fska --proj fixed                       (dense flow, as in the 40k pilot)
#   B  simplified softmax   --attn softmax --proj fixed
#   C  standard softmax, inner feed-forward width 857   --attn softmax --proj learned --ffn-width 857
# Reuses the pilot's train/validation cache (read only). Scored on the 1,000 validation deployments only.
# Usage: setsid nohup scratch/fska_pfn/queue_b1_receiver_80k.sh > output/fska_pfn/b1_receiver_80k/queue.log 2>&1 &
cd /home/fer/tesis/sensor-agnostic-underwater-localization
PY=/home/fer/miniconda3/envs/torch/bin/python
R=output/fska_pfn/b1_receiver_80k
CACHE=output/fska_pfn/b1_receiver_v1/raw_cache
SEED=${SEED:-0}
mkdir -p $R/logs $R/runs $R/code
export TQDM_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== START $(date '+%F %T') git $(git rev-parse --short HEAD) seed $SEED"
# the working tree is not committed: keep the exact code that trained these runs
git diff HEAD -- scripts/eval/acoustic_regressor.py > $R/code/acoustic_regressor_seed$SEED.diff
cp src/models/receiver_attn.py $R/code/receiver_attn_seed$SEED.py
cp src/models/spectral_attn.py $R/code/spectral_attn_seed$SEED.py
run() {  # run <name> <flags...>
  local name=$1; shift
  "$PY" scripts/eval/acoustic_regressor.py train --cache $CACHE --feat raw --steps 80000 --log-every 2500 \
      --seed $SEED "$@" --split val --save-per-transit --tag b1rx80k_$name --out-dir $R/runs \
      > $R/logs/train_${name}_s$SEED.log 2>&1
  echo "  $name exit $? $(date '+%F %T')"
}
if [ -z "${ARMS:-}" ]; then ARMS="fska_fixed softmax_fixed softmax_learned_ffn857"; fi
for a in $ARMS; do
  case $a in
    fska_fixed)             run $a --attn fska --proj fixed & ;;
    softmax_fixed)          run $a --attn softmax --proj fixed & ;;
    softmax_learned_ffn857) run $a --attn softmax --proj learned --ffn-width 857 & ;;
    *) echo "unknown arm $a"; exit 2 ;;
  esac
done
wait
echo "=== DONE $(date '+%F %T')"
