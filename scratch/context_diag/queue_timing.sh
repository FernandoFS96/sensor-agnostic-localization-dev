#!/usr/bin/env bash
# Inference timing (timing_inference.py) only on an idle machine (user condition, 30 Nov 2026): after the two-candidate
# queue ("=== MIX2 SEEDS DONE"), then two checks 2 min apart with no GPU compute process, GPU utilization < 5% and
# 1-min load average < 4. Never starts otherwise. Log timing_inference.log (it prints VALID / INVALID itself).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python
idle() {
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || return 1
  [ "$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)" -lt 5 ] || return 1
  awk '{exit !($1 < 4)}' /proc/loadavg
}
echo "timing waiter start $(date '+%F %T')"
until grep -q "=== MIX2 SEEDS DONE" $L/queue_mix2_b3.log 2>/dev/null; do sleep 300; done
echo "  two-candidate queue done, waiting for an idle machine $(date '+%F %T')"
until idle && sleep 120 && idle; do sleep 300; done
echo "  machine idle, timing starts $(date '+%F %T')"
$PY $L/timing_inference.py > $L/timing_inference.log 2>&1; echo "  timing exit $? $(date '+%F %T')"
echo "=== TIMING DONE $(date '+%F %T') ==="
