#!/usr/bin/env bash
# FSKA fix-selection milestone (notes/fska_pfn/selection_b2_results.md, 4 Dec 2026). Tone B2, training seed 0,
# three new arms on the pilot's abbreviated schedule (100 epochs x 400 = 40k updates, warm-up 10 epochs, cosine;
# the archived recipe in common_b2.sh): uniform (mean learned value over the valid keys), paired_offset and
# fska_scaled (ELU(sqrt(m) f) + 1). The three jobs run at once (as the pilot's; same data stream and shared
# initialization as the pilot arms: the new blocks leave the global generators as the softmax blocks do).
# Then the VALIDATION-only comparison of all six 40k arms (softmax, stationary_rff and fska reused from
# output/fska_pfn/b2_v1/pilot) and the archived 320k softmax, one invocation per condition: nominal, regenerated
# zero-drift donors (d0), +-1 m depth drift (h1) and empty context (n0). The test split is not touched.
# Usage: setsid nohup scratch/fska_pfn/queue_sel_b2.sh > output/fska_pfn/b2_v2_selection/queue.log 2>&1 &
cd /home/fer/tesis/sensor-agnostic-underwater-localization
source scratch/fska_pfn/common_b2.sh
EP=${EP:-100}
P=output/fska_pfn/b2_v2_selection
PILOT=output/fska_pfn/b2_v1/pilot
mkdir -p $P/logs
export TQDM_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
train() {  # train <arm>
  local arm=$1 dest=$P/train/$1/seed_0 extra=()
  [ "$arm" != uniform ] && extra=("${spectral[@]}")
  "$PY" scripts/train/train_np_geometry.py "${common[@]}" seed=0 exp_name=b2_sel_$arm "hydra.run.dir=$dest" \
      model.spatial.ctx_kernel=$arm "${extra[@]}" training.epochs=$EP training.warmup_epochs=10 > $P/logs/train_$arm.log 2>&1
  echo "  trained $arm exit $? $(date '+%F %T')"
}
ev() {  # ev <tag> <evaluator args...>
  local tag=$1; shift
  "$PY" scripts/eval/eval_calibration.py "$@" --out-dir $P/val/$tag > $P/logs/val_$tag.log 2>&1
  echo "  val/$tag exit $? $(date '+%F %T')"
}
echo "=== START $(date '+%F %T') EP=$EP git $(git rev-parse --short HEAD)"
if [ -z "$SKIP_TRAIN" ]; then
  for arm in uniform paired_offset fska_scaled; do train $arm & done
  wait
fi
echo "=== TRAINED $(date '+%F %T')"
A320=output/hydra/training/2026-11-27/PD_B_lean_win_d192_l6_f2_r320k_ln5/seed_0/best.pt
M=(softmax=$PILOT/train/softmax/seed_0/best.pt stationary_rff=$PILOT/train/stationary_rff/seed_0/best.pt
   fska=$PILOT/train/fska/seed_0/best.pt uniform=$P/train/uniform/seed_0/best.pt
   paired_offset=$P/train/paired_offset/seed_0/best.pt fska_scaled=$P/train/fska_scaled/seed_0/best.pt
   softmax320=$A320)
D=data/drift/pathD_%s/hermite_distinct/processed/geometry_split
EV=(--data-dir $B2 --split val --ctx-start first --eval-seeds 0,1,2 --cap-traj 6 --batch 64 --save-per-transit)
ev arms_nominal "${EV[@]}" --n-ctx 10 --models "${M[@]}"
for tag in d0 h1; do ev arms_$tag "${EV[@]}" --n-ctx 10 --models "${M[@]}" --ctx-data-dir $(printf $D $tag); done
ev arms_n0 "${EV[@]}" --n-ctx 0 --models "${M[@]}"
echo "=== DONE $(date '+%F %T')"
