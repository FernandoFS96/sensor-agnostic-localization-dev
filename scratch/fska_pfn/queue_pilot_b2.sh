#!/usr/bin/env bash
# FSKA single-seed validation pilot (notes/fska_pfn, 4 Dec 2026). Tone B2, training seed 0, arms softmax /
# stationary_rff / fska on the archived B2 recipe (common_b2.sh) with an abbreviated schedule: EP=100 epochs x 400
# updates = 40k updates, warm-up 10 epochs (4k updates, as the full recipe), cosine over the other 90; the three jobs
# run at once on the GPU (same data stream: the spectral blocks leave the global generators as the softmax ones).
# Then the VALIDATION-only evaluation (--split val, eval seeds 0,1,2, every transit of the 400 validation deployments
# as a target), all models in one invocation per condition: nominal, regenerated zero-drift donors (d0), +-1 m depth
# drift (h1), no fixes (n0, nominal and h1 donors: must agree), foreign donors, and last.pt (best.pt is selected on
# these deployments). Reference: the archived 320k softmax seed 0 (softmax320). The test split is not touched.
# Usage: setsid nohup scratch/fska_pfn/queue_pilot_b2.sh > output/fska_pfn/b2_v1/pilot/queue.log 2>&1 &
cd /home/fer/tesis/sensor-agnostic-underwater-localization
source scratch/fska_pfn/common_b2.sh
EP=${EP:-100}
P=$RUNS/pilot
mkdir -p $P/logs
export TQDM_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
train() {  # train <arm>
  local arm=$1 dest=$P/train/$1/seed_0 extra=()
  [ "$arm" != softmax ] && extra=("${spectral[@]}")
  "$PY" scripts/train/train_np_geometry.py "${common[@]}" seed=0 exp_name=b2_pilot_$arm "hydra.run.dir=$dest" \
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
  for arm in softmax stationary_rff fska; do train $arm & done
  wait
fi
echo "=== TRAINED $(date '+%F %T')"
A320=output/hydra/training/2026-11-27/PD_B_lean_win_d192_l6_f2_r320k_ln5/seed_0/best.pt
ck() { echo "$P/train/$1/seed_0/$2.pt"; }
M=(softmax=$(ck softmax best) stationary_rff=$(ck stationary_rff best) fska=$(ck fska best) softmax320=$A320)
D=data/drift/pathD_%s/hermite_distinct/processed/geometry_split
EV=(--data-dir $B2 --split val --ctx-start first --eval-seeds 0,1,2 --cap-traj 6 --batch 64 --save-per-transit)
ev nominal "${EV[@]}" --n-ctx 10 --models "${M[@]}"
for tag in d0 h1; do ev $tag "${EV[@]}" --n-ctx 10 --models "${M[@]}" --ctx-data-dir $(printf $D $tag); done
ev n0_nominal "${EV[@]}" --n-ctx 0 --models "${M[@]}"
ev n0_h1 "${EV[@]}" --n-ctx 0 --models "${M[@]}" --ctx-data-dir $(printf $D h1)
ev foreign "${EV[@]}" --n-ctx 10 --models "${M[@]}" --foreign-donor
ev nominal_last "${EV[@]}" --n-ctx 10 --models softmax=$(ck softmax last) stationary_rff=$(ck stationary_rff last) fska=$(ck fska last)
echo "=== DONE $(date '+%F %T')"
