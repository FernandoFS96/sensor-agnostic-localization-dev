#!/usr/bin/env bash
# B3-env dataset (18 Nov 2026): B3 with VARYING environments.
#
# Each deployment has its own random 10-sensor layout AND its own environment.
#   layout + transits: exactly B3's recipe (aperture_frac 0.20, offset 0.3, Hermite
#     transits at 2-5 m/s, the array fitted to a 50-trajectory field: field_n_traj=50,
#     verified to reproduce B3's layouts and trajectories bit for bit with B3's seed)
#   environment: B2's prior, drawn per deployment (depth 30-120 m, c 1470-1540 m/s,
#     bottom speed 0.70-0.95 c, spreading 1.4-2.0, receivers 1-5 m above the bottom,
#     source at the surface)
#   signal: B3's chirp (B 300 Hz, df 0.5 Hz, absolute delay, matched filter, SNR 10 dB,
#     theta 0.1), 4 delay features per sensor
#   size: 20 000 deployments x 20 transits x 50 points (split 16 000 / 2 000 / 2 000):
#     2x B3's deployments, 4x the transits of B3's training cell, 5x chirp B2's
#     environments. Raw records in float32 (~24 MB per deployment, ~480 GB).
#   seeds: master_seed 100000 (layouts 101000+p, trajectories 102000+p) and env seeds
#     150000+p: disjoint from B3 and B2 (master 11), so no layout or transit is shared.
#
# Restartable: 20 chunks of 1000 deployments in 5 lanes; a chunk whose manifest exists
# is skipped; preprocessing (preprocess_10k.py) is chunked and skips finished parts.
set -u
cd /home/fer/tesis/sensor-agnostic-underwater-localization
PY=/home/fer/miniconda3/envs/torch/bin/python
OUT=${OUT:-./data/calib_env}          # overridable for the dry run
RAW=$OUT/hermite_distinct
PROC=$RAW/processed_delay/geometry_split
L=${LOGDIR:-scratch/gen_calib_env}
TOTAL=${TOTAL:-20000}; CHUNK=${CHUNK:-1000}; LANES=${LANES:-5}
SPLIT=${SPLIT:-"16000 2000 2000"}; CELLS=${CELLS:-16000x20,16000x10,8000x10,4000x10}
read NTR NVA NTE <<< "$SPLIT"
mkdir -p $L

GEN="task=random method=hermite
 channel.signal_type=chirp channel.absolute_delay=true channel.matched_filter=true
 channel.B=300 channel.df=0.5 channel.signal_n=2048 channel.save_channel_h=false channel.save_float32=true
 channel.n_traj=20 channel.ppt=50 channel.channel_options=[0.1] channel.snr=10.0 channel.nop=10
 channel.master_seed=100000
 hermite.speed_min=2.0 hermite.speed_max=5.0
 random_task.layout.aperture_frac=0.20 random_task.layout.offset_frac=0.3 random_task.layout.field_n_traj=50
 random_task.distinct_trajectories=true
 random_task.environment.enabled=true random_task.environment.env_seed_offset=50000
 random_task.n_position_sets=${TOTAL} random_task.out_dir=${OUT}"

NCH=$(( TOTAL / CHUNK ))
lane() {   # lane k runs chunks k, k+LANES, ...
  local k=$1 c a b m
  for (( c=k; c<NCH; c+=LANES )); do
    a=$(( c * CHUNK )); b=$(( a + CHUNK ))
    m=$(printf "%s/_manifest_%06d_%06d.pkl" $RAW $a $b)
    if [ -f "$m" ]; then echo "lane $k chunk $c [$a,$b) exists, skipped"; continue; fi
    echo "lane $k chunk $c [$a,$b) start $(date '+%F %T')"
    nice -n 10 $PY data/generate.py $GEN random_task.start_set=$a random_task.end_set=$b \
        > $L/chunk_$(printf %02d $c).log 2>&1
    echo "lane $k chunk $c [$a,$b) exit $? $(date '+%F %T')"
  done
}

echo "=== GENERATION START $(date '+%F %T') ==="
df -h /home | tail -1
S=$(date +%s)
for k in $(seq 0 $((LANES-1))); do lane $k > $L/lane_$k.log 2>&1 & done
wait
echo "=== GENERATION DONE $(date '+%F %T') -- $(( ($(date +%s)-S)/60 )) min ==="
N=$(ls -d $RAW/position_set_* 2>/dev/null | wc -l)
M=$(ls $RAW/_manifest_*.pkl 2>/dev/null | wc -l)
echo "  deployments on disk: $N / $TOTAL, chunk manifests $M / $NCH, raw $(du -sh $OUT | cut -f1)"
if [ "$N" -ne "$TOTAL" ] || [ "$M" -ne "$NCH" ]; then
  echo "  !! INCOMPLETE -- not processing (rerun this script: finished chunks are skipped)"
  grep -il "error\|traceback" $L/chunk_*.log
  exit 1
fi

echo "=== PROCESSING $(date '+%F %T') ==="
$PY -u scratch/preprocess_10k.py --data-root $RAW --save-dir $PROC --part-dir $RAW/_parts \
    --train-geoms $NTR --val-geoms $NVA --test-geoms $NTE > $L/process.log 2>&1
echo "  process exit $?"; tail -4 $L/process.log
[ -f $PROC/train_data.pkl ] || { echo "  !! no train_data.pkl"; exit 1; }

echo "=== CELLS $(date '+%F %T') ==="
$PY -u scratch/make_cells.py --src $PROC --out $OUT/cells --val-traj 10 \
    --cells $CELLS > $L/cells.log 2>&1
echo "  cells exit $?"; cat $L/cells.log

echo "=== DATA CHECKS $(date '+%F %T') ==="
$PY -u scratch/check_calib_env.py --raw $RAW --proc $PROC --b3-raw data/calib_10k/hermite_distinct > $L/checks.log 2>&1
echo "  checks exit $?"; cat $L/checks.log

echo "=== CLASSICAL BASELINE (positions hidden, 40 calibration points) $(date '+%F %T') ==="
$PY -u scratch/context_diag/geo_classical_b2.py --data-dir $PROC --n 40 > ${CLASSICAL_LOG:-scratch/context_diag/b3env_geo_classical.log} 2>&1
echo "  classical exit $?"; cat ${CLASSICAL_LOG:-scratch/context_diag/b3env_geo_classical.log}
echo "=== CALIB_ENV ALL DONE $(date '+%F %T') ==="
