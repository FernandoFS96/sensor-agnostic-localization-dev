#!/usr/bin/env bash
# B1+B2 (formerly option (d)): tone dataset with unseen layouts AND unseen environments, sensor
# positions known. Dry run 18 Nov 2026; full size 20 000 x 6 approved 19 Nov 2026 (notes 13.17).
#
# The cell missing on tone: B1 = random layouts x one environment, B2 = one pinned layout x
# sampled environments. Here both vary per deployment:
#   layout + transits: B1's recipe (random 10-sensor array fitted to the deployment's own
#     transit field, aperture_frac 0.5, offset_frac 0.3; distinct Hermite transits, default speed)
#   environment: B2's prior per deployment (depth 30-120 m, c 1470-1540 m/s, bottom 0.70-0.95 c,
#     spreading 1.4-2.0, receivers 1-5 m above the bottom, source at the surface)
#   signal: B1/B2's tone (sinusoid, df 50 -> 201 samples per sensor, SNR 10 dB, theta 0.1),
#     features as B1/B2 (process_data.py --mode geometry, X (50, 2010))
#   seeds: master_seed 200000, env seeds 250000+p: disjoint from B1/B2 (11), B3 and B3-env (100000)
# Restartable: chunks whose manifest exists are skipped.
set -u
cd /home/fer/tesis/sensor-agnostic-underwater-localization
PY=/home/fer/miniconda3/envs/torch/bin/python
OUT=${OUT:-./data/b1b2}
RAW=$OUT/hermite_distinct
PROC=$RAW/processed/geometry_split
L=${LOGDIR:-scratch/gen_b1b2}
TOTAL=${TOTAL:-20000}; CHUNK=${CHUNK:-1000}; LANES=${LANES:-5}; NOP=${NOP:-10}; NTRAJ=${NTRAJ:-6}
SPLIT=${SPLIT:-"16000 2000 2000"}
read NTR NVA NTE <<< "$SPLIT"
mkdir -p $L

GEN="task=random method=hermite
 channel.df=50.0 channel.signal_type=sinusoid channel.absolute_delay=false
 channel.matched_filter=false channel.save_channel_h=false
 channel.n_traj=${NTRAJ} channel.ppt=50 channel.channel_options=[0.1] channel.snr=10.0
 channel.master_seed=200000 channel.nop=${NOP}
 random_task.layout.aperture_frac=0.5 random_task.layout.offset_frac=0.3
 random_task.distinct_trajectories=true
 random_task.environment.enabled=true random_task.environment.env_seed_offset=50000
 random_task.n_position_sets=${TOTAL} random_task.out_dir=${OUT}"

NCH=$(( (TOTAL + CHUNK - 1) / CHUNK ))
lane() {
  local k=$1 c a b m
  for (( c=k; c<NCH; c+=LANES )); do
    a=$(( c * CHUNK )); b=$(( a + CHUNK )); [ $b -gt $TOTAL ] && b=$TOTAL
    m=$(printf "%s/_manifest_%06d_%06d.pkl" $RAW $a $b)
    if [ -f "$m" ]; then echo "lane $k chunk $c [$a,$b) exists, skipped"; continue; fi
    echo "lane $k chunk $c [$a,$b) start $(date '+%F %T')"
    nice -n 10 $PY data/generate.py $GEN random_task.start_set=$a random_task.end_set=$b \
        > $L/chunk_$(printf %02d $c).log 2>&1
    echo "lane $k chunk $c [$a,$b) exit $? $(date '+%F %T')"
  done
}

echo "=== GENERATION START $(date '+%F %T') ==="
S=$(date +%s)
for k in $(seq 0 $((LANES-1))); do lane $k > $L/lane_$k.log 2>&1 & done
wait
echo "=== GENERATION DONE $(date '+%F %T') -- $(( $(date +%s)-S )) s ==="
N=$(ls -d $RAW/position_set_* 2>/dev/null | wc -l)
echo "  deployments on disk: $N / $TOTAL, raw $(du -sh $OUT | cut -f1)"
[ "$N" -ne "$TOTAL" ] && { echo "  !! INCOMPLETE"; grep -il "error\|traceback" $L/chunk_*.log; exit 1; }

echo "=== PROCESSING $(date '+%F %T') ==="
S=$(date +%s)
$PY -u data/process_data.py --mode geometry --data-root $RAW --method hermite_distinct \
    --save-dir $RAW/processed --train-geoms $NTR --val-geoms $NVA --test-geoms $NTE > $L/process.log 2>&1
echo "  process exit $? ($(( $(date +%s)-S )) s)"; tail -n 4 $L/process.log
echo "=== DATA CHECKS $(date '+%F %T') ==="
$PY -u scratch/check_b1b2.py --raw $RAW --proc $PROC --b1-raw data/pfn10kd/hermite_distinct > $L/checks.log 2>&1
echo "  checks exit $?"; cat $L/checks.log
echo "=== B1B2 ALL DONE $(date '+%F %T') ==="
