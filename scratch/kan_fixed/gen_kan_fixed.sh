#!/usr/bin/env bash
# KAN hand-over datasets (26 Nov 2026): fixed array (layout.fixed_seed=777, the B2 array) and fixed
# environment (environment.enabled=false: channel defaults), 500 deployments x 6 transits x 50 points
# = 150 000 points per dataset. Four datasets: {tone, chirp} x {low, high} theta.
#   tone  low 0.1 / high 0.3  (tone is unlearnable above ~0.5: pilot, 40 sets)
#   chirp low 0.1 / high 1.0
# Every shard runs with channel.nop=1 (bit-reproducible); shards are disjoint position-set ranges.
# Layouts and trajectories depend only on the global set index, so the four datasets share the same
# array and the same transits; only the signal and theta differ.
set -u
cd /home/fer/tesis/sensor-agnostic-underwater-localization
PY=/home/fer/miniconda3/envs/torch/bin/python
OUT=./data/kan_fixed
L=scratch/kan_fixed/logs
mkdir -p $OUT $L
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TQDM_DISABLE=1
TOTAL=500

COMMON=(task=random method=hermite channel.n_traj=6 channel.ppt=50 channel.snr=10.0 channel.master_seed=11
        channel.nop=1 channel.save_channel_h=false channel.save_float32=true
        random_task.layout.aperture_frac=0.5 random_task.layout.offset_frac=0.3
        random_task.layout.fixed_seed=777 random_task.distinct_trajectories=true
        random_task.environment.enabled=false random_task.n_position_sets=$TOTAL)
CHIRP=(channel.df=0.5 channel.signal_type=chirp channel.absolute_delay=true channel.matched_filter=true
       channel.B=300 channel.signal_n=2048)

launch() {   # name theta nshards [extra args...]
  local name=$1 theta=$2 n=$3; shift 3
  (
    s=$(date +%s)
    for i in $(seq 0 $((n-1))); do
      a=$(( i * TOTAL / n )); b=$(( (i + 1) * TOTAL / n ))
      nice -n 10 $PY data/generate.py "${COMMON[@]}" "$@" "channel.channel_options=[$theta]" \
        random_task.start_set=$a random_task.end_set=$b random_task.out_dir=$OUT/$name \
        > $L/${name}_shard$i.log 2>&1 &
    done
    wait
    cnt=$(ls -d $OUT/$name/hermite_distinct/position_set_* 2>/dev/null | wc -l)
    echo "$name theta=$theta sets=$cnt/$TOTAL elapsed=$(( $(date +%s) - s )) s" > $L/$name.done
  ) &
}

echo "start $(date '+%F %T')" > $L/START
launch tone_low   0.1 4
launch tone_high  0.3 4
launch chirp_low  0.1 8  "${CHIRP[@]}"
launch chirp_high 1.0 12 "${CHIRP[@]}"
wait
echo "all done $(date '+%F %T')" > $L/ALL_DONE
