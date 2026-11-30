#!/usr/bin/env bash
# Tone drift split, sound speed vs depth (approved 20 Nov 2026, notes 13.25): tone B2 regenerated with only
# the sound speed drifted (c3 = +-3 m/s, c10 = +-10 m/s) or only the depth (h1 = +-1 m, h3 = +-3 m), same
# seeds and checks as queue_fallback_cpu.sh (copy() reused verbatim); two copies at a time on the CPU.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python
TONE=data/pathD/hermite_distinct/processed/geometry_split
CHIRP=data/pathD_chirp/hermite_distinct/processed_delay/geometry_split
GT="task=random method=hermite channel.df=50.0 channel.signal_type=sinusoid channel.absolute_delay=false
 channel.matched_filter=false channel.save_channel_h=false"
GC="task=random method=hermite channel.signal_type=chirp channel.absolute_delay=true channel.matched_filter=true
 channel.B=300 channel.df=0.5 channel.signal_n=2048 channel.save_channel_h=false"
COMMON="channel.n_traj=6 channel.ppt=50 channel.channel_options=[0.1] channel.snr=10.0 channel.master_seed=11 channel.nop=4
 random_task.layout.aperture_frac=0.5 random_task.layout.offset_frac=0.3 random_task.layout.fixed_seed=777
 random_task.distinct_trajectories=true random_task.environment.enabled=true random_task.n_position_sets=4000"
copy() {  # copy <tone|chirp> <tag> <dc> <dh>
  local sig=$1 tag=$2 dc=$3 dh=$4 base orig gen sub extra
  if [ $sig = tone ]; then base=pathD; orig=$TONE; gen=$GT; sub=processed; extra=""
  else base=pathD_chirp; orig=$CHIRP; gen=$GC; sub=processed_delay; extra="--delay-features --delay-df 0.5 --delay-roll 50"; fi
  local OUT=data/drift/${base}_$tag; local LG=$L/drift_${base}_$tag; mkdir -p $LG
  if [ -f $OUT/hermite_distinct/$sub/geometry_split/test_data.pkl ]; then echo "  $OUT exists, skipped"; return; fi
  echo "  generate $OUT (c +-$dc m/s, depth +-$dh m) $(date '+%F %T')"
  local pids=() i a b
  for i in 0 1 2 3 4 5 6 7; do
    a=$(( i * 500 )); b=$(( a + 500 ))
    nice -n 10 $PY data/generate.py $gen $COMMON random_task.out_dir=$OUT random_task.start_set=$a random_task.end_set=$b \
        random_task.environment.drift_c=$dc random_task.environment.drift_h0=$dh > $LG/shard_$i.log 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}"
  N=$(ls -d $OUT/hermite_distinct/position_set_* 2>/dev/null | wc -l)
  echo "  generated $N / 4000 $(date '+%F %T')"
  [ "$N" -ne 4000 ] && { echo "  !! INCOMPLETE $OUT"; return 1; }
  $PY -u data/process_data.py --mode geometry --data-root $OUT/hermite_distinct --method hermite_distinct \
      --save-dir $OUT/hermite_distinct/$sub --train-geoms 3200 --val-geoms 400 --test-geoms 400 \
      --splits-file ${orig}/splits.json $extra > $LG/process.log 2>&1
  echo "  processed exit $? $(date '+%F %T')"
  $PY - $orig $OUT/hermite_distinct/$sub/geometry_split $OUT/hermite_distinct $sig <<'PY' > $LG/check.log 2>&1
import sys, pickle, glob, numpy as np
o, d, raw, sig = sys.argv[1:5]
ok = True
for pool in ("val", "test"):
    A = {(s["geometry_id"], s["traj_id"]): s for s in pickle.load(open(f"{o}/{pool}_data.pkl", "rb"))}
    B = {(s["geometry_id"], s["traj_id"]): s for s in pickle.load(open(f"{d}/{pool}_data.pkl", "rb"))}
    same = set(A) == set(B)
    path = all(np.allclose(A[k]["y"][:, :2], B[k]["y"][:, :2], atol=1e-3) and np.allclose(A[k]["sensor_pos"][:, :2], B[k]["sensor_pos"][:, :2], atol=1e-3) for k in A)
    msg = f"{pool}: same transits {same}, paths and layout identical {path}"
    if sig == "chirp":   # peak range (features 10-19, km): drifted copy vs original
        dif = np.concatenate([(np.asarray(B[k]["X"])[:, 10:20] - np.asarray(A[k]["X"])[:, 10:20]).ravel() * 1000 for k in A])
        msg += f", peak-range change median {np.median(dif):+.2f} m, |change| median {np.median(np.abs(dif)):.2f} m"
    print(msg); ok &= same and path
env = {}
[env.update(pickle.load(open(f, "rb"))["environments"]) for f in glob.glob(f"{raw}/_manifest*.pkl")]
dc = np.array([e.get("drift_c", 0.0) for e in env.values()]); dh = np.array([e.get("drift_h0", 0.0) for e in env.values()])
print(f"environments {len(env)}, drift c values {sorted(set(dc.tolist()))}, depth values {sorted(set(dh.tolist()))}")
print("CHECK OK" if ok else "CHECK FAILED")
PY
  cat $LG/check.log | sed 's/^/    /'
  if grep -q "CHECK OK" $LG/check.log && [[ $OUT == data/drift/* ]]; then
    rm -rf $OUT/hermite_distinct/position_set_*; echo "  raw position sets removed, $(du -sh $OUT | cut -f1) kept"
  fi
}
echo "queue start $(date '+%F %T')"
( copy tone c3 3 0; copy tone c10 10 0 ) > $L/drift_split_laneA.log 2>&1 &
( copy tone h1 0 1; copy tone h3 0 3 ) > $L/drift_split_laneB.log 2>&1 &
wait
cat $L/drift_split_laneA.log $L/drift_split_laneB.log
echo "=== DRIFT SPLIT DATA DONE $(date '+%F %T') ==="
