#!/usr/bin/env bash
# CPU part of the fallback and drift tests (approved 20 Nov 2026, notes 13.21). Runs now, beside the GPU queue.
#  A. same-transit fallback, classical and path-extrapolation baselines:
#     geo_classical_env.py --self-donor on B3-env (fully classical, n 20 30) and B3 (environment known,
#     n 20 30); classical_drop_b2.py --self-donor on chirp B2 (n 1 10 30); extrap_baseline.py on every
#     benchmark (tone B2, B1+B2, chirp B2: n 1 10 30; B3, B3-env: n 20 30).
#  B. drift test data: tone B2 and chirp B2 regenerated (same seeds: same layout, paths, environments)
#     with the environment drifted per deployment by +-dc m/s and +-dh m (random signs): d0 (control,
#     a fresh recording without drift), d3h1 (3 m/s, 1 m), d10h3 (10 m/s, 3 m). Processed with B2's
#     frozen split, checked against the original (held-out paths and layout identical; d0 peak ranges),
#     raw position sets deleted afterwards (manifests kept). Then the chirp classical under drift.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python
TONE=data/pathD/hermite_distinct/processed/geometry_split
CHIRP=data/pathD_chirp/hermite_distinct/processed_delay/geometry_split
B12=data/b1b2/hermite_distinct/processed/geometry_split
B3=data/calib_10k/hermite_distinct/processed_delay/geometry_split
B3E=data/calib_env/hermite_distinct/processed_delay/geometry_split
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
echo "queue start $(date '+%F %T')"
# ---- A. same-transit baselines (in the background while B generates) ----
( nice -n 5 $PY -u $L/geo_classical_env.py --data-dir $B3E --raw data/calib_env/hermite_distinct --n 20 30 --variants full --self-donor > $L/st_b3env_classical.log 2>&1
  echo "  st B3-env classical exit $? $(date '+%F %T')" ) &
( nice -n 5 $PY -u $L/geo_classical_env.py --data-dir $B3 --fixed-env 1500,49 --n 20 30 --variants true_env --self-donor > $L/st_b3_classical.log 2>&1
  echo "  st B3 classical exit $? $(date '+%F %T')" ) &
( for n in 1 10 30; do nice -n 5 $PY -u $L/classical_drop_b2.py --data-dir $CHIRP --drops 0 --n-ctx $n --self-donor > $L/st_b2c_classical_n$n.log 2>&1; done
  echo "  st chirp B2 classical done $(date '+%F %T')"
  for d in TONE B12 CHIRP; do nice -n 5 $PY -u $L/extrap_baseline.py --data-dir ${!d} --n-ctx 1 10 30 > $L/st_extrap_$d.log 2>&1; done
  for d in B3 B3E; do nice -n 5 $PY -u $L/extrap_baseline.py --data-dir ${!d} --n-ctx 20 30 --eval-seeds 0 > $L/st_extrap_$d.log 2>&1; done
  echo "  st extrapolation baselines done $(date '+%F %T')" ) &
# ---- B. drift copies ----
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
copy tone d0 0 0; copy tone d3h1 3 1; copy tone d10h3 10 3
copy chirp d0 0 0; copy chirp d3h1 3 1; copy chirp d10h3 10 3
echo "  DRIFT DATA DONE $(date '+%F %T')"
for tag in d0 d3h1 d10h3; do
  for n in 10 40; do
    nice -n 5 $PY -u $L/classical_drop_b2.py --data-dir $CHIRP --drops 0 --n-ctx $n \
        --ctx-data-dir data/drift/pathD_chirp_$tag/hermite_distinct/processed_delay/geometry_split > $L/drift_b2c_classical_${tag}_n$n.log 2>&1
  done
done
echo "  drift chirp classical done $(date '+%F %T')"
wait
echo "=== FALLBACK CPU DONE $(date '+%F %T') ==="
