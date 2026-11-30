#!/usr/bin/env bash
# Model-mismatch test (approved 24 Nov 2026, notes 13.32): evaluation-only copies of the 800 held-out tone B2 and chirp
# B2 deployments, regenerated with the original seeds in a world neither side was told about; one factor at a time:
#   n0 nominal (reference, same generator settings)   f1a/f1b theta 0.2 / 0.4     f2a/f2b source 2 / 5 m deep
#   f3a/f3b seabed grade 0.5% / 2%                    f4a/f4b SNR 5 / 0 dB        f5a depth 120-150 m / f5b c 1540-1560 m/s
# Generation with one worker process per set (channel.nop=1: bit-reproducible, so a copy differs from n0 only by
# its factor), only the held-out sets (random_task.only_sets_file = the frozen splits), processed val + test only.
# Then: chirp learned (finals, 3 seeds + ensemble, gate-closed ablation) + robust LS (classical_drop_b2.py) + the LS
# ranging floor with the nominal environment (geo_classical_env.py reference line); tone learned after the tone B2
# finals; tone strong-search MFP (200 deployments, --every 4) + MFP with the nominal true environment after
# queue_mfp_strong.sh. Eval seed 0, 10 calibration points, exact labels. CPU at nice 10 (MFP at nice 5 as before).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag/mismatch; M=scripts/eval/mfp
export TQDM_DISABLE=1
mkdir -p $O $L/mismatch_logs; LG=$L/mismatch_logs
TONE=data/pathD/hermite_distinct/processed/geometry_split; CHIRP=data/pathD_chirp/hermite_distinct/processed_delay/geometry_split
GT="task=random method=hermite channel.df=50.0 channel.signal_type=sinusoid channel.absolute_delay=false
 channel.matched_filter=false channel.save_channel_h=false"
GC="task=random method=hermite channel.signal_type=chirp channel.absolute_delay=true channel.matched_filter=true
 channel.B=300 channel.df=0.5 channel.signal_n=2048 channel.save_channel_h=false"
COMMON="channel.n_traj=6 channel.ppt=50 channel.channel_options=[0.1] channel.snr=10.0 channel.master_seed=11 channel.nop=1
 random_task.layout.aperture_frac=0.5 random_task.layout.offset_frac=0.3 random_task.layout.fixed_seed=777
 random_task.distinct_trajectories=true random_task.environment.enabled=true random_task.n_position_sets=4000"
TAGS="n0 f1a f1b f2a f2b f3a f3b f4a f4b f5a f5b"
declare -A FX=( [n0]="" [f1a]="channel.channel_options=[0.2]" [f1b]="channel.channel_options=[0.4]"
  [f2a]="random_task.environment.zs=[2.0,2.0]" [f2b]="random_task.environment.zs=[5.0,5.0]"
  [f3a]="random_task.environment.slope=[0.005,0.005]" [f3b]="random_task.environment.slope=[0.02,0.02]"
  [f4a]="channel.snr=5.0" [f4b]="channel.snr=0.0"
  [f5a]="random_task.environment.h0=[120.0,150.0]" [f5b]="random_task.environment.c=[1540.0,1560.0]" )
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
echo "queue start $(date '+%F %T')"

gen() {  # gen <tone|chirp> <tag>
  local sig=$1 tag=$2 base orig g sub extra
  if [ $sig = tone ]; then base=pathD; orig=$TONE; g=$GT; sub=processed; extra=""
  else base=pathD_chirp; orig=$CHIRP; g=$GC; sub=processed_delay; extra="--delay-features --delay-df 0.5 --delay-roll 50"; fi
  local OUT=data/mismatch/${base}_$tag; local lg=$LG/gen_${base}_$tag; mkdir -p $lg
  if [ -f $OUT/hermite_distinct/$sub/geometry_split/test_data.pkl ]; then echo "  $OUT exists, skipped"; return; fi
  local pids=() i a b
  for i in 0 1 2 3 4 5 6 7; do
    a=$(( i * 500 )); b=$(( a + 500 ))
    nice -n 10 $PY data/generate.py $g $COMMON ${FX[$tag]} random_task.out_dir=$OUT random_task.start_set=$a random_task.end_set=$b \
        random_task.only_sets_file=$orig/splits.json > $lg/shard_$i.log 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}"
  local N=$(ls -d $OUT/hermite_distinct/position_set_* 2>/dev/null | wc -l)
  [ "$N" -ne 800 ] && { echo "  !! $OUT INCOMPLETE ($N / 800 sets)"; return 1; }
  nice -n 10 $PY -u data/process_data.py --mode geometry --data-root $OUT/hermite_distinct --method hermite_distinct \
      --save-dir $OUT/hermite_distinct/$sub --splits-file $orig/splits.json --pools val,test $extra > $lg/process.log 2>&1
  $PY - $orig data/mismatch/${base}_n0/hermite_distinct/$sub/geometry_split $OUT/hermite_distinct/$sub/geometry_split $OUT/hermite_distinct $sig $tag <<'PY' > $lg/check.log 2>&1
import sys, pickle, glob, numpy as np
orig, ref, d, raw, sig, tag = sys.argv[1:7]
def load(p):
    return {(s["geometry_id"], s["traj_id"]): s for pool in ("val", "test") for s in pickle.load(open(f"{p}/{pool}_data.pkl", "rb"))}
def envs(p):
    e = {}; [e.update(pickle.load(open(f, "rb"))["environments"]) for f in glob.glob(f"{p}/_manifest*.pkl")]; return e
B = load(d); ok = True
for name, p, r in (("original", orig, orig.replace("/processed_delay/geometry_split", "").replace("/processed/geometry_split", "")),
                   ("n0", ref, ref.replace("/processed_delay/geometry_split", "").replace("/processed/geometry_split", ""))):
    if name == "n0" and tag == "n0":
        continue
    A = load(p); EA, EB = envs(r), envs(raw)
    same = set(A) == set(B)
    path = same and all(np.allclose(A[k]["y"][:, :2], B[k]["y"][:, :2], atol=1e-3) and np.allclose(A[k]["sensor_pos"][:, :2], B[k]["sensor_pos"][:, :2], atol=1e-3) for k in A)
    keys = ["h0", "hr0", "c", "c2", "k"]
    diff = {k: float(np.max([abs(EA[g][k] - EB[g][k]) for g in EB])) for k in keys}
    msg = f"vs {name}: same transits {same}, paths and layout identical {path}, max env difference {diff}"
    if name == "n0":
        X = np.concatenate([np.asarray(A[k]["X"]).ravel() for k in list(A)[:300]]); Y = np.concatenate([np.asarray(B[k]["X"]).ravel() for k in list(A)[:300]])
        msg += f", feature correlation with n0 {np.corrcoef(X, Y)[0, 1]:.4f}"
    print(msg); ok &= same and path
E = envs(raw); print("environment extras:", sorted({k for e in E.values() for k in e} - {"h0", "ht0", "hr0", "c", "c2", "k"}),
                     "h0 range", round(min(e["h0"] for e in E.values()), 1), round(max(e["h0"] for e in E.values()), 1),
                     "c range", round(min(e["c"] for e in E.values()), 1), round(max(e["c"] for e in E.values()), 1))
if sig == "chirp":   # peak range against the nominal model (source at the surface, flat bottom, the drawn c / depth)
    r = []
    for k, s in list(B.items())[:1500]:
        e = E[k[0]]; y = np.asarray(s["y"])[:, :2]; sp = np.asarray(s["sensor_pos"])[:, :2]
        h = np.sqrt(((y[:, None] - sp[None]) ** 2).sum(-1)); R = np.asarray(s["X"])[:, 10:20] * 1000
        r.append((R - 1500 / e["c"] * np.sqrt(h ** 2 + (e["h0"] - e["hr0"]) ** 2)).ravel())
    r = np.concatenate(r); print(f"peak range against the nominal model: median {np.median(r):+.2f} m, sd (|r| < 20) {np.std(r[np.abs(r) < 20]):.2f} m, |r| > 20 m {np.mean(np.abs(r) > 20):.4f}")
print("CHECK OK" if ok else "CHECK FAILED")
PY
  sed 's/^/    /' $lg/check.log
  if grep -q "CHECK OK" $lg/check.log; then rm -rf $OUT/hermite_distinct/position_set_*; fi
  echo "  generated $OUT $(date '+%F %T')"
}

# ---------------- generation: tone lane and chirp lane in parallel ----------------
( for t in $TAGS; do gen tone $t; done; echo "  tone copies done $(date '+%F %T')" ) &
( for t in $TAGS; do gen chirp $t; done; echo "  chirp copies done $(date '+%F %T')" ) &
wait

# ---------------- chirp evaluation ----------------
NM=PD_B_lean_win_d192_l6_f2_chirp_r160k_ln5; NA=PD_B_nogate_win_d192_l6_f2_chirp_r160k_ln5
CM="new=$(ck $NM 0) new=$(ck $NM 1) new=$(ck $NM 2) nogate=$(ck $NA 0) nogate=$(ck $NA 1) nogate=$(ck $NA 2)"
for t in $TAGS; do
  D=data/mismatch/pathD_chirp_$t/hermite_distinct
  $PY scripts/eval/eval_calibration.py --data-dir $D/processed_delay/geometry_split --models $CM --eval-seeds 0 --n-ctx 10 \
      --ensemble --save-per-transit --out-dir $O/b2c_$t > $LG/eval_b2c_$t.log 2>&1
  echo "  learned chirp $t exit $? $(date '+%F %T')"
  OMP_NUM_THREADS=2 nice -n 10 $PY -u $L/classical_drop_b2.py --data-dir $D/processed_delay/geometry_split --drops 0 --eval-seeds 0 \
      --save-per-transit $O/b2c_$t/classical.npz > $LG/classical_b2c_$t.log 2>&1
  OMP_NUM_THREADS=2 nice -n 10 $PY -u $L/geo_classical_env.py --data-dir $D/processed_delay/geometry_split --raw $D --eval-protocol \
      --eval-seeds 0 --n 10 --variants true_pos > $LG/floor_b2c_$t.log 2>&1
  echo "  classical chirp $t exit $? $(date '+%F %T')"
done
echo "=== CHIRP MISMATCH DONE $(date '+%F %T') ==="

# ---------------- tone learned evaluation (after the tone B2 finals) ----------------
( until grep -q "TONE B2 DONE" $L/queue_final_tone.log 2>/dev/null; do sleep 600; done
  N=PD_B_lean_win_d192_l6_f2_r160k_ln5; A=PD_B_nogate_win_d192_l6_f2_r160k_ln5
  TM="new=$(ck $N 0) new=$(ck $N 1) new=$(ck $N 2) nogate=$(ck $A 0) nogate=$(ck $A 1) nogate=$(ck $A 2)"
  for t in $TAGS; do
    $PY scripts/eval/eval_calibration.py --data-dir data/mismatch/pathD_$t/hermite_distinct/processed/geometry_split --models $TM \
        --eval-seeds 0 --n-ctx 10 --ensemble --save-per-transit --out-dir $O/b2_$t > $LG/eval_b2_$t.log 2>&1
    echo "  learned tone $t exit $? $(date '+%F %T')"
  done
  echo "=== TONE LEARNED MISMATCH DONE $(date '+%F %T') ===" ) &

# ---------------- tone MFP (after queue_mfp_strong.sh) ----------------
( while pgrep -f "[q]ueue_mfp_strong.sh" > /dev/null; do sleep 600; done
  S="--n-rand 400 --n-nm 200 --n-starts 4 --procs 40"
  for t in $TAGS; do
    D=data/mismatch/pathD_$t/hermite_distinct
    nice -n 5 $PY -u $M/b2_focal.py $S --every 4 --data-root $D --out mm_tone_$t.npz > $LG/mfp_fit_$t.log 2>&1
    $PY -u $M/b2_mfp.py --env focal --focal mm_tone_$t.npz --data-dir $D/processed/geometry_split --tag "mismatch $t, strong search" \
        --save-per-transit $O/mfp_focal_$t.npz > $LG/mfp_focal_$t.log 2>&1
    echo "  MFP fitted $t exit $? $(date '+%F %T'): $(grep 'MAE all points' $LG/mfp_focal_$t.log | cut -c1-140)"
    case $t in f5a|f5b) ;; *)   # nominal true environment = the original B2 environments (b2_true.npz); not for F5
      $PY -u $M/b2_mfp.py --env true --data-dir $D/processed/geometry_split --tag "mismatch $t, nominal true environment" \
          --save-per-transit $O/mfp_true_$t.npz > $LG/mfp_true_$t.log 2>&1
      echo "  MFP true $t exit $? $(date '+%F %T'): $(grep 'MAE all points' $LG/mfp_true_$t.log | cut -c1-140)";;
    esac
  done
  echo "=== TONE MFP MISMATCH DONE $(date '+%F %T') ===" ) &
wait
echo "=== MISMATCH DONE $(date '+%F %T') ==="
