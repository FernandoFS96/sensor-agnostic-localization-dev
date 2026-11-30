#!/usr/bin/env bash
# Remainder of queue_final_b3_pilot.sh (user-approved 25 Nov 2026 23:30): that queue was stopped while B3 s1 trained (the
# run continues; its wrapper PID is $1). Two parallel parts: (a) the B3-env suite + its paired tests NOW (all 5 B3-env
# seeds are trained), (b) wait for B3 s1, train B3 s2-4, the B3 suite + paired. Commands copied unchanged from
# queue_final_b3_pilot.sh; the paired output is split per benchmark (pfin_paired_{b3e,b3}.log, then concatenated into
# pfin_paired.log as before). Log: appended to queue_final_b3_pilot.log (same markers).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
F3=data/calib_10k/hermite_distinct/processed_delay/geometry_split
F3E=data/calib_env/hermite_distinct/processed_delay/geometry_split
export TQDM_DISABLE=1
SMALL="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2 data.context.sample_mode=window"
CTX="data.context.min=10 data.context.max=50 data.context.eval=40"
GEO="model.frame=absolute model.spatial.ctx_geometry=true"
LN="data.calib_label_noise_m=5"
PIL="model.spatial.geo_type=pilot model.spatial.geo_pilot_d=96 model.spatial.geo_pilot_layers=4 model.spatial.geo_pilot_xlayers=2
 model.spatial.geo_pilot_init=$PWD/output/eval_paper/context_diag/pilot/est_fresh_ref1_160k_d96_l4x2_ft30k_out.pt model.spatial.geo_detach=true"
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
tr() {  # tr <train cell> <exp name> <seed> <overrides...>
  local dd=$1 name=$2 s=$3; shift 3
  TRAIN_DD=$dd $L/run_ctxreg_b2_r80k.sh $s $name "$@" > $L/train_${name}_s$s.log 2>&1
  echo "  trained $name s$s exit $? $(date '+%F %T')"
}
ev() {  # ev <data dir> <tag> <extra args> <models...>
  local dd=$1 tag=$2 extra=$3; shift 3
  $PY scripts/eval/eval_calibration.py --data-dir $dd --models "$@" --eval-seeds 0 $extra --out-dir $O/$tag > $L/$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
N3=B3_small_win_pilot96_warm_r160k_ln5_det; NE=B3E_small_win_pilot96_warm_r160k_ln5_det
SRC3=$PWD/$(ck B3_small_win_pe15_r80k 0); SRCE=$PWD/$(ck B3E_small_win_pe15_r80k 0)
b3()  { tr data/calib_10k/cells/g8000_t10 $N3 $1 $SMALL $CTX training.epochs=96 training.warmup_epochs=3 $GEO $LN training.init_from=$SRC3 $PIL; }
suite() {  # suite <b3e|b3>: queue_final_b3_pilot.sh lines 43-60
  local b=$1 F N OLDN NEW="" OLD="" GS="" s n sd k t
  if [ $b = b3e ]; then F=$F3E; N=$NE; OLDN=B3E_small_win_geo_warm_r160k_ln5; else F=$F3; N=$N3; OLDN=B3_small_win_geo_warm_r160k_ln5; fi
  for s in 0 1 2 3 4; do NEW="$NEW new=$(ck $N $s)"; OLD="$OLD old=$(ck $OLDN $s)"; GS="$GS s$s=$(ck $N $s)"; done
  for n in 20 30 40 50; do
    ev $F pfin_${b}_n$n "--n-ctx $n --ensemble --save-per-transit" $NEW $OLD
  done
  for n in 20 30; do
    for sd in 2 5; do ev $F pfin_${b}_n${n}_ln$sd "--n-ctx $n --label-noise $sd --ensemble --save-per-transit" $NEW $OLD; done
  done
  for k in 3 5; do ev $F pfin_${b}_n30_drop$k "--n-ctx 30 --drop $k --ensemble --save-per-transit" $NEW $OLD; done
  $PY $L/geo_eval.py --data-dir $F --models $GS --ns 20,30,40,50 --tag pfin_${b}_geo > $L/pfin_${b}_geo.log 2>&1
  echo "  pfin_${b}_geo exit $? $(date '+%F %T')"
  $PY $L/ctx_controls.py --data-dir $F --models $GS --max-gids 200 --tag pfin_${b}_controls \
      --conds calib_n30,calib_n20,empty,perm_y,foreign > $L/pfin_${b}_controls.log 2>&1
  echo "  pfin_${b}_controls exit $? $(date '+%F %T')"
  for t in pfin_${b}_n20 pfin_${b}_n30 pfin_${b}_n40 pfin_${b}_n20_ln2 pfin_${b}_n20_ln5 pfin_${b}_n30_ln2 pfin_${b}_n30_ln5; do
    $PY $L/split_check.py $O/$t/per_transit.npz
  done > $L/pfin_${b}_intervals.log 2>&1
}
C=$O/classical_b3_eiv
paired() {  # paired <b3|b3e>: queue_final_b3_pilot.sh lines 65-76 for one benchmark
  local b=$1 V0 V n sd
  if [ $b = b3 ]; then V0="true_env"; V="true_env true_env_eiv"; else V0="full"; V="full full_eiv"; fi
  for n in 20 30; do
    $PY $L/paired_cmp.py $O/pfin_${b}_n$n/per_transit.npz $C/${b}_ln0.npz --models new new_ens --variants $V0 --n $n
    for sd in 2 5; do
      $PY $L/paired_cmp.py $O/pfin_${b}_n${n}_ln$sd/per_transit.npz $C/${b}_ln$sd.npz --models new new_ens --variants $V --n $n
    done
  done
  for n in 40 50; do
    $PY $L/paired_cmp.py $O/pfin_${b}_n$n/per_transit.npz $C/${b}_ln0_n$n.npz --models new new_ens --variants $V0 --n $n
  done
}
WAITPID=$1
echo "split queue start $(date '+%F %T') (B3 s1 running, wrapper PID $WAITPID)"
( suite b3e; paired b3e > $L/pfin_paired_b3e.log 2>&1; echo "  paired b3e exit $? $(date '+%F %T')"
  echo "  B3-ENV SUITE DONE $(date '+%F %T')" ) &
( while kill -0 $WAITPID 2>/dev/null; do sleep 120; done
  echo "  trained $N3 s1 (started by the original queue): $(grep -c 'done. best val' $L/train_${N3}_s1.log) completion line(s) $(date '+%F %T')"
  for s in 2 3 4; do b3 $s; done
  echo "  TRAINING DONE $(date '+%F %T')"
  suite b3; paired b3 > $L/pfin_paired_b3.log 2>&1; echo "  paired b3 exit $? $(date '+%F %T')" ) &
wait
cat $L/pfin_paired_b3.log $L/pfin_paired_b3e.log > $L/pfin_paired.log
echo "=== FINAL B3 PILOT DONE $(date '+%F %T') ==="
