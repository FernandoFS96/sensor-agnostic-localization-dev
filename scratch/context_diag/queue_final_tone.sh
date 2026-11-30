#!/usr/bin/env bash
# Tone finals (approved 24 Nov 2026; configurations in notes "Current state" / 13.30). GPU lane 1, one run at a time.
# Recipe = the chirp B2 finals' (2.57 M, window context, GPS label noise U(0, 5) m, 48 transits per batch, lr 3e-4,
# 160k steps) with validation draws fixed per epoch. Per benchmark: model (3 seeds), gate-closed ablation (3), and
# on B2 / B1+B2 the true-environment bound (same network, context branch off, true environment as input; 2 seeds).
#   B2     data/pathD (400 epochs, warm-up 10)
#   B1+B2  data/b1b2/cells/g16000_t6 (80 epochs x 2000 steps, warm-up 2)
#   B1     data/pfn10kd, theta 0.1 only (data.thetas=[0.1]: 24 000 transits, 320 epochs, warm-up 8)
# Each benchmark is evaluated right after its runs (eval seeds 0-2 unless stated; the chirp B2 suite + the tone
# drift copies, the same-transit fallback, cross-evaluations; context controls; intervals).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
export TQDM_DISABLE=1
SMALL="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2 data.context.sample_mode=window
 data.calib_label_noise_m=5"
ck() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }
tr() {  # tr <data dir or cell> <exp name> <seed> <overrides...>
  local dd=$1 name=$2 s=$3; shift 3
  TRAIN_DD=$dd $L/run_ctxreg_b2_r80k.sh $s $name "$@" > $L/train_${name}_s$s.log 2>&1
  echo "  trained $name s$s exit $? $(date '+%F %T')"
}
ev() {  # ev <data dir> <tag> <extra args> <models...>
  local dd=$1 tag=$2 extra=$3; shift 3
  $PY scripts/eval/eval_calibration.py --data-dir $dd --models "$@" $extra --out-dir $O/$tag > $L/$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
evm() {  # evm <data dir> <tag> <manifest glob> <extra args> <models...>: with the bound's true environments
  local dd=$1 tag=$2 em=$3 extra=$4; shift 4
  $PY scripts/eval/eval_calibration.py --data-dir $dd --models "$@" $extra --env-manifests "$em" --out-dir $O/$tag > $L/$tag.log 2>&1
  echo "  $tag exit $? $(date '+%F %T')"
}
seeds() { local s out=""; for s in $(seq 0 $(($2 - 1))); do out="$out $3=$(ck $1 $s)"; done; echo $out; }
GATE="model.spatial.ctx_gate=false"
BOUND="model.spatial.ctx_gate=false model.spatial.env_input=[h0,hr0,c,c2f,k]"
echo "queue start $(date '+%F %T')"

# ---------------- tone B2 ----------------
D2=data/pathD/hermite_distinct/processed/geometry_split; M2="data/pathD/hermite_distinct/_manifest_*.pkl"
N=PD_B_lean_win_d192_l6_f2_r160k_ln5; A=PD_B_nogate_win_d192_l6_f2_r160k_ln5; B=PD_B_bound_win_d192_l6_f2_r160k_ln5
EP="training.epochs=400 training.warmup_epochs=10"
for s in 0 1 2; do tr $D2 $N $s $SMALL $EP; done
for s in 0 1 2; do tr $D2 $A $s $SMALL $EP $GATE; done
for s in 0 1; do tr $D2 $B $s $SMALL $EP $BOUND "data.env_input_manifests='$M2'"; done
NEW=$(seeds $N 3 new); ABL=$(seeds $A 3 nogate); BND=$(seeds $B 2 bound)
REF="C80=$(ck PD_B_ctxreg_attn_lean_r80k 0) C80=$(ck PD_B_ctxreg_attn_lean_r80k 1) pfn80=$(ck PD_B_pfnset_r80k 0) pfn80=$(ck PD_B_pfnset_r80k 1)"
E="--ensemble --save-per-transit"
evm $D2 fin_b2_n10 "$M2" "$E --n-ctx 10" $NEW $ABL $BND $REF
ev $D2 fin_b2_n1 "$E --n-ctx 1" $NEW $REF
ev $D2 fin_b2_n40 "$E --n-ctx 40" $NEW $REF
for sd in 2 5; do ev $D2 fin_b2_n10_ln$sd "$E --n-ctx 10 --label-noise $sd" $NEW $REF; done
ev $D2 fin_b2_n10_random "--n-ctx 10 --ctx-start random" $NEW $REF
for k in 3 5 7; do evm $D2 fin_b2_n10_drop$k "$M2" "--n-ctx 10 --drop $k" $NEW $ABL $BND $REF; done
for tag in d0 d3h1 d10h3 c3 c10 h1 h3; do
  ev $D2 fin_b2_drift_${tag}_n10 "--n-ctx 10 --ctx-data-dir data/drift/pathD_$tag/hermite_distinct/processed/geometry_split" $NEW
done
for n in 1 10 30; do ev $D2 fin_b2_st_n$n "--n-ctx $n --self-donor --score-after-ctx" $NEW $ABL; done
$PY $L/ctx_controls.py --data-dir $D2 --models s0=$(ck $N 0) s1=$(ck $N 1) s2=$(ck $N 2) --tag fin_b2_controls \
    --conds calib_n10,empty,foreign,perm_y,shift_y10 > $L/fin_b2_controls.log 2>&1
echo "  fin_b2_controls exit $? $(date '+%F %T')"
$PY $L/split_check.py $O/fin_b2_n10/per_transit.npz > $L/fin_b2_intervals.log 2>&1
echo "=== TONE B2 DONE $(date '+%F %T') ==="

# ---------------- tone B1+B2 ----------------
C12=data/b1b2/cells/g16000_t6; D12=data/b1b2/hermite_distinct/processed/geometry_split; M12="data/b1b2/hermite_distinct/_manifest_*.pkl"
N=B12_lean_win_d192_l6_f2_r160k_ln5; A=B12_nogate_win_d192_l6_f2_r160k_ln5; B=B12_bound_win_d192_l6_f2_r160k_ln5
EP="training.epochs=80 training.warmup_epochs=2"
for s in 0 1 2; do tr $C12 $N $s $SMALL $EP; done
for s in 0 1 2; do tr $C12 $A $s $SMALL $EP $GATE; done
for s in 0 1; do tr $C12 $B $s $SMALL $EP $BOUND "data.env_input_manifests='$M12'"; done
NEW=$(seeds $N 3 new); ABL=$(seeds $A 3 nogate); BND=$(seeds $B 2 bound)
REF="small80=$(ck B12_small_win_g16k 0) C80=$(ck B12_lean_win_g8k 0)"
E="--ensemble --save-per-transit"
evm $D12 fin_b12_n10 "$M12" "$E --n-ctx 10" $NEW $ABL $BND $REF
ev $D12 fin_b12_n1 "$E --n-ctx 1" $NEW $REF
ev $D12 fin_b12_n40 "$E --n-ctx 40" $NEW $REF
for sd in 2 5; do ev $D12 fin_b12_n10_ln$sd "$E --n-ctx 10 --label-noise $sd" $NEW $REF; done
ev $D12 fin_b12_n10_random "--n-ctx 10 --ctx-start random" $NEW $REF
for k in 3 5 7; do evm $D12 fin_b12_n10_drop$k "$M12" "--n-ctx 10 --drop $k" $NEW $ABL $BND $REF; done
for n in 1 10 30; do ev $D12 fin_b12_st_n$n "--n-ctx $n --self-donor --score-after-ctx" $NEW $ABL; done
# cross-evaluation: the generalist on B2 and on B1 (theta 0.1 half read from the per-transit file)
ev $D2 fin_b12_on_b2_n10 "--ensemble --save-per-transit --n-ctx 10" $NEW $ABL
ev data/pfn10kd/hermite_distinct/processed/geometry_split fin_b12_on_b1_n10 "--save-per-transit --n-ctx 10" $NEW $ABL
$PY $L/ctx_controls.py --data-dir $D12 --models s0=$(ck $N 0) s1=$(ck $N 1) s2=$(ck $N 2) --max-gids 400 --tag fin_b12_controls \
    --conds calib_n10,empty,foreign,perm_y,shift_y10 > $L/fin_b12_controls.log 2>&1
echo "  fin_b12_controls exit $? $(date '+%F %T')"
$PY $L/split_check.py $O/fin_b12_n10/per_transit.npz > $L/fin_b12_intervals.log 2>&1
$PY $L/split_check.py --theta 0.1 $O/fin_b12_on_b1_n10/per_transit.npz >> $L/fin_b12_intervals.log 2>&1
echo "=== TONE B1+B2 DONE $(date '+%F %T') ==="

# ---------------- tone B1 (theta 0.1) ----------------
D1=data/pfn10kd/hermite_distinct/processed/geometry_split
N=CL_B_lean_win_d192_l6_f2_r160k_ln5_th01; A=CL_B_nogate_win_d192_l6_f2_r160k_ln5_th01
EP="training.epochs=320 training.warmup_epochs=8 data.thetas=[0.1]"
for s in 0 1 2; do tr $D1 $N $s $SMALL $EP; done
for s in 0 1 2; do tr $D1 $A $s $SMALL $EP $GATE; done
NEW=$(seeds $N 3 new); ABL=$(seeds $A 3 nogate)
REF="attn80=$(ck CL_B_ctxreg_attn_r80k 0) attn80=$(ck CL_B_ctxreg_attn_r80k 1) nogate80=$(ck CL_B_ctxreg_nogate_r80k 0) nogate80=$(ck CL_B_ctxreg_nogate_r80k 1)"
E="--ensemble --save-per-transit"
ev $D1 fin_b1_n10 "$E --n-ctx 10" $NEW $ABL $REF
ev $D1 fin_b1_n40 "$E --n-ctx 40" $NEW $ABL
for k in 3 5 7; do ev $D1 fin_b1_n10_drop$k "--n-ctx 10 --drop $k --save-per-transit" $NEW $ABL; done
$PY $L/ctx_controls.py --data-dir $D1 --models s0=$(ck $N 0) s1=$(ck $N 1) s2=$(ck $N 2) --max-gids 400 --tag fin_b1_controls \
    --conds calib_n10,empty,foreign,perm_y,shift_y10 > $L/fin_b1_controls.log 2>&1
echo "  fin_b1_controls exit $? $(date '+%F %T')"
for f in fin_b1_n10 fin_b1_n40 fin_b1_n10_drop3 fin_b1_n10_drop5 fin_b1_n10_drop7; do
  $PY $L/split_check.py --theta 0.1 $O/$f/per_transit.npz
done > $L/fin_b1_intervals.log 2>&1
echo "=== TONE B1 DONE $(date '+%F %T') ==="
echo "=== FINAL TONE DONE $(date '+%F %T') ==="
