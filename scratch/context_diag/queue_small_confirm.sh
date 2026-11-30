#!/usr/bin/env bash
# Confirmation round for the 2.57 M size (d192, 6 layers, feed-forward 2x; approved 18 November 2026,
# notes 13.14): the model and its gate-closed ablation at the SAME settings (identical overrides plus
# model.spatial.ctx_gate=false, which builds no context branch), 80k recipe, window calibration
# training, on tone B2 and chirp B2. Two runs at a time on the GPU.
#   tone B2   PD_B_lean_win_d192_l6_f2         s1 (s0 from the size sweep)
#             PD_B_nogate_win_d192_l6_f2       s0, s1
#   chirp B2  PD_B_lean_win_d192_l6_f2_chirp   s0, s1
#             PD_B_nogate_win_d192_l6_f2_chirp s0, s1, s2 (the chirp ablation was seed-unstable at d256)
# Evaluation per dataset (float32, eval seeds 0,1,2): 10 calibration points from the first point and
# from a random start, 1 and 40 points, sensors lost 3/5/7, the window profile, and the context
# controls for the model (empty, other deployment, permuted labels, shifted labels).
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
TONE=data/pathD/hermite_distinct/processed/geometry_split
CHIRP=data/pathD_chirp/hermite_distinct/processed_delay/geometry_split
export TQDM_DISABLE=1
SMALL="model.spatial.ctx_mode=attn model.spatial.ctx_share=true model.spatial.ctx_pool_layers=0 data.context.sample_mode=window
 model.spatial.ctx_attn_layers=[1,2,5,6] model.spatial.set_d_model=192 model.spatial.set_ffn_mult=2"

job() {  # job <dataset dir> <exp name> <seed> [extra overrides]
  local dd=$1 name=$2 s=$3; shift 3
  TRAIN_DD=$dd $L/run_ctxreg_b2_r80k.sh $s $name $SMALL "$@" > $L/train_${name}_s$s.log 2>&1
  echo "  trained $name s$s exit $? $(date '+%F %T')"
}
ckpt() { echo "$(ls -d output/hydra/training/*/$1/seed_$2 | tail -1)/best.pt"; }

evaluate() {  # evaluate <dataset dir> <tag> <model exp> <ablation exp> <model seeds> <ablation seeds>
  local dd=$1 tag=$2 me=$3 ae=$4 ms=$5 as=$6 M="" A="" C="" s
  for s in $ms; do M="$M small=$(ckpt $me $s)"; C="$C s$s=$(ckpt $me $s)"; done
  for s in $as; do A="$A nogate=$(ckpt $ae $s)"; done
  for st in first random; do
    $PY scripts/eval/eval_calibration.py --data-dir $dd --models $M $A --n-ctx 10 --ctx-start $st \
        --out-dir $O/${tag}_n10_$st > $L/${tag}_n10_$st.log 2>&1
  done
  for n in 1 40; do
    $PY scripts/eval/eval_calibration.py --data-dir $dd --models $M --n-ctx $n \
        --out-dir $O/${tag}_n$n > $L/${tag}_n$n.log 2>&1
  done
  for k in 3 5 7; do
    $PY scripts/eval/eval_calibration.py --data-dir $dd --models $M $A --n-ctx 10 --drop $k \
        --out-dir $O/${tag}_n10_drop$k > $L/${tag}_n10_drop$k.log 2>&1
  done
  $PY $L/ctx_window.py --data-dir $dd --n 10 --models $C > $L/${tag}_window.log 2>&1
  $PY $L/ctx_controls.py --data-dir $dd --models $C --tag ${tag}_controls \
      --conds calib_n10,empty,foreign,perm_y,shift_y10 > $L/${tag}_controls.log 2>&1
  echo "  evaluated $tag $(date '+%F %T')"
}

echo "queue start $(date '+%F %T')"
job $TONE  PD_B_lean_win_d192_l6_f2 1 &
job $TONE  PD_B_nogate_win_d192_l6_f2 0 model.spatial.ctx_gate=false &
wait
job $TONE  PD_B_nogate_win_d192_l6_f2 1 model.spatial.ctx_gate=false &
job $CHIRP PD_B_lean_win_d192_l6_f2_chirp 0 &
wait
evaluate $TONE b2_small PD_B_lean_win_d192_l6_f2 PD_B_nogate_win_d192_l6_f2 "0 1" "0 1" &
job $CHIRP PD_B_lean_win_d192_l6_f2_chirp 1 &
job $CHIRP PD_B_nogate_win_d192_l6_f2_chirp 0 model.spatial.ctx_gate=false &
wait
job $CHIRP PD_B_nogate_win_d192_l6_f2_chirp 1 model.spatial.ctx_gate=false &
job $CHIRP PD_B_nogate_win_d192_l6_f2_chirp 2 model.spatial.ctx_gate=false &
wait
evaluate $CHIRP b2c_small PD_B_lean_win_d192_l6_f2_chirp PD_B_nogate_win_d192_l6_f2_chirp "0 1" "0 1 2"
echo "=== SMALL CONFIRM DONE $(date '+%F %T') ==="
