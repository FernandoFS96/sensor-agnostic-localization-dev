#!/usr/bin/env bash
# Paired deployment-level tables of the token-weight follow-up (notes/fska_pfn/token_weight_b2_results.md): all variants
# against the trained softmax, the per-pass variants against fix_uniform (condition 2 -> 3) and the constant against
# the per-pass variants (3 -> 4); pooled over the three training seeds and for each seed alone (--train-seed).
# TAG=token (default; all blocks) or TAG=token_blocks (one block at a time, MODELS given). Writes $R/analysis/.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
source scratch/fska_pfn/common_b2.sh
R=output/fska_pfn/b2_v3_token; O=$R/analysis; V=$R/val; TAG=${TAG:-token}; mkdir -p $O
MODELS=${MODELS:-"softmax fixu pass passrest passdiag const allu"}
C=(--cond nominal=$V/${TAG}_nominal d0=$V/${TAG}_d0 h1=$V/${TAG}_h1 --contrast nominal:d0 d0:h1)
PT() { local out=$1; shift; "$PY" scripts/eval/paired_transits.py "${C[@]}" --models $MODELS "$@" --out $O/$out > $O/$out.log 2>&1; echo "$out exit $?"; }
for s in ${SEEDSET:-all 0 1 2}; do
  sx=""; sa=(); [ $s != all ] && { sx=_s$s; sa=(--train-seed $s); }
  for ref in ${REFS:-softmax fixu passrest passdiag pass}; do PT ${TAG}_vs_${ref}$sx --ref $ref "${sa[@]}"; done
done
echo "wrote $O"
