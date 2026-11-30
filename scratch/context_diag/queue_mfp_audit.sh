#!/usr/bin/env bash
# MFP audit on tone B2 (open issue 2, approved 24 Nov 2026): is the 13.5 m MFP-with-focalization baseline weak
# because of its search (40 random draws + Nelder-Mead from the 2 best, ~140 evaluations per fit) or its 10
# calibration points? Every 4th held-out deployment (200 of 800). Fits on the CPU (b2_focal.py, 40 processes,
# beside the GPU training), then MFP with each fitted environment (b2_mfp.py --env focal, GPU, minutes).
#   base       the existing fits (b2_focal.npz) restricted to the subset (same deployments, no refit)
#   search10   400 random draws + Nelder-Mead 200 evaluations from the 4 best (~1200 evaluations per fit)
#   n40        40 calibration points, default search
#   n40s10     40 calibration points + the stronger search (the strongest baseline variant)
#   truedepth  diagnostic: water depth and receiver height at their TRUE values, c, c2/c, k fitted
#   onlyc      diagnostic: everything true except c, fitted on an even 71-point grid (1 m/s) + Nelder-Mead
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; C=output/eval_paper/mfp/cache
F="$PY scripts/eval/mfp/b2_focal.py --every 4 --procs 40"
echo "start $(date '+%F %T')"
$PY - <<'PYEOF'
import numpy as np
C = "output/eval_paper/mfp/cache"; a = np.load(f"{C}/b2_focal.npz")
keep = np.isin(a["gids"], np.sort(a["gids"])[::4])
np.savez(f"{C}/b2_focal_audit_base.npz", **{k: (a[k][keep] if a[k].ndim and a[k].shape[0] == len(a["gids"]) and k != "h" else a[k]) for k in a.files})
print(f"base subset: {keep.sum()} deployments")
PYEOF
fitv() {  # fitv <tag> <args...>
  local tag=$1; shift
  $F --out b2_focal_audit_$tag.npz "$@" > $L/mfp_audit_fit_$tag.log 2>&1
  echo "  fit $tag exit $? $(date '+%F %T'): $(grep 'median |error|' $L/mfp_audit_fit_$tag.log)"
}
mfp() {  # mfp <tag>
  $PY scripts/eval/mfp/b2_mfp.py --env focal --focal b2_focal_audit_$1.npz --tag audit_$1 > $L/mfp_audit_mfp_$1.log 2>&1
  echo "  mfp $1 exit $? $(date '+%F %T'): $(grep 'MAE all points' $L/mfp_audit_mfp_$1.log)"
}
mfp base
fitv n40 --nctx 40; mfp n40
fitv truedepth --fix h0,hr0; mfp truedepth
fitv onlyc --fix h0,hr0,c2f,k --n-rand 71; mfp onlyc
fitv search10 --n-rand 400 --n-nm 200 --n-starts 4; mfp search10
fitv n40s10 --nctx 40 --n-rand 400 --n-nm 200 --n-starts 4; mfp n40s10
echo "=== MFP AUDIT DONE $(date '+%F %T') ==="
