#!/usr/bin/env bash
# After queue_final_b3.sh (21 Nov 2026, notes 13.29): paired comparisons of the B3 / B3-env finals (new = 5 seeds
# averaged per transit, new_ens = their mixture) and the earlier warm models (old, old_ens) against the classical
# and errors-in-variables runs on the same transits (classical_b3_eiv/), plus median / p90 per transit.
cd /home/fer/tesis/sensor-agnostic-underwater-localization
L=scratch/context_diag; PY=/home/fer/miniconda3/envs/torch/bin/python; O=output/eval_paper/context_diag
C=$O/classical_b3_eiv
for b in b3 b3e; do
  if [ $b = b3 ]; then V0="true_env"; V="true_env true_env_eiv"; else V0="full"; V="full full_eiv"; fi
  for n in 20 30; do
    $PY $L/paired_cmp.py $O/fin_${b}_n$n/per_transit.npz $C/${b}_ln0.npz --models new new_ens old old_ens --variants $V0 --n $n
    for sd in 2 5; do
      $PY $L/paired_cmp.py $O/fin_${b}_n${n}_ln$sd/per_transit.npz $C/${b}_ln$sd.npz --models new new_ens old old_ens --variants $V --n $n
    done
  done
done
$PY - <<'EOF'
import numpy as np
from collections import defaultdict
O = "output/eval_paper/context_diag"; C = O + "/classical_b3_eiv"
def pt(Z, k):   # per-transit MAE, averaged over training seeds
    d = defaultdict(list)
    for a, b, c, m in zip(Z["eval_seed"][k], Z["gid"][k], Z["traj"][k], Z["mae"][k]):
        d[(a, b, c)].append(m)
    return np.array([np.mean(v) for _, v in sorted(d.items())])
s = lambda e: f"{e.mean():6.2f} ({np.median(e):5.2f} / {np.percentile(e, 90):6.2f})"
print("mean (median / p90) of per-transit MAE [m]")
for b, vs in (("b3", ("true_env", "true_env_eiv")), ("b3e", ("full", "full_eiv"))):
    for n in (20, 30):
        for sd in (0, 2, 5):
            Zl = np.load(f"{O}/fin_{b}_n{n}" + (f"_ln{sd}" if sd else "") + "/per_transit.npz")
            Zc = np.load(f"{C}/{b}_ln{sd}.npz")
            out = f"{b:3s} n{n} GPS {sd} m |"
            for m in ("new", "new_ens", "old", "old_ens"):
                out += f" {m} {s(pt(Zl, Zl['model'] == m))} |"
            for v in vs:
                k = (Zc["variant"] == v) & (Zc["n"] == n) & (Zc["drop"] == 0)
                if k.any():
                    out += f" {v} {s(pt(Zc, k))} |"
            print(out)
EOF
echo "=== POST FINAL B3 DONE $(date '+%F %T') ==="
