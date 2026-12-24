#!/usr/bin/env python3
"""R_NX(K) near the end of its range (K -> N-2): null distribution and the
committed curves.

1. 30 random 3-D layouts against a random 64-dimensional sample of N = 432
   (cosine ranks in the original space, as in ENSy): mean and SD of R_NX(K)
   at chosen K, to show whether the normalisation (N-1-K in the denominator)
   inflates the noise near the end.
2. From results/main_<hash>.json: R_NX(N-2) over all configurations, PCA's
   maximum for K >= 400, and the share of the AUC_lnK weight above N/2.

Run:  python scripts/r_nx_tail.py [--hash 37ad3d560734]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ensy  # noqa: E402,F401  (kernel pins before numpy)
import numpy as np  # noqa: E402

from ensy import coranking as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--hash", default="37ad3d560734")
args = ap.parse_args()

N = 432
rng = np.random.default_rng(0)
rho = C.ranks_from_points(rng.standard_normal((N, 64)), "cosine")
R = np.array([C.full_curves(C.coranking_matrix(rho, C.ranks_from_points(rng.standard_normal((N, 3)))))["R_NX"]
              for _ in range(30)])
print("null (30 random layouts):")
for k in (10, 50, 108, 200, 300, 400, 420, 429, 430):
    print(f"  K={k:3d}  N-1-K={N - 1 - k:3d}  mean {R[:, k - 1].mean():+.4f}  SD {R[:, k - 1].std(ddof=1):.4f}")

m = json.loads((ROOT / "results" / f"main_{args.hash}.json").read_text(encoding="utf-8"))
last = []
for c in m["configs"]:
    r, K = np.array(c["curves_full"]["R_NX"]), np.array(c["curves_full"]["K"])
    last.append(r[-1])
    if c["algorithm"] == "pca":
        sel = K >= 400
        print(f"  {c['model']:8s} PCA max R_NX for K>=400: {r[sel].max():.3f} at K={K[sel][r[sel].argmax()]}, "
              f"R_NX(N-2) {r[-1]:.3f}")
print(f"R_NX(N-2) over all configurations: {min(last):.3f} to {max(last):.3f}")
Ks = np.arange(1, m["N"] - 1)
w = 1 / Ks
print(f"AUC_lnK weight above N/2: {w[Ks > m['N'] // 2].sum() / w.sum():.3f}; K >= 400: {w[Ks >= 400].sum() / w.sum():.3f}")
