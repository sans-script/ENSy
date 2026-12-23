"""Share of tokens with |B_NX,i(K)| <= 0.3 over the main matrix (the range of
the viewer's fixed behaviour-map scale), from the committed canonical layouts.

    python scripts/behaviour_scale_coverage.py [EMBEDDING_CACHE_DIR]
"""
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ensy  # noqa: E402,F401
import numpy as np  # noqa: E402

from ensy import coranking, dataset as D, models as M  # noqa: E402

ds = D.load()
h = ds["dataset_hash"][:12]
z = np.load(ROOT / "results" / f"main_layouts_{h}.npz")
cache = M.EmbeddingCache(sys.argv[1] if len(sys.argv) > 1 else None)
shares = {K: [] for K in (5, 10, 15, 20)}
for key in sorted(k for k in z.files if k.endswith("__Y")):
    mk, alg, _ = key.split("__")
    X = cache.get(mk, ds)
    kept = z[f"{mk}__{alg}__kept"] if f"{mk}__{alg}__kept" in z.files else np.arange(len(X))
    ev = coranking.evaluate(X[kept], z[key], tuple(shares), high_metric="cosine")
    for K in shares:
        shares[K].append(float(np.mean(np.abs(ev["local_b_nx"][K]) <= 0.3)))
allv = [v for K in shares for v in shares[K]]
print(json.dumps({"configurations": len(shares[10]), "median_all": float(np.median(allv)),
                  "min_all": float(np.min(allv)),
                  "min_by_K": {K: float(np.min(v)) for K, v in shares.items()},
                  "median_by_K": {K: float(np.median(v)) for K, v in shares.items()}}, indent=1))
