"""Two checks quoted in the paper, from the committed canonical layouts.

1. Share of 10-NN kept when neighbours are ranked by cos^2 instead of cos
   (the fidelity of real amplitude encoding loses the sign of the cosine).
2. The word farthest from the median of each t-SNE layout, in units of the
   layout's median radius, and its rank by 10-occurrence in the original space.

    python scripts/sign_and_outliers.py [EMBEDDING_CACHE_DIR]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ensy  # noqa: E402,F401
import numpy as np  # noqa: E402

from ensy import dataset as D, models as M  # noqa: E402

ds = D.load()
words = [it["word"] for it in ds["items"]]
z = np.load(ROOT / "results" / f"main_layouts_{ds['dataset_hash'][:12]}.npz")
cache = M.EmbeddingCache(sys.argv[1] if len(sys.argv) > 1 else None)
for mk in M.MODELS:
    X = cache.get(mk, ds)
    C = X @ X.T
    np.fill_diagonal(C, -np.inf)
    nn = np.argsort(-C, axis=1)[:, :10]
    C2 = C ** 2
    np.fill_diagonal(C2, -np.inf)
    nn2 = np.argsort(-C2, axis=1)[:, :10]
    kept = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(nn, nn2)])
    occ = np.bincount(nn.ravel(), minlength=len(X))
    rank = (-occ).argsort().argsort()  # 0 = strongest hub
    line = [f"{mk}: cos2 10-NN kept {kept:.4f}, min per word {min(len(set(a) & set(b)) for a, b in zip(nn, nn2))}/10"]
    for alg in ("tsne", "tsne_p30"):
        Y = z[f"{mk}__{alg}__Y"]
        d = np.linalg.norm(Y - np.median(Y, axis=0), axis=1)
        i = int(d.argmax())
        line.append(f"{alg}: farthest '{words[i]}' {d[i] / np.median(d):.1f}x median radius, hub rank {rank[i] + 1} (10-occ {occ[i]})")
    print("; ".join(line))
