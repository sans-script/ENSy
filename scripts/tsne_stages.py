"""Fingerprint every stage of scikit-learn's t-SNE for one model (cross-machine
diagnosis): input rows, k-NN distances, joint probabilities P, PCA
initialisation, final layout. Run on two machines and compare the hashes.

    python scripts/tsne_stages.py gemma2 [perplexity]
"""
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ensy  # noqa: E402,F401  kernel settings before numpy
import numpy as np  # noqa: E402

from ensy import dataset as D, models as M  # noqa: E402
from ensy.projection import project  # noqa: E402
import sklearn.manifold._t_sne as T  # noqa: E402

h = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:12]
cap = {}
_jp = T._joint_probabilities_nn


def jp(distances, desired_perplexity, verbose):
    cap["knn_distances"] = distances.data.copy()
    cap["knn_indices"] = distances.indices.copy()
    P = _jp(distances, desired_perplexity, verbose)
    cap["P"] = P.data.copy()
    return P


T._joint_probabilities_nn = jp
_tsne = T.TSNE._tsne


def tsne(self, P, degrees_of_freedom, n_samples, X_embedded, *a, **k):
    cap["init"] = np.array(X_embedded, copy=True)
    return _tsne(self, P, degrees_of_freedom, n_samples, X_embedded, *a, **k)


T.TSNE._tsne = tsne
mk = sys.argv[1] if len(sys.argv) > 1 else "gemma2"
perp = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
ds = D.load()
X = M.EmbeddingCache().get(mk, ds)
cap["X"] = X
Y, d = project(X, "tsne", {"perplexity": perp})
cap["Y"] = Y
gram = X[:, :] @ X[:64].T  # a float32 product through BLAS, for the kernel question
cap["gram_64"] = gram
for k in ("X", "gram_64", "knn_indices", "knn_distances", "P", "init", "Y"):
    print(f"{k:14s} {h(cap[k])}")
print("cpu:", next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?"),
      "| cores:", os.cpu_count())
