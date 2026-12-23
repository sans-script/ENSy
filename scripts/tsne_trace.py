"""Trace scikit-learn's t-SNE optimisation for one model, iteration by
iteration (hash of the gradient and of the positions), to find where two
machines first diverge.

    python scripts/tsne_trace.py gemma2 [perplexity]
"""
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ensy  # noqa: E402,F401
import numpy as np  # noqa: E402

from ensy import dataset as D, models as M  # noqa: E402
from ensy.projection import project  # noqa: E402
import sklearn.manifold._t_sne as T  # noqa: E402

h = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:10]
trace = []
_kl = T._kl_divergence_bh


def kl(params, P, degrees_of_freedom, n_samples, n_components, *a, **k):
    err, grad = _kl(params, P, degrees_of_freedom, n_samples, n_components, *a, **k)
    trace.append((h(params), h(grad), float(err)))
    return err, grad


T._kl_divergence_bh = kl
mk = sys.argv[1] if len(sys.argv) > 1 else "gemma2"
perp = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
X = M.EmbeddingCache().get(mk, D.load())
Y, d = project(X, "tsne", {"perplexity": perp})
show = sorted(set(list(range(0, 12)) + list(range(0, len(trace), 25)) + [len(trace) - 1]))
for i in show:
    p, g, e = trace[i]
    print(f"it {i:4d} params {p} grad {g} err {e!r}")
print("final", h(Y), "| cpu:", next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?"))

