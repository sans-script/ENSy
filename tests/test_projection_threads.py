"""Stochastic projections must not depend on the caller's thread settings.

t-SNE's result depends on the number of BLAS and OpenMP threads (parallel
sums). ``ensy.projection`` fixes it (N_THREADS); this test checks that an outer
limit set by the caller does not leak into the run.
"""
import numpy as np
from threadpoolctl import threadpool_limits

from ensy import projection as P


def _toy():
    X = np.random.default_rng(1).normal(size=(120, 16))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def test_tsne_ignores_outer_thread_limit():
    X = _toy()
    from sklearn.manifold import TSNE  # noqa: F401  load OpenMP before the outer limit
    with threadpool_limits(limits=1):
        Y1, d1 = P.project(X, "tsne")
    with threadpool_limits(limits=2):
        Y2, d2 = P.project(X, "tsne")
    assert d1["threads"] == d2["threads"] == {"blas": P.BLAS_THREADS, "openmp": P.N_THREADS}
    np.testing.assert_array_equal(Y1, Y2)
