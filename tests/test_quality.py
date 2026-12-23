"""Validation of the scope measures in ensy/quality.py (no network, no models)."""
import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import pdist

from ensy import quality as Q


def _sphere(n=120, d=20, seed=0):
    X = np.random.default_rng(seed).normal(size=(n, d))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _rotation(d, seed=1):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)))
    return q


def test_isometry_is_perfect():
    X = _sphere(d=3)
    Y = X @ _rotation(3) + 5.0  # rotation + translation: an isometry
    g = Q.global_structure(X, Y)
    assert g["stress_sn"] == pytest.approx(0.0, abs=1e-12)
    assert g["distance_spearman"] == pytest.approx(1.0)
    for row in Q.local_density(X, Y, (5, 10)):
        assert row["density_pearson"] == pytest.approx(1.0)


@pytest.mark.parametrize("scale", [1e-3, 0.5, 7.0, 1e4])
def test_stress_and_density_ignore_uniform_scale(scale):
    X = _sphere(d=10)
    Y = X[:, :3]  # a lossy projection
    base = Q.global_structure(X, Y)
    scaled = Q.global_structure(X, scale * Y)
    assert scaled["stress_sn"] == pytest.approx(base["stress_sn"], rel=1e-9)
    assert scaled["distance_spearman"] == pytest.approx(base["distance_spearman"], rel=1e-12)
    for a, b in zip(Q.local_density(X, Y, (5, 10)), Q.local_density(X, scale * Y, (5, 10))):
        assert a["density_pearson"] == pytest.approx(b["density_pearson"], rel=1e-9)


def test_optimal_alpha_minimises_normalised_stress():
    """The closed form alpha* = sum(d delta) / sum(delta^2) is the minimiser (and
    the variant with sum(d^2) in the denominator is not, in general)."""
    X = _sphere(d=10)
    d, delta = pdist(X), pdist(3.7 * X[:, :3])

    def ns(a):
        return np.sqrt(np.sum((d - a * delta) ** 2) / np.sum(d ** 2))

    sns, alpha = Q.scale_normalised_stress(d, delta)
    numeric = minimize_scalar(ns, bounds=(1e-6, 10), method="bounded", options={"xatol": 1e-12})
    assert alpha == pytest.approx(numeric.x, rel=1e-6)
    assert sns == pytest.approx(numeric.fun, rel=1e-9)
    printed = float(d @ delta) / float(d @ d)
    assert ns(printed) > sns


def test_stress_range():
    X = _sphere(d=10)
    rng = np.random.default_rng(3)
    sns_random = Q.global_structure(X, rng.normal(size=(len(X), 3)))["stress_sn"]
    assert 0.0 <= sns_random <= 1.0
    assert sns_random > Q.global_structure(X, X[:, :3])["stress_sn"]


def test_local_radius_matches_brute_force():
    X = _sphere(n=40, d=5)
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    K = 7
    R = Q.local_radius(D, K)
    for i in range(len(X)):
        nn = np.sort(np.delete(D[i], i))[:K]
        assert R[i] == pytest.approx(np.mean(nn ** 2))
    with pytest.raises(ValueError):
        Q.local_radius(D, len(X))


def test_density_detects_a_crushed_cluster():
    """Half the points packed tight in the original space but spread out in the
    projection: the density correlation must drop below that of a faithful map."""
    rng = np.random.default_rng(4)
    dense = rng.normal(scale=0.05, size=(60, 3))
    sparse = rng.normal(scale=1.0, size=(60, 3)) + 4
    X = np.vstack([dense, sparse])
    faithful = Q.local_density(X, X, (10,))[0]["density_pearson"]
    Y = np.vstack([dense * 20, sparse])  # the dense cluster blown up to the sparse one's density
    distorted = Q.local_density(X, Y, (10,))[0]["density_pearson"]
    assert faithful == pytest.approx(1.0)
    assert distorted < 0.5


def test_davies_bouldin_matches_definition():
    rng = np.random.default_rng(5)
    Y = np.vstack([rng.normal(size=(30, 3)) + c for c in ([0, 0, 0], [6, 0, 0], [0, 6, 0])])
    labels = np.repeat([0, 1, 2], 30)
    cents = np.array([Y[labels == k].mean(0) for k in range(3)])
    S = np.array([np.linalg.norm(Y[labels == k] - cents[k], axis=1).mean() for k in range(3)])
    R = np.array([[(S[i] + S[j]) / np.linalg.norm(cents[i] - cents[j]) if i != j else -np.inf
                   for j in range(3)] for i in range(3)])
    assert Q.davies_bouldin(Y, labels) == pytest.approx(R.max(axis=1).mean())
    assert Q.davies_bouldin(Y, np.zeros(len(Y), dtype=int)) is None


def test_category_structure_hand_built():
    from scipy.spatial.distance import pdist, squareform

    from ensy import quality as Q
    # two tight, far-apart groups: perfect purity and separation
    pts = np.array([[0, 0], [0, 0.1], [0.1, 0], [10, 10], [10, 10.1], [10.1, 10]], dtype=float)
    lab = np.array([0, 0, 0, 1, 1, 1])
    D = squareform(pdist(pts))
    assert Q.knn_purity(D, lab, K=2) == 1.0
    assert Q.separation_auc(D, lab) == 1.0
    # categories that cut across both groups: below-chance separation
    lab2 = np.array([0, 1, 0, 1, 0, 1])
    assert Q.separation_auc(D, lab2) < 0.5


def test_hubness_star():
    from scipy.spatial.distance import pdist, squareform

    from ensy import quality as Q
    # a centre point is the nearest neighbour of every leaf
    pts = np.vstack([[0.0, 0.0], 3 * np.c_[np.cos(np.linspace(0, 2 * np.pi, 5)[:-1]), np.sin(np.linspace(0, 2 * np.pi, 5)[:-1])]])
    h = Q.hubness(squareform(pdist(pts)), K=1)
    assert h["max"] == 4 and h["k_occurrence"][0] == 4 and h["skewness"] > 0
