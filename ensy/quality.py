"""Projection-quality measures named in the TCC scope document (Sec. 5.3) beyond
the co-ranking framework of ``coranking.py``.

The scope associates one established measure with each concept:

=====================  ==========================================  ==================
Concept                Measure                                     Implemented here
=====================  ==========================================  ==================
Neighbourhood          Trustworthiness / Continuity                ``coranking.py``
Cluster separation     Silhouette / Davies-Bouldin index           ``davies_bouldin``
                                                                   (Silhouette in
                                                                   ``experiment.py``)
Local density          Local density estimation                    ``local_density``
Global structure       Stress / correlation of distances           ``global_structure``
=====================  ==========================================  ==================

Distances. The original vectors are L2-normalised (``models.l2_normalise``), so
the Euclidean distance between them is the chord distance
``||u - v|| = sqrt(2 (1 - cos theta))``, a monotone function of the cosine
distance used for the co-ranking ranks. Every measure here compares Euclidean
distances in both spaces, so that a perfect isometry scores perfectly.

Every function is deterministic and takes the evaluated subset only (for
Isomap, the giant component; see ``projection.py``).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr, spearmanr


# ── cluster separation ──────────────────────────────────────────────────────

def davies_bouldin(Y: np.ndarray, labels: np.ndarray) -> float | None:
    """Davies-Bouldin index of the reference partition (DAVIES; BOULDIN, 1979).

    For each category i, R_ij = (S_i + S_j) / M_ij, where S_i is the mean
    Euclidean distance of the category's points to its centroid and M_ij the
    distance between centroids; DB = mean_i max_{j != i} R_ij. Lower is better
    separated; 0 is the minimum. Like the Silhouette, it measures how separated
    the categories are, not why. Uses scikit-learn's implementation.

    Returns None when the partition has fewer than two categories (an imported
    dataset without a partition column).
    """
    from sklearn.metrics import davies_bouldin_score

    if len(np.unique(labels)) < 2:
        return None
    return float(davies_bouldin_score(np.asarray(Y, dtype=np.float64), labels))


# ── global structure ────────────────────────────────────────────────────────

def scale_normalised_stress(d_high: np.ndarray, d_low: np.ndarray) -> tuple[float, float]:
    """Scale-normalised stress (SMELSER; MILLER; KOBOUROV, 2024, Eq. 4).

    Normalised (Kruskal) stress NS = sqrt( sum (d_ij - delta_ij)^2 / sum d_ij^2 ),
    with d the original and delta the projected distances, changes when the
    projection is uniformly rescaled, which says nothing about its quality; t-SNE
    and UMAP coordinates have an arbitrary scale. SNS = min_{alpha > 0} NS(alpha
    delta). Setting the derivative of sum (d - alpha delta)^2 to zero gives

        alpha* = sum d_ij delta_ij / sum delta_ij^2

    (the closed form printed in Sec. 3.2.3 of the preprint has sum d_ij^2 in the
    denominator, which does not minimise the expression; the derivation above
    does, and ``tests/test_quality.py`` checks it numerically). Range [0, 1]:
    0 for a projection that is a scaled isometry, 1 for a projection that
    carries no linear information about the distances (alpha* -> 0).

    Inputs are condensed distance vectors (``scipy.spatial.distance.pdist``).
    Returns (SNS, alpha*).
    """
    d = np.asarray(d_high, dtype=np.float64)
    delta = np.asarray(d_low, dtype=np.float64)
    denom = float(delta @ delta)
    alpha = float(d @ delta) / denom if denom > 0 else 0.0
    sns = float(np.sqrt(np.sum((d - alpha * delta) ** 2) / np.sum(d ** 2)))
    return sns, alpha


def global_structure(X_high: np.ndarray, Y_low: np.ndarray) -> dict:
    """Global distance preservation over all N(N-1)/2 pairs.

    * ``stress_sn``: scale-normalised stress (lower is better);
    * ``distance_pearson``: Pearson correlation of the same distances, which
      reads the proportions between distances. With concentrated original
      distances the optimal SNS is sqrt(1 - c^2), c the cosine between the two
      distance vectors, so SNS mostly measures how uniform the projected
      distances are; random layouts reach similar values. Report SNS next to a
      random baseline, and read proportions from this correlation;
    * ``distance_spearman``: Spearman rank correlation between the original and
      projected pairwise distances (higher is better; 1 when the order of all
      distances is kept). This is the "correlation of distances" of the scope
      document; the same measure is ZADU's ``srho`` (JEON et al., 2023).

    Both look at every pair, so they are dominated by large distances: they
    describe the overall arrangement of the cloud, not small neighbourhoods,
    which are the co-ranking framework's job.
    """
    d_high = pdist(np.asarray(X_high, dtype=np.float64), metric="euclidean")
    d_low = pdist(np.asarray(Y_low, dtype=np.float64), metric="euclidean")
    sns, alpha = scale_normalised_stress(d_high, d_low)
    rho = spearmanr(d_high, d_low).statistic
    r = pearsonr(d_high, d_low).statistic
    return {"stress_sn": sns, "stress_alpha": alpha, "distance_spearman": float(rho),
            "distance_pearson": float(r)}


# ── local density ───────────────────────────────────────────────────────────

def local_radius(D: np.ndarray, K: int) -> np.ndarray:
    """Local radius of every point: mean squared distance to its K nearest
    neighbours. ``D`` is a square distance matrix.

    This is the local radius R(x_i) = sum_j P_ij ||x_i - x_j||^2 / sum_j P_ij of
    NARAYAN; BERGER; CHO (2021, densMAP) with uniform weights P_ij = 1/K on the
    K nearest neighbours and 0 elsewhere, instead of their t-SNE/UMAP kernel
    weights. The uniform version keeps the measure independent of any one
    projection algorithm's kernel, so the same number is comparable across PCA,
    t-SNE, UMAP and Isomap. A small radius marks a dense region.
    """
    D = np.asarray(D, dtype=np.float64)
    N = D.shape[0]
    if not 1 <= K <= N - 1:
        raise ValueError(f"K must satisfy 1 <= K <= N-1 (N={N}, K={K})")
    Dk = D.copy()
    np.fill_diagonal(Dk, np.inf)
    nn = np.partition(Dk, K - 1, axis=1)[:, :K]
    return np.mean(nn ** 2, axis=1)


def local_density(X_high: np.ndarray, Y_low: np.ndarray, Ks) -> list[dict]:
    """Density preservation over K (NARAYAN; BERGER; CHO, 2021).

    For each K, the Pearson correlation between log local radius in the original
    space and in the projection, over the N points -- the paper's quantitative
    metric of density preservation, computed with the uniform-weight radius of
    ``local_radius``. 1: relative densities fully kept; 0: unrelated. The value
    is the correlation r (the paper reports r^2; r keeps the sign).
    """
    Dh = squareform(pdist(np.asarray(X_high, dtype=np.float64)))
    Dl = squareform(pdist(np.asarray(Y_low, dtype=np.float64)))
    out = []
    for K in Ks:
        rh, rl = np.log(local_radius(Dh, K)), np.log(local_radius(Dl, K))
        ok = np.std(rh) > 0 and np.std(rl) > 0
        r = pearsonr(rh, rl).statistic if ok else float("nan")
        rs = spearmanr(rh, rl).statistic if ok else float("nan")
        # Spearman is reported too: one point ejected far from the cloud by
        # t-SNE at small perplexity dominates the Pearson value.
        out.append({"K": int(K), "density_pearson": float(r), "density_spearman": float(rs)})
    return out


# ── category structure and hubs (same definitions in every space) ──────────

def knn_purity(D: np.ndarray, labels: np.ndarray, K: int = 10, exclude: np.ndarray | None = None) -> float:
    """Neighbourhood hit: mean fraction of each point's K nearest neighbours
    that share its category (ESPADOTO et al., 2021). Chance is sum_c p_c^2
    (1/3 for three balanced categories). Local and scale-free, so it can be
    compared between the original space and a projection. ``exclude`` (N x N,
    boolean) removes pairs from the candidate neighbours, e.g. inflections of
    the same lemma (ensy/lexical.py); the K nearest remaining points are used."""
    D = np.asarray(D, dtype=np.float64).copy()
    np.fill_diagonal(D, np.inf)
    if exclude is not None:
        D[np.asarray(exclude, dtype=bool)] = np.inf
    nn = np.argsort(D, axis=1, kind="stable")[:, :K]
    labels = np.asarray(labels)
    return float((labels[nn] == labels[:, None]).mean())


def separation_auc(D: np.ndarray, labels: np.ndarray) -> float:
    """Global, rank-based and scale-free separation of the categories: the
    probability that a within-category pair is closer than a between-category
    pair (area under the ROC curve of the pairwise distances; 0.5 = chance).
    Unlike the Silhouette, it does not depend on the spread of the distances,
    which differs between a high-dimensional space and a 3-D layout."""
    from scipy.stats import rankdata

    D = np.asarray(D, dtype=np.float64)
    labels = np.asarray(labels)
    iu = np.triu_indices(len(labels), 1)
    w = (labels[:, None] == labels[None, :])[iu]
    r = rankdata(D[iu])
    n1, n0 = int(w.sum()), int((~w).sum())
    return float(1.0 - (r[w].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def hubness(D: np.ndarray, K: int = 10) -> dict:
    """k-occurrence N_K(x): in how many K-nearest-neighbour lists x appears.
    Hubness is the skewness of its distribution (RADOVANOVIC; NANOPOULOS;
    IVANOVIC, 2010); ``max`` is the largest hub."""
    from scipy.stats import skew

    D = np.asarray(D, dtype=np.float64).copy()
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1, kind="stable")[:, :K]
    occ = np.bincount(nn.ravel(), minlength=D.shape[0])
    return {"skewness": float(skew(occ)), "max": int(occ.max()), "k_occurrence": occ}


def category_structure(D: np.ndarray, labels: np.ndarray, K: int = 10) -> dict:
    return {"knn_purity": knn_purity(D, labels, K), "separation_auc": separation_auc(D, labels)}


def evaluate(X_high: np.ndarray, Y_low: np.ndarray, labels: np.ndarray | None, Ks) -> dict:
    """All scope measures for one projection: global structure, density over K
    and, when a partition is given, the Davies-Bouldin index in the projection."""
    out = {**global_structure(X_high, Y_low), "density": local_density(X_high, Y_low, Ks)}
    out["davies_bouldin"] = davies_bouldin(Y_low, labels) if labels is not None else None
    if labels is not None:
        Dl = squareform(pdist(np.asarray(Y_low, dtype=np.float64)))
        out.update(category_structure(Dl, labels))
        h = hubness(Dl)
        out["hubness_skewness"], out["hubness_max"] = h["skewness"], h["max"]
    return out
