"""Experiment runner: 4 models x 5 projection configurations (plan Section 10).

Run:  python -m ensy.experiment [--dataset data/dataset.json] [--models gpt2,qwen,gemma,olmo,smollm2,bloom]
                                [--ablation] [--out results/]

Main results and ablations (PCA-NC) are written to separate files and never mixed.

Each configuration records the co-ranking curves (``coranking.py``), the
Silhouette of the reference partition (3D and 2D), and the remaining measures of
the scope document (``quality.py``): Davies-Bouldin index, scale-normalised
stress, Spearman correlation of distances and density preservation over K.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ensy

from . import coranking, dataset as D, models as M, projection as P, quality as QM

K_MAIN = 10
K_CURVE = (5, 10, 15, 20)
CATEGORY_INDEX = {c: i for i, c in enumerate(D.CATEGORIES)}


def silhouette(Y: np.ndarray, labels: np.ndarray, metric: str = "euclidean") -> float:
    from sklearn.metrics import silhouette_score

    return float(silhouette_score(Y, labels, metric=metric))


def _numba_target() -> str | None:
    try:
        from numba.core import config

        return config.CPU_NAME or "host"
    except Exception:
        return None


def _has_avx512() -> bool | None:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            return any(l.startswith("flags") and "avx512f" in l.split() for l in f)
    except OSError:
        return None


def environment() -> dict:
    import scipy
    import sklearn
    import torch
    import transformers
    import umap

    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        # tracked changes outside the result folders (the run's own outputs do not count)
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", ".",
             ":(exclude)results", ":(exclude)ci-results", ":(exclude)colab-results"], text=True).strip())
    except Exception:
        sha, dirty = None, None
    import numba
    import pynndescent
    from threadpoolctl import threadpool_info

    cpu = platform.processor()
    try:  # the CPU model matters: BLAS picks its kernels at run time from it
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            cpu = next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), cpu)
    except OSError:
        pass
    blas = [{k: p.get(k) for k in ("internal_api", "version", "architecture", "num_threads")}
            for p in threadpool_info()]
    return {
        "commit_sha": sha,
        "working_tree_dirty": dirty,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": cpu,
        "avx512": _has_avx512(),
        "cpu_count": os.cpu_count(),
        "threadpools": blas,
        "projection_threads": {"blas": P.BLAS_THREADS, "openmp": P.N_THREADS},  # t-SNE and UMAP
        "kernel_env": {k: os.environ.get(k) for k in ensy.KERNEL_ENV},
        "numba_target": _numba_target(),
        "numba": numba.__version__,
        "pynndescent": pynndescent.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "umap_learn": umap.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


# Sensitivity analysis (plan Sec. 7): reported separately, never mixed with the main matrix
SENSITIVITY_SEEDS = (0, 1, 2, 3, 42)
SENSITIVITY_GRID = (
    ("tsne", {"perplexity": 5.0}),
    ("tsne", {"perplexity": 30.0}),
    ("umap", {}),
)


def run_config(X: np.ndarray, labels: np.ndarray, algorithm: str, Ks=K_CURVE,
               overrides: dict | None = None, two_d: bool = True) -> dict:
    Y, diag = P.project(X, algorithm, overrides)
    kept = np.asarray(diag.pop("kept", np.arange(len(X))))
    ev = coranking.evaluate(X[kept], Y, Ks, high_metric="cosine")
    # Silhouette is also reported on a genuine 2-D projection (same parameters,
    # n_components = 2) -- the scope document's setting -- next to the 3-D one,
    # with the co-ranking and category measures of the 2-D layout.
    two_d_res = None
    if two_d:
        Y2, diag2 = P.project(X, algorithm, {**(overrides or {}), "n_components": 2})
        kept2 = np.asarray(diag2.get("kept", np.arange(len(X))))
        c2 = coranking.evaluate(X[kept2], Y2, (K_MAIN,), high_metric="cosine")
        from scipy.spatial.distance import pdist, squareform
        two_d_res = {**{k: c2["curves"][0][k] for k in ("trustworthiness", "continuity", "Q_NX", "B_NX", "R_NX")},
                 "AUC_lnK": c2["full"]["AUC_lnK"],
                 **QM.category_structure(squareform(pdist(np.asarray(Y2, dtype=np.float64))), labels[kept2]),
                 "silhouette": silhouette(Y2, labels[kept2])}
    return {
        "algorithm": algorithm,
        "params": {**P.PARAMS[algorithm], **(overrides or {})},
        "diagnostics": diag,
        "N_evaluated": int(len(kept)),
        "curves": ev["curves"],
        "curves_full": ev["full"],
        "silhouette_projected": silhouette(Y, labels[kept]),
        "silhouette_projected_2d": two_d_res["silhouette"] if two_d_res else None,
        "two_d": two_d_res,
        "quality": QM.evaluate(X[kept], Y, labels[kept], Ks),
        "Y": Y,
        "kept": kept,
        "local_b_nx": ev["local_b_nx"],
    }


def cosine_distances(X: np.ndarray) -> np.ndarray:
    from scipy.spatial.distance import cdist

    return cdist(X, X, metric="cosine")


def centred(X: np.ndarray) -> np.ndarray:
    """Remove the common direction, then renormalise (MU; VISWANATH, 2018 remove
    the mean before their post-processing). Cosine similarity is not invariant
    to translation, so this changes the reference neighbourhoods."""
    return M.l2_normalise(X - X.mean(axis=0))


def original_space(X: np.ndarray, labels: np.ndarray, lex: dict | None = None) -> dict:
    """Descriptors of the original space, so that differences between models can
    be read against them: category structure, hubs and anisotropy, with and
    without the common direction; frequency and inflection controls, and the
    category structure among the words whose category is unambiguous in the PTB."""
    out = {}
    for name, Z in (("as_used", X), ("centred", centred(X))):
        Dh = cosine_distances(Z)
        h = QM.hubness(Dh)
        iu = np.triu_indices(len(Z), 1)
        out[name] = {**QM.category_structure(Dh, labels),
                     "hubness_skewness": h["skewness"], "hubness_max": h["max"],
                     "mean_cosine": float(1.0 - Dh[iu].mean()),
                     "distance_cv": float(Dh[iu].std() / Dh[iu].mean())}
    Dx = cosine_distances(X)
    out["knn_overlap_centred"] = _knn_overlap(Dx, cosine_distances(centred(X)))
    if lex is not None:
        out["frequency"] = frequency_controls(Dx, labels, np.log(lex["ptb_count"]))
        out["frequency_wordfreq"] = frequency_controls(Dx, labels, lex["zipf"])
        out["lemma"] = lemma_control(Dx, labels, lex["same_lemma"])
        out["unambiguous"] = restricted_structure(Dx, labels, lex["unambiguous"])
    return out


def frequency_controls(D: np.ndarray, labels: np.ndarray, logfreq: np.ndarray, K: int = K_MAIN) -> dict:
    """Is the category structure a frequency structure? ``logfreq`` is a log
    frequency of each word (log PTB count, or wordfreq's Zipf value). Reports the
    purity of frequency terciles (chance 1/3), and the category purity counted
    only over neighbours from a different frequency tercile, which removes the
    part of category purity that frequency alone would produce."""
    t = np.digitize(logfreq, np.quantile(logfreq, [1 / 3, 2 / 3]))
    Dk = np.asarray(D, dtype=np.float64).copy()
    np.fill_diagonal(Dk, np.inf)
    nn = np.argsort(Dk, axis=1, kind="stable")[:, :K]
    cross = t[nn] != t[:, None]
    same_cat = labels[nn] == labels[:, None]
    tab = np.zeros((3, int(labels.max()) + 1), dtype=int)
    np.add.at(tab, (t, labels), 1)
    # chance level of the cross-tercile purity: the categories are spread
    # unevenly over the terciles, so a random neighbour from another tercile
    # shares the category with probability below 1/3
    chance = np.mean([np.mean(labels[t != t[i]] == labels[i]) for i in range(len(labels))])
    return {"tercile_purity": float((t[nn] == t[:, None]).mean()),
            "category_purity_across_terciles": float(same_cat[cross].mean()),
            "chance_across_terciles": float(chance),
            "cross_tercile_fraction": float(cross.mean()),
            "tercile_by_category": tab.tolist()}


def lemma_control(D: np.ndarray, labels: np.ndarray, same_lemma: np.ndarray, K: int = K_MAIN) -> dict:
    """Category purity with inflections of the same lemma removed from the
    candidate neighbours. The control for "inflection inflates purity" removes
    only same-lemma pairs of the same category (``rise``/``rose``); a noun and a
    verb that share a lemma (``plan``/``planned``) lower purity instead, so
    removing them would mix two opposite effects. Both values are reported, with
    how many of the plain K-NN were inflections of the same lemma."""
    Dk = np.asarray(D, dtype=np.float64).copy()
    np.fill_diagonal(Dk, np.inf)
    nn = np.argsort(Dk, axis=1, kind="stable")[:, :K]
    within = same_lemma & (labels[:, None] == labels[None, :])
    return {"knn_same_lemma_fraction": float(np.take_along_axis(same_lemma, nn, 1).mean()),
            "knn_purity_excluding_lemma_within": QM.knn_purity(D, labels, K, exclude=within),
            "knn_purity_excluding_lemma_all": QM.knn_purity(D, labels, K, exclude=same_lemma)}


UNAMBIGUOUS_SHARE = 0.9


def lexical_context(ds: dict) -> dict:
    from . import lexical as LX

    items = ds["items"]
    return {"ptb_count": np.array([it["frequency"] for it in items], dtype=np.float64),
            "zipf": LX.zipf_frequency(items),
            "same_lemma": LX.same_lemma_mask(items),
            "unambiguous": np.array([it["category_share"] >= UNAMBIGUOUS_SHARE for it in items])}


def projection_lexical_controls(Y: np.ndarray, labels: np.ndarray, lex: dict, kept: np.ndarray) -> dict:
    """The lemma and unambiguous-category controls measured in a layout."""
    from scipy.spatial.distance import pdist, squareform

    kept = np.asarray(kept)
    Dl = squareform(pdist(np.asarray(Y, dtype=np.float64)))
    sl = lex["same_lemma"][np.ix_(kept, kept)]
    return {"lemma": lemma_control(Dl, labels[kept], sl),
            "unambiguous": restricted_structure(Dl, labels[kept], lex["unambiguous"][kept])}


def lexical_summary(ds: dict, lex: dict) -> dict:
    from importlib.metadata import version

    cats = np.array([it["category"] for it in ds["items"]])
    return {"lemmatizer": f"WordNet via NLTK {version('nltk')}", "wordfreq": version("wordfreq"),
            "same_lemma_pairs": int(lex["same_lemma"].sum() // 2),
            "words_with_a_same_lemma_partner": int(lex["same_lemma"].any(1).sum()),
            "zipf_missing": int((lex["zipf"] == 0).sum()),
            "spearman_ptb_zipf": float(__import__("scipy.stats").stats.spearmanr(lex["ptb_count"], lex["zipf"])[0]),
            "unambiguous_share": UNAMBIGUOUS_SHARE,
            "unambiguous_per_category": {c: int(((cats == c) & lex["unambiguous"]).sum()) for c in D.CATEGORIES}}


def restricted_structure(D: np.ndarray, labels: np.ndarray, keep: np.ndarray) -> dict:
    """Category structure among a subset of the words only (ranks recomputed
    inside the subset)."""
    idx = np.flatnonzero(keep)
    return QM.category_structure(np.asarray(D)[np.ix_(idx, idx)], labels[idx])


def _knn_overlap(D1: np.ndarray, D2: np.ndarray, K: int = K_MAIN) -> float:
    def nn(D):
        D = D.copy(); np.fill_diagonal(D, np.inf)
        return np.argsort(D, axis=1, kind="stable")[:, :K]
    a, b = nn(D1), nn(D2)
    return float(np.mean([len(set(x) & set(y)) / K for x, y in zip(a, b)]))


BASELINE_SEEDS = tuple(range(10))


def random_baselines(X: np.ndarray, labels: np.ndarray) -> dict:
    """Reference values of every measure for layouts without learned structure:
    ``iid`` (3-D Gaussian points, no relation to X) and ``random_linear`` (a
    random orthogonal projection of X to 3-D). Mean and SD over BASELINE_SEEDS."""
    rows = {"iid": [], "random_linear": []}
    for seed in BASELINE_SEEDS:
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.normal(size=(X.shape[1], 3)))
        for name, Y in (("iid", rng.normal(size=(len(X), 3))), ("random_linear", X @ Q)):
            ev = coranking.evaluate(X, Y, (K_MAIN,), high_metric="cosine")
            c = ev["curves"][0]
            q = QM.evaluate(X, Y, labels, (K_MAIN,))
            rows[name].append({
                "trustworthiness": c["trustworthiness"], "continuity": c["continuity"],
                "Q_NX": c["Q_NX"], "B_NX": c["B_NX"], "R_NX": c["R_NX"],
                "AUC_lnK": ev["full"]["AUC_lnK"], "silhouette": silhouette(Y, labels),
                "davies_bouldin": q["davies_bouldin"], "stress_sn": q["stress_sn"],
                "distance_spearman": q["distance_spearman"], "distance_pearson": q["distance_pearson"],
                "knn_purity": q["knn_purity"], "separation_auc": q["separation_auc"]})
    return {name: {k: {"mean": float(np.mean([r[k] for r in v])), "sd": float(np.std([r[k] for r in v], ddof=1))}
                   for k in v[0]} for name, v in rows.items()}


NOISE_REPS = 20
NOISE_SCALE = 0.01


def b_nx_noise(X: np.ndarray, Y: np.ndarray) -> dict:
    """How much B_NX(10) moves when the reference vectors are perturbed slightly
    (Gaussian noise of norm about NOISE_SCALE, then renormalised) and the layout
    is kept: B_NX counts swaps at the K boundary without weights, so close
    distances can flip it. Mean and SD over NOISE_REPS perturbations."""
    rng = np.random.default_rng(SEED_SUBSAMPLE)
    vals = []
    for _ in range(NOISE_REPS):
        Xn = M.l2_normalise(X + NOISE_SCALE * rng.normal(size=X.shape) / np.sqrt(X.shape[1]))
        vals.append(coranking.evaluate(Xn, Y, (K_MAIN,), high_metric="cosine")["curves"][0]["B_NX"])
    return {"scale": NOISE_SCALE, "reps": NOISE_REPS, "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}


SUBSAMPLE_FRACTION = 0.8
SUBSAMPLE_REPS = 200


def k_sub(n: int, N: int, K: int = K_MAIN) -> int:
    """Neighbourhood size inside a subsample of n of N words that keeps the
    same fraction of the other words, K (n - 1) / (N - 1): K is a scale
    (LEE; VERLEYSEN, 2009, Sec. 5.1), and 10 neighbours among 346 words are a
    coarser neighbourhood than 10 among 432."""
    return max(1, int(round(K * (n - 1) / (N - 1))))


def paired_interval(d: np.ndarray, full: float, n: int, N: int) -> dict:
    """Summary of paired differences over subsamples: the full-sample difference
    as point estimate, the subsample mean and SD, the normal interval mean +-
    1.96 SD (a percentile range from few replicates is biased inwards;
    HESTERBERG, 2014, Sec. 3.6), and the same interval with the delete-d
    jackknife correction of the variance, factor (n - d) / d with d = N - n
    (McINTOSH, 2016, Sec. 2), which bounds the sampling error of the
    full-sample value from above."""
    m, sd = float(d.mean()), float(d.std(ddof=1))
    jk = sd * np.sqrt(n / (N - n))
    return {"full": float(full), "mean": m, "sd": sd, "lo": m - 1.96 * sd, "hi": m + 1.96 * sd,
            "jk_lo": float(full) - 1.96 * jk, "jk_hi": float(full) + 1.96 * jk,
            "share_positive": float((d > 0).mean()), "reps": int(len(d))}


def model_comparison(X_by_model: dict, Y_by_config: dict, algorithms) -> dict:
    """Paired token subsampling with the layouts fixed: the same random 80% of
    the words for every model, ranks recomputed inside the subset at the scaled
    neighbourhood size ``k_sub``, SUBSAMPLE_REPS times. Measures how much a
    difference between two models in M_T and Q_NX depends on the choice of
    words (not on the projection's own variability: see ``run_resampling``)."""
    models = list(X_by_model)
    N = len(next(iter(X_by_model.values())))
    n = int(round(SUBSAMPLE_FRACTION * N))
    Ks = k_sub(n, N)
    rng = np.random.default_rng(SEED_SUBSAMPLE)
    subsets = [np.sort(rng.choice(N, n, replace=False)) for _ in range(SUBSAMPLE_REPS)]
    out = {"fraction": SUBSAMPLE_FRACTION, "reps": SUBSAMPLE_REPS, "K": K_MAIN, "K_subsample": Ks, "pairs": []}
    for alg in algorithms:
        vals, full = {}, {}
        for mk in models:
            Y = Y_by_config.get((mk, alg))
            if Y is None or len(Y) != N:  # Isomap that removed points: not paired
                continue
            X = X_by_model[mk]
            c = coranking.evaluate(X, Y, (K_MAIN,), high_metric="cosine")["curves"][0]
            full[mk] = np.array([c["trustworthiness"], c["Q_NX"]])
            vals[mk] = np.array([[c["trustworthiness"], c["Q_NX"]] for c in (
                coranking.evaluate(X[idx], Y[idx], (Ks,), high_metric="cosine")["curves"][0]
                for idx in subsets)])
        for i, a in enumerate(models):
            for b in models[i + 1:]:
                if a not in vals or b not in vals:
                    continue
                d = vals[a] - vals[b]
                f = full[a] - full[b]
                out["pairs"].append({
                    "algorithm": alg, "a": a, "b": b,
                    "trustworthiness": paired_interval(d[:, 0], f[0], n, N),
                    "Q_NX": paired_interval(d[:, 1], f[1], n, N)})
    return out


SEED_SUBSAMPLE = 20261223


def run(ds: dict, model_keys, algorithms, cache: M.EmbeddingCache | None = None) -> dict:
    cache = cache or M.EmbeddingCache()
    labels = np.array([CATEGORY_INDEX[it["category"]] for it in ds["items"]])
    out = {"configs": [], "original_space": {}, "baselines": {}}
    lex = lexical_context(ds)
    out["lexical"] = lexical_summary(ds, lex)
    X_by_model, Y_by_config = {}, {}
    layouts = {}
    for mk in model_keys:
        X = cache.get(mk, ds)
        X_by_model[mk] = X
        sil_high = silhouette(X, labels, metric="cosine")
        db_high = QM.davies_bouldin(X, labels)  # Euclidean on the unit sphere
        out["original_space"][mk] = {
            **original_space(X, labels, lex),
            "silhouette_cosine": sil_high,
            # Euclidean (chord) Silhouette in R^d, the same metric as in the projections
            "silhouette_euclidean": silhouette(X, labels, metric="euclidean"),
            "davies_bouldin": db_high,
            "config": M.config_facts(mk, ds["models"][mk].get("revision")),
        }
        out["baselines"][mk] = random_baselines(X, labels)
        for alg in algorithms:
            res = run_config(X, labels, alg)
            res["b_nx_noise"] = b_nx_noise(X[res["kept"]], res["Y"])
            # the same frozen layout judged against the centred reference
            cr = coranking.evaluate(centred(X)[res["kept"]], res["Y"], (K_MAIN,), high_metric="cosine")["curves"][0]
            res["centred_reference"] = {k: cr[k] for k in ("K", "trustworthiness", "continuity", "Q_NX", "B_NX")}
            res["lexical_controls"] = projection_lexical_controls(res["Y"], labels, lex, res["kept"])
            Y_by_config[(mk, alg)] = res["Y"]
            layouts[f"{mk}__{alg}__Y"] = res["Y"]
            layouts[f"{mk}__{alg}__kept"] = res["kept"]
            for k in ("Y", "local_b_nx", "kept"):
                res.pop(k)
            if res["diagnostics"].get("removed"):
                res["diagnostics"]["removed_words"] = [
                    ds["items"][i]["word"] for i in res["diagnostics"]["removed"]]
            out["configs"].append({
                "model": mk,
                "hf_id": M.MODELS[mk].hf_id,
                "embedding_dim": int(X.shape[1]),
                "silhouette_high_dim_cosine": sil_high,
                "davies_bouldin_high_dim": db_high,
                **res,
            })
            print(f"  {mk:6s} {alg:7s} " + " ".join(
                f"K={c['K']}:T={c['trustworthiness']:.3f},C={c['continuity']:.3f},"
                f"B={c['B_NX']:+.3f}" for c in res["curves"] if c["K"] == K_MAIN))
    if len(X_by_model) > 1:
        out["model_comparison"] = model_comparison(X_by_model, Y_by_config, algorithms)
    out["_layouts"] = layouts  # written to a separate .npz by main(), not to the JSON
    return out


ROBUSTNESS_ALGORITHMS = ("tsne", "tsne_p30", "umap", "isomap")


def _agg(vals) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}


STOCHASTIC = ("tsne", "tsne_p30", "umap")


def run_robustness(ds: dict, model_keys, cache: M.EmbeddingCache | None = None) -> dict:
    """Same configurations under preprocessing and algorithmic choices the main
    matrix fixes: ``centred`` (common direction removed from the vectors used for
    the reference ranks and for the projection), ``euclidean`` (Euclidean
    instead of cosine inside t-SNE, UMAP and Isomap; scikit-learn's t-SNE
    squares non-Euclidean distances, and Isomap sums 1 - cos along the graph)
    and ``exact`` (t-SNE with the exact gradient instead of Barnes-Hut, whose
    approximation error is of the order of small B_NX values). Every stochastic
    configuration runs with the five seeds of the sensitivity analysis, so a
    variant is compared with the canonical setting on the same seeds.
    The reference ranks stay cosine; on unit vectors they equal Euclidean ranks."""
    cache = cache or M.EmbeddingCache()
    labels = np.array([CATEGORY_INDEX[it["category"]] for it in ds["items"]])
    out = {"seeds": list(SENSITIVITY_SEEDS), "configs": []}
    for mk in model_keys:
        X = cache.get(mk, ds)
        for variant in ("centred", "euclidean", "exact"):
            Z = centred(X) if variant == "centred" else X
            for alg in ROBUSTNESS_ALGORITHMS:
                if variant == "exact" and not alg.startswith("tsne"):
                    continue
                ov = ({"metric": "euclidean"} if variant == "euclidean"
                      else {"method": "exact"} if variant == "exact" else {})
                seeds = SENSITIVITY_SEEDS if alg in STOCHASTIC else (None,)
                runs = [run_config(Z, labels, alg, overrides={**ov, **({"random_state": sd} if sd is not None else {})},
                                   two_d=False) for sd in seeds]
                k10 = [next(c for c in r["curves"] if c["K"] == K_MAIN) for r in runs]
                out["configs"].append({
                    "model": mk, "variant": variant, "algorithm": alg,
                    "params": {**runs[0]["params"], "random_state": list(seeds) if seeds[0] is not None else None},
                    "N_evaluated": runs[0]["N_evaluated"], "diagnostics": runs[0]["diagnostics"],
                    "K10": {m: _agg([c[m] for c in k10]) for m in ("trustworthiness", "continuity", "Q_NX", "B_NX")},
                    "AUC_lnK": _agg([r["curves_full"]["AUC_lnK"] for r in runs]),
                    "knn_purity": _agg([r["quality"]["knn_purity"] for r in runs]),
                    "separation_auc": _agg([r["quality"]["separation_auc"] for r in runs]),
                    "per_seed": [{"seed": sd, **{m: c[m] for m in ("trustworthiness", "Q_NX", "B_NX")}}
                                 for sd, c in zip(seeds, k10)]})
                a = out["configs"][-1]["K10"]
                print(f"  {mk:10s} {variant:9s} {alg:8s} Q={a['Q_NX']['mean']:.3f}+-{a['Q_NX']['sd']:.3f} "
                      f"B={a['B_NX']['mean']:+.3f} [{a['B_NX']['min']:+.3f}, {a['B_NX']['max']:+.3f}]")
    return out


def run_sensitivity(ds: dict, model_keys, cache: M.EmbeddingCache | None = None) -> dict:
    """Seed (and perplexity) sensitivity of the stochastic algorithms: mean and SD per K."""
    cache = cache or M.EmbeddingCache()
    labels = np.array([CATEGORY_INDEX[it["category"]] for it in ds["items"]])
    metrics = ("trustworthiness", "continuity", "Q_NX", "B_NX")
    out = {"seeds": list(SENSITIVITY_SEEDS), "configs": []}
    for mk in model_keys:
        X = cache.get(mk, ds)
        for alg, extra in SENSITIVITY_GRID:
            runs = [run_config(X, labels, alg, overrides={**extra, "random_state": seed})
                    for seed in SENSITIVITY_SEEDS]
            summary = []
            for ki, K in enumerate(K_CURVE):
                row = {"K": K}
                for m in metrics:
                    vals = np.array([r["curves"][ki][m] for r in runs])
                    row[m] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)),
                              "min": float(vals.min()), "max": float(vals.max())}
                summary.append(row)
            quality = {}
            for qk in ("stress_sn", "distance_spearman", "distance_pearson", "davies_bouldin",
                       "knn_purity", "separation_auc"):
                v = np.array([r["quality"][qk] for r in runs])
                quality[qk] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                               "min": float(v.min()), "max": float(v.max())}
            dens = {dk: np.array([[row[dk] for row in r["quality"]["density"]] for r in runs])
                    for dk in ("density_pearson", "density_spearman")}
            quality["density"] = [{"K": K, **{dk: {"mean": float(d[:, i].mean()), "sd": float(d[:, i].std(ddof=1))}
                                              for dk, d in dens.items()}}
                                  for i, K in enumerate(K_CURVE)]
            auc = np.array([r["curves_full"]["AUC_lnK"] for r in runs])
            full = {m: np.array([r["curves_full"][m] for r in runs]) for m in ("B_NX", "R_NX")}
            curves_full = {"K": runs[0]["curves_full"]["K"],
                           **{m: {"mean": a.mean(0).tolist(), "min": a.min(0).tolist(), "max": a.max(0).tolist()}
                              for m, a in full.items()},
                           "AUC_lnK": {"mean": float(auc.mean()), "sd": float(auc.std(ddof=1)),
                                       "min": float(auc.min()), "max": float(auc.max())}}
            # the 2-D repetition of every seed (run_config computes it), aggregated the same way
            two_d = {tk: _agg([r["two_d"][tk] for r in runs]) for tk in runs[0]["two_d"]}
            cref = [coranking.evaluate(centred(X)[r["kept"]], r["Y"], (K_MAIN,), high_metric="cosine")["curves"][0]
                    for r in runs]
            centred_reference = {m: _agg([c[m] for c in cref]) for m in ("trustworthiness", "Q_NX", "B_NX")}
            sil = np.array([r["silhouette_projected"] for r in runs])
            sil2 = np.array([r["silhouette_projected_2d"] for r in runs])
            out["configs"].append({
                "model": mk, "algorithm": alg, "overrides": extra, "curves": summary, "quality": quality,
                "curves_full": curves_full, "centred_reference": centred_reference,
                "silhouette_projected": {"mean": float(sil.mean()), "sd": float(sil.std(ddof=1))},
                "silhouette_projected_2d": {"mean": float(sil2.mean()), "sd": float(sil2.std(ddof=1))},
                "two_d": two_d,
            })
            k10 = summary[K_CURVE.index(K_MAIN)]
            print(f"  {mk:6s} {alg:5s} {extra or ''} K=10: T={k10['trustworthiness']['mean']:.3f}"
                  f"±{k10['trustworthiness']['sd']:.3f}  B_NX={k10['B_NX']['mean']:+.4f}±{k10['B_NX']['sd']:.4f}")
    return out


RESAMPLING_REPS = 50
SEED_RESAMPLING = 20261224


def run_resampling(ds: dict, model_keys, cache: M.EmbeddingCache | None = None) -> dict:
    """Model differences with the projection recomputed inside every subsample.

    ``model_comparison`` keeps each layout fixed and only re-ranks inside a word
    subset, so its interval covers word sampling but not the projection's own
    variability. Here each repetition draws a random 80% of the words (the same
    subset for every model), projects that subset again with seed = repetition
    index (stochastic algorithms), and evaluates M_T, Q_NX and B_NX at the
    scaled neighbourhood size ``k_sub``, and the measures of the confirmatory
    claims (docs/PROTOCOL.md): M_C at ``k_sub``, the distance-order
    correlation rho_D and R_NX at floor(n/4). A paired difference uses the same
    subset; repetitions in which Isomap removed points in either model are
    skipped and counted. Two kinds of pairs: two models under one algorithm
    (``pairs``), and one configuration against PCA in one model
    (``contrasts_vs_pca``, the cells of claims C1 and C2). The point estimate
    is the full-sample difference (main matrix); see ``paired_interval``."""
    cache = cache or M.EmbeddingCache()
    labels = np.array([CATEGORY_INDEX[it["category"]] for it in ds["items"]])
    N = len(ds["items"])
    n = int(round(SUBSAMPLE_FRACTION * N))
    Ks = k_sub(n, N)
    rng = np.random.default_rng(SEED_RESAMPLING)
    subsets = [np.sort(rng.choice(N, n, replace=False)) for _ in range(RESAMPLING_REPS)]
    metrics = ("trustworthiness", "Q_NX", "B_NX", "continuity", "rho_D", "R_NX_Kg")
    kg_full, kg_sub = N // 4, n // 4
    vals, full = {}, {}
    for mk in model_keys:
        X = cache.get(mk, ds)
        for alg in P.MAIN_ALGORITHMS:
            Yf, df = P.project(X, alg)
            kept = np.asarray(df.get("kept", np.arange(N)))
            evf = coranking.evaluate(X[kept], Yf, (K_MAIN,), high_metric="cosine")
            cf = evf["curves"][0]
            rho_f = QM.evaluate(X[kept], Yf, labels[kept], (K_MAIN,))["distance_spearman"]
            full[(mk, alg)] = np.array([cf["trustworthiness"], cf["Q_NX"], cf["B_NX"], cf["continuity"],
                                        rho_f, evf["full"]["R_NX"][kg_full - 1]])
            rows = []
            for r, idx in enumerate(subsets):
                ov = {"random_state": r} if alg in STOCHASTIC else None
                res = run_config(X[idx], labels[idx], alg, Ks=(Ks,), overrides=ov, two_d=False)
                c = res["curves"][0]
                rows.append([c["trustworthiness"], c["Q_NX"], c["B_NX"], c["continuity"],
                             res["quality"]["distance_spearman"], res["curves_full"]["R_NX"][kg_sub - 1],
                             res["N_evaluated"]])
            vals[(mk, alg)] = np.array(rows)
            v = vals[(mk, alg)]
            print(f"  {mk:10s} {alg:9s} Q={v[:, 1].mean():.3f} +- {v[:, 1].std(ddof=1):.3f}  B={v[:, 2].mean():+.3f}",
                  flush=True)
    nm = len(metrics)
    out = {"fraction": SUBSAMPLE_FRACTION, "reps": RESAMPLING_REPS, "K": K_MAIN, "K_subsample": Ks,
           "K_global": kg_full, "K_global_subsample": kg_sub,
           "seed_subsets": SEED_RESAMPLING, "per_config": [], "pairs": [], "contrasts_vs_pca": []}
    for (mk, alg), v in vals.items():
        out["per_config"].append({"model": mk, "algorithm": alg,
                                  "N_evaluated_min": int(v[:, nm].min()),
                                  **{m: {"full": float(full[(mk, alg)][i]), "mean": float(v[:, i].mean()),
                                         "sd": float(v[:, i].std(ddof=1)),
                                         "values": [round(float(x), 6) for x in v[:, i]]}
                                     for i, m in enumerate(metrics)}})
    for alg in P.MAIN_ALGORITHMS:
        for i, a in enumerate(model_keys):
            for b in model_keys[i + 1:]:
                va, vb = vals[(a, alg)], vals[(b, alg)]
                ok = (va[:, nm] == n) & (vb[:, nm] == n)  # Isomap kept every word in both models
                d = va[ok, :nm] - vb[ok, :nm]
                f = full[(a, alg)] - full[(b, alg)]
                out["pairs"].append({"algorithm": alg, "a": a, "b": b, "skipped": int((~ok).sum()),
                                     **{m: paired_interval(d[:, k], f[k], n, N) for k, m in enumerate(metrics)}})
    for mk in model_keys:
        for alg in P.MAIN_ALGORITHMS:
            if alg == "pca":
                continue
            va, vp = vals[(mk, alg)], vals[(mk, "pca")]
            ok = (va[:, nm] == n) & (vp[:, nm] == n)
            d = va[ok, :nm] - vp[ok, :nm]
            f = full[(mk, alg)] - full[(mk, "pca")]
            out["contrasts_vs_pca"].append({"model": mk, "algorithm": alg, "skipped": int((~ok).sum()),
                                            **{m: paired_interval(d[:, k], f[k], n, N)
                                               for k, m in enumerate(metrics)}})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", type=Path, default=D.DEFAULT_OUT)
    ap.add_argument("--models", default=",".join(M.MODELS))
    ap.add_argument("--ablation", action="store_true", help="run PCA-NC instead of the main matrix")
    ap.add_argument("--sensitivity", action="store_true",
                    help="multi-seed / perplexity sensitivity of t-SNE and UMAP")
    ap.add_argument("--robustness", action="store_true",
                    help="centred vectors and Euclidean metric inside the projections")
    ap.add_argument("--resampling", action="store_true",
                    help="model differences with the projection recomputed inside word subsamples")
    ap.add_argument("--allow-provisional", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args(argv)

    ds = D.load(args.dataset)
    if not ds["frozen"] and not args.allow_provisional:
        raise SystemExit("dataset is not frozen (built without every model tokenizer); "
                         "pass --allow-provisional for exploratory runs only")
    keys = tuple(args.models.split(","))
    missing = set(keys) - set(ds["models"])
    if missing:
        raise SystemExit(f"dataset has no token ids for {sorted(missing)}")
    kind = ("sensitivity" if args.sensitivity else "robustness" if args.robustness
            else "resampling" if args.resampling else "ablation" if args.ablation else "main")
    algorithms = ("pca_nc",) if args.ablation else P.MAIN_ALGORITHMS
    result = {
        "kind": kind,
        "provisional": not ds["frozen"],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_hash": ds["dataset_hash"],
        "N": ds["N"],
        "K_main": K_MAIN,
        "K_curve": list(K_CURVE),
        "preprocessing": "static input embedding, float32, L2-normalised",
        "extraction": "full download" if os.environ.get("ENSY_FULL_DOWNLOAD") else "HTTP Range rows",
        "high_dim_metric": "cosine (rank-equivalent to euclidean after L2)",
        "low_dim_metric": "euclidean",
        "seed": P.SEED,
        "isomap_policy": "giant component of the k-NN graph only (Tenenbaum et al., 2000, note 19)",
        "model_revisions": {k: ds["models"][k].get("revision") for k in keys},
        "environment": environment(),
        **(run_sensitivity(ds, keys) if args.sensitivity
           else run_robustness(ds, keys) if args.robustness
           else run_resampling(ds, keys) if args.resampling else run(ds, keys, algorithms)),
    }
    layouts = result.pop("_layouts", None)
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{kind}{'_provisional' if result['provisional'] else ''}_{ds['dataset_hash'][:12]}.json"
    path = args.out / name
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"-> {path}")
    if layouts:  # the projected coordinates, for figures and re-analysis
        lp = path.with_name(path.stem.replace(kind, f"{kind}_layouts", 1) + ".npz")
        np.savez_compressed(lp, **layouts)
        print(f"-> {lp}")


if __name__ == "__main__":
    main()
