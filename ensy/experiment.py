"""Experiment runner: 4 models x 5 projection configurations (plan Section 10).

Run:  python -m ensy.experiment [--dataset data/dataset.json] [--models qwen,gemma2,gpt2,bert]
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
        "cpu_count": os.cpu_count(),
        "threadpools": blas,
        "projection_threads": P.N_THREADS,  # BLAS and OpenMP threads for t-SNE and UMAP
        "kernel_env": {k: os.environ.get(k) for k in ("OPENBLAS_CORETYPE", "NUMBA_CPU_NAME")},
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
               overrides: dict | None = None) -> dict:
    Y, diag = P.project(X, algorithm, overrides)
    kept = np.asarray(diag.pop("kept", np.arange(len(X))))
    ev = coranking.evaluate(X[kept], Y, Ks, high_metric="cosine")
    # Silhouette is also reported on a genuine 2-D projection (same parameters,
    # n_components = 2) -- the scope document's setting -- next to the 3-D one.
    Y2, diag2 = P.project(X, algorithm, {**(overrides or {}), "n_components": 2})
    kept2 = np.asarray(diag2.get("kept", np.arange(len(X))))
    return {
        "algorithm": algorithm,
        "params": {**P.PARAMS[algorithm], **(overrides or {})},
        "diagnostics": diag,
        "N_evaluated": int(len(kept)),
        "curves": ev["curves"],
        "silhouette_projected": silhouette(Y, labels[kept]),
        "silhouette_projected_2d": silhouette(Y2, labels[kept2]),
        "quality": QM.evaluate(X[kept], Y, labels[kept], Ks),
        "Y": Y,
        "kept": kept,
        "local_b_nx": ev["local_b_nx"],
    }


def run(ds: dict, model_keys, algorithms, cache: M.EmbeddingCache | None = None) -> dict:
    cache = cache or M.EmbeddingCache()
    labels = np.array([CATEGORY_INDEX[it["category"]] for it in ds["items"]])
    out = {"configs": []}
    for mk in model_keys:
        X = cache.get(mk, ds)
        sil_high = silhouette(X, labels, metric="cosine")
        db_high = QM.davies_bouldin(X, labels)  # Euclidean on the unit sphere
        for alg in algorithms:
            res = run_config(X, labels, alg)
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
            for qk in ("stress_sn", "distance_spearman", "davies_bouldin"):
                v = np.array([r["quality"][qk] for r in runs])
                quality[qk] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}
            dens = np.array([[row["density_pearson"] for row in r["quality"]["density"]] for r in runs])
            quality["density"] = [{"K": K, "density_pearson": {"mean": float(dens[:, i].mean()),
                                                               "sd": float(dens[:, i].std(ddof=1))}}
                                  for i, K in enumerate(K_CURVE)]
            sil = np.array([r["silhouette_projected"] for r in runs])
            sil2 = np.array([r["silhouette_projected_2d"] for r in runs])
            out["configs"].append({
                "model": mk, "algorithm": alg, "overrides": extra, "curves": summary, "quality": quality,
                "silhouette_projected": {"mean": float(sil.mean()), "sd": float(sil.std(ddof=1))},
                "silhouette_projected_2d": {"mean": float(sil2.mean()), "sd": float(sil2.std(ddof=1))},
            })
            k10 = summary[K_CURVE.index(K_MAIN)]
            print(f"  {mk:6s} {alg:5s} {extra or ''} K=10: T={k10['trustworthiness']['mean']:.3f}"
                  f"±{k10['trustworthiness']['sd']:.3f}  B_NX={k10['B_NX']['mean']:+.4f}±{k10['B_NX']['sd']:.4f}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", type=Path, default=D.DEFAULT_OUT)
    ap.add_argument("--models", default=",".join(M.MODELS))
    ap.add_argument("--ablation", action="store_true", help="run PCA-NC instead of the main matrix")
    ap.add_argument("--sensitivity", action="store_true",
                    help="multi-seed / perplexity sensitivity of t-SNE and UMAP")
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
    kind = "sensitivity" if args.sensitivity else "ablation" if args.ablation else "main"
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
        **(run_sensitivity(ds, keys) if args.sensitivity else run(ds, keys, algorithms)),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{kind}{'_provisional' if result['provisional'] else ''}_{ds['dataset_hash'][:12]}.json"
    path = args.out / name
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
