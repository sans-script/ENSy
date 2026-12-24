#!/usr/bin/env python3
"""Fingerprint every stage of ENSy's PCA, to find where two machines first differ.

Prints, for one model of the exploratory sample, the SHA-256 (first 16 hex digits)
of: the input rows X (float32), the column mean, the centred matrix, its float64
copy, the singular values, the right singular vectors (sign-fixed), the layout Y;
and the BLAS/LAPACK libraries in use. Run it on two machines with the same commit
and compare the outputs line by line.

Run:  python scripts/pca_stages.py [--model qwen] [--json out.json]
"""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ensy  # noqa: E402,F401  (kernel pins before numpy)
import numpy as np  # noqa: E402

from ensy import dataset as D, models as M, projection as P  # noqa: E402


def h(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    from threadpoolctl import threadpool_info

    ds = D.load(ROOT / "data" / "dataset.json")
    X = M.EmbeddingCache().get(args.model, ds)
    out = {"platform": platform.platform(), "numpy": np.__version__,
           "threadpools": [{k: p.get(k) for k in ("internal_api", "version", "architecture", "filepath")}
                           for p in threadpool_info()]}
    with P._pinned_threads():
        mu = X.mean(axis=0)
        Xc = X - mu
        X64 = Xc.astype(np.float64)
        U, S, Vt = np.linalg.svd(X64, full_matrices=False)
        n = P.N_COMPONENTS
        signs = np.sign(Vt[np.arange(n), np.abs(Vt[:n]).argmax(axis=1)])
        V = Vt[:n].T * signs
        Y = Xc @ V
        Y_ref, _ = P.project(X, "pca")
    out["stages"] = {"X": h(X), "mean": h(mu), "Xc": h(Xc), "Xc64": h(X64), "S": h(S),
                     "V": h(V), "Y": h(Y), "Y_project": h(Y_ref),
                     "max_abs_Y": float(np.abs(Y).max())}
    # When two machines differ in V or Y, these show how much (in units of the last place)
    out["S_head"] = [float(x).hex() for x in S[:3]]
    out["V_head"] = [float(x).hex() for x in V[:3, 0]]
    print(json.dumps(out, indent=1))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
