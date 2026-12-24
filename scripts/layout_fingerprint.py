"""Print a SHA-256 fingerprint of every main-matrix layout.

Run it on two machines to check that the projections are bit-identical:
    python scripts/layout_fingerprint.py [EMBEDDING_CACHE_DIR]
"""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ensy  # noqa: E402,F401  kernel settings before numpy
import numpy as np  # noqa: E402

from ensy import models as M  # noqa: E402
from ensy.projection import MAIN_ALGORITHMS, project  # noqa: E402

ds = json.loads((ROOT / "data" / "dataset.json").read_text(encoding="utf-8"))
cache = M.EmbeddingCache(sys.argv[1] if len(sys.argv) > 1 else ROOT / ".cache" / "embeddings")
keys = sys.argv[2].split(",") if len(sys.argv) > 2 else list(ds["models"])
for mk in keys:
    X = cache.get(mk, ds)
    for alg in MAIN_ALGORITHMS:
        Y, _ = project(X, alg)
        print(f"{mk:8s} {alg:9s} {hashlib.sha256(np.ascontiguousarray(Y).tobytes()).hexdigest()[:16]}", flush=True)
print("cpu:", next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?"),
      "| cores:", os.cpu_count())
