"""Compare two result files (e.g. local vs GitHub Actions) -- reproducibility check T4.

Run:  python -m ensy.compare results/main_X.json other/main_X.json [--tol 1e-3] [--markdown]

Configurations are matched by (model, algorithm[/variant]); for every metric the
maximum absolute difference over K is reported (sensitivity files: of the seed
means). Exit status 1 when any difference exceeds the tolerance and --strict is
given; ``--skip umap`` leaves an algorithm out (used on processors with
AVX-512, where UMAP is not bit-reproducible; docs/AUDIT.md section 4).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

METRICS = ("trustworthiness", "continuity", "Q_NX", "B_NX")
QUALITY = ("stress_sn", "distance_spearman", "distance_pearson", "davies_bouldin",
           "knn_purity", "separation_auc")


def _key(c: dict) -> tuple:
    """(model, algorithm) for main/ablation; sensitivity and robustness files add
    the perplexity override or the preprocessing variant."""
    extra = c.get("variant") or (f"p{c['overrides']['perplexity']:g}" if c.get("overrides") else "")
    return (c["model"], c["algorithm"] + (f"/{extra}" if extra else ""))


def _index(result: dict) -> dict:
    return {_key(c): c for c in result["configs"]}


def _val(x):
    """Plain number, or the mean of a sensitivity summary."""
    return x["mean"] if isinstance(x, dict) else x


def compare(a: dict, b: dict, skip=()) -> list[dict]:
    if a["dataset_hash"] != b["dataset_hash"]:
        raise SystemExit(f"different datasets: {a['dataset_hash'][:12]} vs {b['dataset_hash'][:12]}")
    ia, ib = _index(a), _index(b)
    rows = []
    for key in sorted(set(ia) & set(ib)):
        if key[1].split("/")[0] in skip:
            continue
        ca, cb = ia[key], ib[key]
        row = {"model": key[0], "algorithm": key[1]}
        for m in METRICS:
            row[m] = max(abs(_val(x[m]) - _val(y[m])) for x, y in zip(ca["curves"], cb["curves"]))
        row["silhouette"] = abs(_val(ca["silhouette_projected"]) - _val(cb["silhouette_projected"]))
        # scope measures (ensy/quality.py); absent from results produced before they existed
        qa, qb = ca.get("quality"), cb.get("quality")
        if qa and qb:
            diffs = [abs(_val(qa[m]) - _val(qb[m])) for m in QUALITY
                     if qa.get(m) is not None and qb.get(m) is not None]
            diffs += [abs(_val(x["density_pearson"]) - _val(y["density_pearson"]))
                      for x, y in zip(qa["density"], qb["density"])]
            row["scope_measures"] = max(diffs) if diffs else 0.0
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--skip", default="", help="comma-separated algorithms not to compare")
    args = ap.parse_args(argv)
    a = json.loads(args.a.read_text(encoding="utf-8"))
    b = json.loads(args.b.read_text(encoding="utf-8"))
    rows = compare(a, b, skip=tuple(x for x in args.skip.split(",") if x))
    cols = (*METRICS, "silhouette") + (("scope_measures",) if all("scope_measures" in r for r in rows) and rows else ())
    worst = max((r[c] for r in rows for c in cols), default=0.0)
    env = lambda r: f"{r['environment']['platform']} | sklearn {r['environment']['scikit_learn']} | umap {r['environment']['umap_learn']}"
    if args.markdown:
        print(f"### Reproducibility: max |Δ| over K (tolerance {args.tol:g})\n")
        print(f"- A: `{args.a}` — {env(a)}\n- B: `{args.b}` — {env(b)}\n")
        print("| model | algorithm | " + " | ".join(cols) + " |")
        print("|---|---|" + "---|" * len(cols))
        for r in rows:
            cells = [f"{r[c]:.2e}{' ⚠' if r[c] > args.tol else ''}" for c in cols]
            print(f"| {r['model']} | {r['algorithm']} | " + " | ".join(cells) + " |")
        print(f"\n**Worst difference: {worst:.2e}** — {'within' if worst <= args.tol else 'ABOVE'} tolerance.")
    else:
        for r in rows:
            print(f"{r['model']:7s} {r['algorithm']:7s} " + " ".join(f"{c}={r[c]:.2e}" for c in cols))
        print(f"worst={worst:.2e} tol={args.tol:g}")
    if args.strict and worst > args.tol:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
