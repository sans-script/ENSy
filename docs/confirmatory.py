#!/usr/bin/env python3
"""Evaluate the confirmatory claims C1 to C3 of docs/PROTOCOL.md.

Reads results/main_<hash>.json and results/sensitivity_<hash>.json and prints, per
claim, the cells that meet the frozen criterion and the outcome (supported, partly
supported, not supported). ``--json`` writes the evaluation for update_results.py.
The criteria are those of the protocol and are not to be changed after it was
committed.

Run:  python docs/confirmatory.py --hash 37ad3d560734 [--json results/confirmatory_<hash>.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NEIGHBOURHOOD = ("tsne", "tsne_p30", "umap")  # t-SNE p=5, t-SNE p=30, UMAP
ALL = ("pca", "tsne", "tsne_p30", "umap", "isomap")


def outcome(n_ok: int, n_all: int) -> str:
    if n_ok == n_all:
        return "supported"
    return "partly supported" if 2 * n_ok >= n_all else "not supported"


def evaluate(h: str, results_dir: Path) -> dict:
    load = lambda k: json.loads((results_dir / f"{k}_{h}.json").read_text(encoding="utf-8"))
    main, sens = load("main"), load("sensitivity")
    N = main["N"]
    Kg = N // 4
    models = list(dict.fromkeys(c["model"] for c in main["configs"]))
    cfg = {(c["model"], c["algorithm"]): c for c in main["configs"]}
    sname = lambda c: "tsne_p30" if c["algorithm"] == "tsne" and c["overrides"].get("perplexity") == 30.0 else c["algorithm"]
    S = {(c["model"], sname(c)): c for c in sens["configs"]}
    k10 = lambda m, a, key: next(p for p in cfg[(m, a)]["curves"] if p["K"] == 10)[key]
    s10 = lambda m, a, key: next(p for p in S[(m, a)]["curves"] if p["K"] == 10)[key]
    rho = lambda m, a: cfg[(m, a)]["quality"]["distance_spearman"]
    rg = lambda m, a: cfg[(m, a)]["curves_full"]["R_NX"][Kg - 1]

    cells = {"C1_trustworthiness": [], "C1_continuity": [], "C2_rho_D": [], "C2_R_NX_Kg": []}
    for m in models:
        for a in NEIGHBOURHOOD:
            for key, name in (("trustworthiness", "C1_trustworthiness"), ("continuity", "C1_continuity")):
                lo, ref = s10(m, a, key)["min"], k10(m, "pca", key)
                cells[name].append({"model": m, "config": a, "seed_min": lo, "pca": ref, "ok": lo > ref})
            hi = S[(m, a)]["quality"]["distance_spearman"]["max"]
            cells["C2_rho_D"].append({"model": m, "config": a, "seed_max": hi, "pca": rho(m, "pca"), "ok": rho(m, "pca") > hi})
            hi = S[(m, a)]["curves_full"]["R_NX"]["max"][Kg - 1]
            cells["C2_R_NX_Kg"].append({"model": m, "config": a, "seed_max": hi, "pca": rg(m, "pca"), "ok": rg(m, "pca") > hi})

    measures = {
        "M_T(10)": lambda m, a: k10(m, a, "trustworthiness"),
        "M_C(10)": lambda m, a: k10(m, a, "continuity"),
        "rho_D": rho,
        f"R_NX({Kg})": rg,
        "AUC_lnK": lambda m, a: cfg[(m, a)]["curves_full"]["AUC_lnK"],
    }
    c3 = []
    for m in models:
        best = {name: max(ALL, key=lambda a: f(m, a)) for name, f in measures.items()}
        universal = len(set(best.values())) == 1
        c3.append({"model": m, "best": best, "ok": not universal})

    out = {"dataset_hash": main["dataset_hash"], "N": N, "K_g": Kg, "cells": cells, "C3": c3, "outcomes": {}}
    for name, rows in cells.items():
        n_ok = sum(r["ok"] for r in rows)
        out["outcomes"][name] = {"met": n_ok, "of": len(rows), "outcome": outcome(n_ok, len(rows))}
    for claim in ("C1", "C2"):
        rows = [r for k, v in cells.items() if k.startswith(claim) for r in v]
        n_ok = sum(r["ok"] for r in rows)
        out["outcomes"][claim] = {"met": n_ok, "of": len(rows), "outcome": outcome(n_ok, len(rows))}
    n3 = sum(r["ok"] for r in c3)
    out["outcomes"]["C3"] = {"met": n3, "of": len(c3), "outcome": "supported" if n3 == len(c3) else
                             ("partly supported" if 2 * n3 >= len(c3) else "not supported")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hash", required=True)
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    ev = evaluate(args.hash, args.results_dir)
    for name, o in ev["outcomes"].items():
        print(f"{name:20s} {o['met']:2d} of {o['of']:2d}  {o['outcome']}")
    for name, rows in ev["cells"].items():
        bad = [f"{r['model']}/{r['config']}" for r in rows if not r["ok"]]
        if bad:
            print(f"  {name}: not met in {', '.join(bad)}")
    for r in ev["C3"]:
        if not r["ok"]:
            print(f"  C3: {r['model']} has one configuration best on every measure: {r['best']}")
    if args.json:
        args.json.write_text(json.dumps(ev, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
