"""Compare two result files (e.g. local vs GitHub Actions): reproducibility check T4.

Run:  python -m ensy.compare results/main_X.json other/main_X.json [--tol 1e-5] [--markdown] [--strict]

Every number in the two files is compared at the same path (configurations,
curves, quality measures, original-space descriptors, baselines, intervals),
whatever the kind of result; only the run's metadata (``environment``,
``created_utc``) and the library versions recorded under ``lexical`` are left out. A difference in structure (a key or list item
present in one file only, a changed string) counts as a failure. The report
gives the largest absolute difference per top-level section and per
configuration. Exit status 1 when any difference exceeds the tolerance and
--strict is given.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

IGNORED = {"environment", "created_utc"}
# Library version strings recorded next to results (not results themselves).
IGNORED_PATHS = {("lexical", "lemmatizer"), ("lexical", "wordfreq")}


def _label(c) -> str:
    """Readable name of a configuration entry."""
    if not isinstance(c, dict):
        return "?"
    parts = [str(c.get(k)) for k in ("model", "algorithm", "variant") if c.get(k) is not None]
    ov = c.get("overrides")
    if ov:
        parts.append(",".join(f"{k}={v}" for k, v in sorted(ov.items())))
    if "a" in c and "b" in c:
        parts.append(f"{c['a']}-{c['b']}")
    return "/".join(parts) or "?"


def walk(a, b, path=(), out=None):
    """Yield (path, |a - b|) for numbers and (path, None) for structural differences."""
    out = [] if out is None else out
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        if a != b:
            out.append((path, None))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            out.append((path, 0.0))
        else:
            out.append((path, abs(float(a) - float(b))))
    elif isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if (not path and k in IGNORED) or path + (k,) in IGNORED_PATHS:
                continue
            if k not in a or k not in b:
                out.append((path + (k,), None))
            else:
                walk(a[k], b[k], path + (k,), out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, None))
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, path + (i,), out)
    elif a != b:
        out.append((path, None))
    return out


def summarise(a: dict, b: dict) -> tuple[list[dict], list[str], float]:
    """Rows of (section, entry, max |diff|, where), structural differences, worst value."""
    if a.get("dataset_hash") != b.get("dataset_hash"):
        raise SystemExit(f"different datasets: {str(a.get('dataset_hash'))[:12]} vs {str(b.get('dataset_hash'))[:12]}")
    diffs = walk(a, b)
    structural = ["/".join(map(str, p)) for p, d in diffs if d is None]
    groups: dict[tuple, tuple[float, str]] = {}
    for p, d in diffs:
        if d is None:
            continue
        sec = str(p[0]) if p else "(root)"
        entry = ""
        if len(p) > 1 and isinstance(p[1], int):
            entry = _label(a[p[0]][p[1]])
        elif len(p) > 1:
            entry = str(p[1])
        key = (sec, entry)
        if key not in groups or d > groups[key][0]:
            groups[key] = (d, "/".join(map(str, p[2:]))[:60])
    rows = [{"section": s, "entry": e, "max_diff": v, "at": w} for (s, e), (v, w) in sorted(groups.items())]
    worst = max((r["max_diff"] for r in rows), default=0.0)
    return rows, structural, worst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args(argv)
    a = json.loads(args.a.read_text(encoding="utf-8"))
    b = json.loads(args.b.read_text(encoding="utf-8"))
    rows, structural, worst = summarise(a, b)
    env = lambda r: (f"{r['environment'].get('processor')} | {r['environment'].get('platform')} | "
                     f"commit {str(r['environment'].get('commit_sha'))[:8]}")
    above = [r for r in rows if r["max_diff"] > args.tol]
    if args.markdown:
        print(f"### {args.a.name}: every number compared (tolerance {args.tol:g})\n")
        print(f"- A: `{args.a}`: {env(a)}\n- B: `{args.b}`: {env(b)}\n")
        print(f"{len(rows)} entries; largest difference **{worst:.2e}**; "
              f"{len(above)} above tolerance; {len(structural)} structural differences.\n")
        if above or structural:
            print("| Section | Entry | max abs diff | at |\n|---|---|---|---|")
            for r in above[:50]:
                print(f"| {r['section']} | {r['entry']} | {r['max_diff']:.2e} | `{r['at']}` |")
            for s in structural[:20]:
                print(f"| structure | `{s}` | n/a | |")
            print()
    else:
        for r in rows:
            flag = "  <-- above tolerance" if r["max_diff"] > args.tol else ""
            print(f"{r['section']:22s} {r['entry'][:40]:40s} {r['max_diff']:.2e}{flag}")
        for s in structural:
            print(f"STRUCTURE {s}")
        print(f"worst {worst:.2e}; {len(above)} above tolerance {args.tol:g}; {len(structural)} structural")
    if args.strict and (above or structural):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
