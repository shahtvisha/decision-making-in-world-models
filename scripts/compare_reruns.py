"""Compare two runs of the value-ranking evaluation array by array (reproducibility check).

Usage: python -m scripts.compare_reruns outputs/value_ranking outputs/value_ranking_rerun [--atol 1e-9]
Compares every .npz array and every number in the JSON summaries of the fixed-state and closed-loop
outputs. Exits non-zero if any value differs by more than the tolerance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _numbers(node, prefix=""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _numbers(v, f"{prefix}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _numbers(v, f"{prefix}[{i}]")
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        yield prefix, float(node)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--atol", type=float, default=1e-9)
    args = parser.parse_args(argv)
    files = sorted(p.relative_to(args.second) for p in args.second.glob("topdown_seed*/**/*")
                   if p.suffix in (".npz", ".json") and p.name != "collection.json")
    worst, compared, failures = 0.0, 0, []
    for rel in files:
        a, b = args.first / rel, args.second / rel
        if not a.exists():
            failures.append(f"missing in first run: {rel}")
            continue
        if rel.suffix == ".npz":
            x, y = np.load(a), np.load(b)
            if set(x.files) != set(y.files):
                failures.append(f"{rel}: different arrays")
                continue
            for k in x.files:
                if x[k].shape != y[k].shape:
                    d = np.inf
                elif x[k].dtype.kind in "fiub":
                    xf, yf = x[k].astype(float), y[k].astype(float)
                    # NaN must sit at the same positions in both runs; otherwise the arrays differ
                    if not np.array_equal(np.isnan(xf), np.isnan(yf)):
                        d = np.inf
                    else:
                        ok = ~np.isnan(xf)
                        d = float(np.max(np.abs(xf[ok] - yf[ok]))) if ok.any() else 0.0
                else:
                    d = 0.0 if np.array_equal(x[k], y[k]) else np.inf
                worst, compared = max(worst, d), compared + x[k].size
                if d > args.atol:
                    failures.append(f"{rel}:{k} max |diff| {d:.3e}")
        else:
            xa, ya = dict(_numbers(json.loads(a.read_text()))), dict(_numbers(json.loads(b.read_text())))
            if set(xa) != set(ya):
                failures.append(f"{rel}: different keys")
            for k in set(xa) & set(ya):
                d = abs(xa[k] - ya[k]) if np.isfinite(xa[k]) or np.isfinite(ya[k]) else 0.0
                worst, compared = max(worst, d), compared + 1
                if d > args.atol:
                    failures.append(f"{rel}{k}: |diff| {d:.3e}")
    print(json.dumps({"files": len(files), "values_compared": compared, "max_abs_diff": worst,
                      "tolerance": args.atol, "failures": failures[:20], "num_failures": len(failures)}, indent=2))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
