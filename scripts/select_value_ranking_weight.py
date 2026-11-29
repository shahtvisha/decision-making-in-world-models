"""Apply the pre-registered lambda selection rule (docs/value_ranking_spec.md) to the trained heads.

Reads only the validation statistics in outputs/value_ranking/topdown_seed*/w*/summary.json and writes
<root>/selection.json. No test, planner-visited or planning metric is read.

Usage: python -m scripts.select_value_ranking_weight [--root outputs/value_ranking] [--max-val-mse-ratio 1.10]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from world_model.training.value_ranking import select_weight


def collect_summaries(root: Path) -> dict[float, list[dict]]:
    """weight -> per-seed training summaries. Raises if the seeds do not cover the same weights."""
    summaries: dict[float, list[dict]] = {}
    seed_dirs = sorted(p for p in root.glob("topdown_seed*") if p.is_dir())
    if not seed_dirs:
        raise FileNotFoundError(f"no topdown_seed* directories under {root}")
    grids = set()
    for seed_dir in seed_dirs:
        files = sorted(seed_dir.glob("w*/summary.json"))
        grids.add(tuple(sorted(p.parent.name for p in files)))
        for f in files:
            s = json.loads(f.read_text())
            summaries.setdefault(float(s["weight"]), []).append(s)
    if len(grids) != 1:
        raise ValueError(f"seeds were trained on different weight grids: {grids}")
    return summaries


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/value_ranking"))
    parser.add_argument("--max-val-mse-ratio", type=float, default=1.10)
    args = parser.parse_args(argv)
    result = select_weight(collect_summaries(args.root), args.max_val_mse_ratio)
    out = args.root / "selection.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({"selected_weight": result["selected_weight"], "written": str(out)}))


if __name__ == "__main__":
    main()
