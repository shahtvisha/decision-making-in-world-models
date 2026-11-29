"""Experiment figures (SVG + an HTML report) from outputs/core/results.json.

Usage (from the repository root, after scripts.aggregate_core_suite):
    python -m scripts.plot_core_suite [--root outputs/core]
Writes <root>/figures/<observation>_<metric>.svg and <root>/figures/index.html.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from world_model.evaluation.figures import build_charts, render_svg, report_html


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/core"))
    args = parser.parse_args(argv)
    results = json.loads((args.root / "results.json").read_text())
    charts = build_charts(results)
    out = args.root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    svgs = {}
    for observation, items in charts.items():
        for stem, chart in items:
            svgs[f"{observation}_{stem}"] = render_svg(chart)
            (out / f"{observation}_{stem}.svg").write_text(svgs[f"{observation}_{stem}"])
    (out / "index.html").write_text(report_html(charts, svgs))
    print(out / "index.html")


if __name__ == "__main__":
    main()
