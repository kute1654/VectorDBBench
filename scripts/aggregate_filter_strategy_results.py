#!/usr/bin/env python3
"""Pivot filtered vector filter-strategy results into a CK/MS/MyScaleDB comparison CSV."""

from __future__ import annotations

import csv
import pathlib
import sys
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from vectordb_bench import config  # noqa: E402

BASE = pathlib.Path(config.RESULTS_LOCAL_DIR) / "filter_strategy_experiments"
SUMMARY = BASE / "summary.csv"
OUT = BASE / "filter_strategy_comparison.csv"
METRICS = ["qps", "recall", "latency_avg_ms", "latency_p95_ms", "latency_p99_ms", "rows_returned_avg", "underfill_rate"]


def main() -> None:
    rows = list(csv.DictReader(SUMMARY.open()))
    by_key = defaultdict(dict)
    for r in rows:
        key = (r["scale"], float(r["filter_ratio"]), r["strategy"], r.get("fetch", ""))
        by_key[key][r["engine"]] = r

    strategy_order = {"prefilter": 0, "in_traversal_filter": 1, "postfilter": 2}

    def sort_key(x):
        scale, ratio, strategy, fetch = x
        return (scale, ratio, strategy_order.get(strategy, 9), int(fetch or 0))

    out_rows = []
    for (scale, ratio, strategy, fetch) in sorted(by_key, key=sort_key):
        engines = by_key[(scale, ratio, strategy, fetch)]
        out = {
            "scale": scale,
            "filter_ratio": f"{ratio:g}",
            "strategy": strategy,
            "fetch": fetch,
        }
        for eng in ("ck", "ms", "msdb"):
            r = engines.get(eng, {})
            out[f"{eng}_runs"] = r.get("runs", "")
            for m in METRICS:
                out[f"{eng}_{m}"] = r.get(f"{m}_mean", "")
        out_rows.append(out)

    if not out_rows:
        raise SystemExit("no summary rows")
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {OUT} ({len(out_rows)} rows)")


if __name__ == "__main__":
    main()
