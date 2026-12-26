#!/usr/bin/env python3
"""Aggregate CK/MS/MyScaleDB experiment raw CSVs and build 3-way comparisons."""

from __future__ import annotations

import csv
import pathlib
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from aggregate_ck_ms_results import aggregate  # noqa: E402
from vectordb_bench import config  # noqa: E402

BASE = pathlib.Path(config.RESULTS_LOCAL_DIR)
DIRS = {
    "ck": BASE / "ck_experiments",
    "ms": BASE / "ms_experiments",
    "msdb": BASE / "msdb_experiments",
}
MEAN_FILES = {
    "ck": "ck_experiments_mean.csv",
    "ms": "ms_experiments_mean.csv",
    "msdb": "msdb_experiments_mean.csv",
}
METRICS = [
    "qps",
    "latency_avg_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "recall",
    "index_build_sec",
    "index_size_bytes",
    "update_rows_per_sec",
]
RATIO_METRICS = ["qps", "latency_avg_ms", "latency_p95_ms", "latency_p99_ms", "recall", "index_build_sec"]


def base_key(r: dict) -> tuple[str, str, str, str, str]:
    return (r["experiment"], r["scale"], r["M"], r["ef_c"], r.get("text_query_type", ""))


def to_float(v) -> float | None:
    if v in ("", None, "nan"):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main() -> None:
    mean_rows = {}
    for engine, d in DIRS.items():
        raw = d / "raw.csv"
        if not raw.exists():
            raise SystemExit(f"missing raw CSV: {raw}")
        mean_rows[engine] = aggregate(raw, d / MEAN_FILES[engine])
        print(f"wrote {d / MEAN_FILES[engine]} ({len(mean_rows[engine])} rows)")

    by_engine: dict[str, dict[tuple, list[dict]]] = {
        e: defaultdict(list) for e in ("ck", "ms", "msdb")
    }
    for e, rows in mean_rows.items():
        for r in rows:
            by_engine[e][base_key(r)].append(r)

    base_keys = set(by_engine["ck"]) & set(by_engine["ms"]) & set(by_engine["msdb"])
    base_keys = sorted(base_keys, key=lambda x: (x[0], x[1], int(x[2] or 0), int(x[3] or 0), x[4]))

    detail = []
    for k in base_keys:
        ck_rows = by_engine["ck"][k]
        ms_rows = by_engine["ms"][k]
        msdb_rows = by_engine["msdb"][k]
        # CK text experiment has two modes (order_by_id / order_by_score_desc); pair each with MS/MSDB baseline.
        for ck in ck_rows:
            for ms in ms_rows:
                for msdb in msdb_rows:
                    row = {
                        "experiment": k[0],
                        "scale": k[1],
                        "M": k[2],
                        "ef_c": k[3],
                        "text_query_type": k[4],
                        "text_mode": ck.get("text_mode", ""),
                        "runs_ck": ck["runs"],
                        "runs_ms": ms["runs"],
                        "runs_msdb": msdb["runs"],
                    }
                    for m in METRICS:
                        cv = to_float(ck.get(f"{m}_mean"))
                        mv = to_float(ms.get(f"{m}_mean"))
                        dv = to_float(msdb.get(f"{m}_mean"))
                        row[f"ck_{m}"] = f"{cv:.4f}" if cv is not None else ""
                        row[f"ms_{m}"] = f"{mv:.4f}" if mv is not None else ""
                        row[f"msdb_{m}"] = f"{dv:.4f}" if dv is not None else ""
                        row[f"ms_over_ck_{m}"] = f"{mv / cv:.4f}" if cv not in (None, 0) and mv is not None else ""
                        row[f"msdb_over_ck_{m}"] = f"{dv / cv:.4f}" if cv not in (None, 0) and dv is not None else ""
                        row[f"msdb_over_ms_{m}"] = f"{dv / mv:.4f}" if mv not in (None, 0) and dv is not None else ""
                    detail.append(row)

    detail_path = BASE / "ck_ms_msdb_comparison.csv"
    with detail_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(detail[0].keys()))
        w.writeheader()
        w.writerows(detail)

    # summary grouped by (experiment, scale, text_mode), averaging over M/ef_c/query_type configs
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in detail:
        grouped[(row["experiment"], row["scale"], row.get("text_mode", ""))].append(row)

    summary = []
    for (exp_name, scale, text_mode), rows in sorted(grouped.items()):
        out = {
            "experiment": exp_name,
            "scale": scale,
            "text_mode": text_mode,
            "configs_ck": len(rows),
            "configs_ms": len(rows),
            "configs_msdb": len(rows),
        }
        for m in METRICS:
            vals = {}
            for e in ("ck", "ms", "msdb"):
                arr = [v for r in rows if (v := to_float(r.get(f"{e}_{m}"))) is not None]
                vals[e] = statistics.mean(arr) if arr else None
                out[f"{e}_{m}_mean"] = f"{vals[e]:.4f}" if vals[e] is not None else ""
            cv, mv, dv = vals["ck"], vals["ms"], vals["msdb"]
            out[f"ms_over_ck_{m}"] = f"{mv / cv:.4f}" if cv not in (None, 0) and mv is not None else ""
            out[f"msdb_over_ck_{m}"] = f"{dv / cv:.4f}" if cv not in (None, 0) and dv is not None else ""
            out[f"msdb_over_ms_{m}"] = f"{dv / mv:.4f}" if mv not in (None, 0) and dv is not None else ""
        summary.append(out)

    summary_path = BASE / "ck_ms_msdb_comparison_summary.csv"
    with summary_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print(f"wrote {detail_path} ({len(detail)} rows)")
    print(f"wrote {summary_path} ({len(summary)} rows)")

if __name__ == "__main__":
    main()
