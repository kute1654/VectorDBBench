#!/usr/bin/env python3
"""Aggregate CK/MS experiment raw CSVs into mean tables and comparison CSV."""

from __future__ import annotations

import csv
import pathlib
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from vectordb_bench import config  # noqa: E402

BASE = pathlib.Path(config.RESULTS_LOCAL_DIR)
CK_DIR = BASE / "ck_experiments"
MS_DIR = BASE / "ms_experiments"

GROUP_COLS = ["experiment", "scale", "M", "ef_c", "text_query_type", "text_mode"]
NUM_COLS = [
    "qps", "latency_avg_ms", "latency_p95_ms", "latency_p99_ms",
    "recall", "errors", "index_build_sec", "index_size_bytes",
    "update_rows_per_sec",
]


def aggregate(raw_path: pathlib.Path, out_path: pathlib.Path):
    rows = list(csv.DictReader(raw_path.open()))
    groups = defaultdict(list)
    for r in rows:
        key = tuple(r.get(k, "") for k in GROUP_COLS)
        groups[key].append(r)
    out_rows = []
    for key, rs in groups.items():
        row = dict(zip(GROUP_COLS, key))
        row["runs"] = len(rs)
        for col in NUM_COLS:
            vals = []
            for r in rs:
                v = r.get(col, "")
                if v in ("", None, "nan"):
                    continue
                try:
                    vals.append(float(v))
                except ValueError:
                    pass
            row[f"{col}_mean"] = f"{statistics.mean(vals):.6f}" if vals else ""
            row[f"{col}_std"] = f"{statistics.stdev(vals):.6f}" if len(vals) > 1 else ("0.000000" if vals else "")
        out_rows.append(row)
    out_rows.sort(key=lambda r: (
        r["experiment"], r["scale"], int(r["M"] or 0), int(r["ef_c"] or 0),
        r["text_query_type"], r.get("text_mode", ""),
    ))
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    return out_rows


def main():
    ck_rows = aggregate(CK_DIR / "raw.csv", CK_DIR / "ck_experiments_mean.csv")
    ms_rows = aggregate(MS_DIR / "raw.csv", MS_DIR / "ms_experiments_mean.csv")

    def base_key(r):
        return (r["experiment"], r["scale"], r["M"], r["ef_c"], r["text_query_type"])

    ck_by_base = defaultdict(list)
    ms_by_base = defaultdict(list)
    for r in ck_rows:
        ck_by_base[base_key(r)].append(r)
    for r in ms_rows:
        ms_by_base[base_key(r)].append(r)

    def f(r, col):
        v = r.get(f"{col}_mean", "")
        return float(v) if v not in ("", None) else None

    comp = []
    for k in sorted(set(ck_by_base) & set(ms_by_base),
                    key=lambda x: (x[0], x[1], int(x[2] or 0), int(x[3] or 0), x[4])):
        for a in ck_by_base[k]:
            for b in ms_by_base[k]:
                row = {
                    "experiment": k[0], "scale": k[1], "M": k[2], "ef_c": k[3],
                    "text_query_type": k[4], "text_mode": a.get("text_mode", ""),
                    "runs_ck": a["runs"], "runs_ms": b["runs"],
                }
                for col in ["qps", "latency_avg_ms", "latency_p95_ms", "latency_p99_ms",
                            "recall", "index_build_sec", "index_size_bytes", "update_rows_per_sec"]:
                    cv, mv = f(a, col), f(b, col)
                    row[f"ck_{col}"] = f"{cv:.4f}" if cv is not None else ""
                    row[f"ms_{col}"] = f"{mv:.4f}" if mv is not None else ""
                    if cv not in (None, 0) and mv is not None:
                        row[f"ms_over_ck_{col}"] = f"{mv / cv:.4f}"
                    else:
                        row[f"ms_over_ck_{col}"] = ""
                comp.append(row)
    out = BASE / "ck_vs_ms_comparison.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comp[0].keys()))
        w.writeheader()
        w.writerows(comp)
    print(f"wrote {CK_DIR / 'ck_experiments_mean.csv'} ({len(ck_rows)} rows)")
    print(f"wrote {MS_DIR / 'ms_experiments_mean.csv'} ({len(ms_rows)} rows)")
    print(f"wrote {out} ({len(comp)} rows)")

if __name__ == "__main__":
    main()
