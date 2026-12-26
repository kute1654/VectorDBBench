#!/usr/bin/env python3
"""Combine external DB results with CK/MS/MSDB M=16 ef_c=100 baseline results."""

from __future__ import annotations

import csv
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from vectordb_bench import config  # noqa: E402

BASE = pathlib.Path(config.RESULTS_LOCAL_DIR)
EXT_DIR = BASE / "external_db_experiments"
OUT = EXT_DIR / "external_db_comparison.csv"


def mean_raw_load(raw_path: pathlib.Path, scale: str, m: str, ef_c: str):
    rows = [
        r for r in csv.DictReader(raw_path.open())
        if r.get("experiment") == "1_unfiltered_vector" and r.get("scale") == scale
        and r.get("M") == m and r.get("ef_c") == ef_c
    ]
    vals = [float(r["load_sec"]) for r in rows if r.get("load_sec")]
    return statistics.mean(vals) if vals else None


def main() -> None:
    rows = []
    # CK/MS/MSDB baseline from exp1 M=16 ef_c=100
    for eng, sub in [("ck", "ck_experiments"), ("ms", "ms_experiments"), ("msdb", "msdb_experiments")]:
        d = BASE / sub
        raw_path = d / "raw.csv"
        for r in csv.DictReader((d / f"{sub}_mean.csv").open()):
            if r["experiment"] != "1_unfiltered_vector" or r["M"] != "16" or r["ef_c"] != "100":
                continue
            load_sec = mean_raw_load(raw_path, r["scale"], "16", "100")
            rows.append({
                "engine": eng, "scale": r["scale"], "dataset": "Cohere",
                "M": 16, "ef_c": 100, "ef_search": 100,
                "qps": r["qps_mean"], "recall": r["recall_mean"],
                "latency_p99_ms": r["latency_p99_ms_mean"],
                "index_build_sec": r["index_build_sec_mean"],
                "load_sec": f"{load_sec:.4f}" if load_sec is not None else "",
            })

    # External DBs
    for r in csv.DictReader((EXT_DIR / "summary.csv").open()):
        if r.get("M") != "16" or r.get("ef_c") != "100":
            continue
        rows.append({
            "engine": r["engine"], "scale": r["scale"], "dataset": r.get("dataset", "Cohere"),
            "M": 16, "ef_c": 100, "ef_search": 100,
            "qps": r["qps_mean"], "recall": r["recall_mean"],
            "latency_p99_ms": r["latency_p99_ms_mean"],
            "index_build_sec": r["index_build_sec_mean"],
            "load_sec": r.get("load_sec_mean", ""),
        })

    order = {"ck": 0, "ms": 1, "msdb": 2, "qdrant": 3, "pgvecto_rs": 4, "pgvector": 5, "milvus_lite": 6}
    rows.sort(key=lambda r: (r["scale"], order.get(r["engine"], 99)))
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
