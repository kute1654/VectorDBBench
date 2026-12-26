#!/usr/bin/env python3
"""Filtered vector retrieval: CK/MS/MyScaleDB same-fetch postfilter comparison + MS/MSDB in-traversal filter.

Strategies:
  - prefilter (CK only): vector_search_filter_strategy='prefilter' (filter first, exact brute force)
  - in_traversal_filter (MS/MSDB only): PREWHERE labels='...' -> row bitmap passed into HNSW traversal
  - postfilter with fetch values (all engines):
      CK: vector_search_filter_strategy='postfilter', vector_search_index_fetch_multiplier=fetch,
          max_limit_for_vector_search_queries >= k*fetch
      MS/MSDB: subquery inner LIMIT k*fetch (unfiltered ANN), outer WHERE labels='...', ORDER BY d LIMIT k
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import pathlib
import sys
from collections import defaultdict

import clickhouse_connect
import polars as pl
import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

import ck_experiment_suite as suite  # noqa: E402
import ms_experiment_suite as ms_suite  # noqa: E402
import msdb_experiment_suite as msdb_suite  # noqa: E402
from vectordb_bench import config  # noqa: E402
from vectordb_bench.backend.filter import LabelFilter  # noqa: E402

CK_PORT = 8123
MS_PORT = ms_suite.MS_PORT
MSDB_PORT = msdb_suite.MSDB_PORT
OUT_DIR = pathlib.Path(os.environ.get("FILTER_OUT_DIR", pathlib.Path(config.RESULTS_LOCAL_DIR) / "filter_strategy_experiments"))
RAW_CSV = OUT_DIR / "raw.csv"
SUMMARY_CSV = OUT_DIR / "summary.csv"

RAW_FIELDS = [
    "engine", "scale", "filter_ratio", "filter_label", "strategy", "fetch",
    "concurrency", "run", "duration_s", "qps",
    "latency_avg_ms", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
    "recall", "errors", "rows_returned_avg", "underfill_rate",
    "load_sec", "index_build_sec", "index_size_bytes", "notes",
]


def append_raw(row: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not RAW_CSV.exists()
    with RAW_CSV.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RAW_FIELDS)
        if new_file:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in RAW_FIELDS})


RECALL_CTX: dict = {}


def _recall_worker(args):
    _widx, indices = args
    cfg = RECALL_CTX
    client = clickhouse_connect.get_client(
        host="127.0.0.1", port=cfg["port"], username="default", password="",
        database="default", send_receive_timeout=600,
    )
    sum_recall = 0.0
    count = 0
    errors = 0
    sum_returned = 0
    underfill = 0
    try:
        for qi in indices:
            target = cfg["gt"][qi][:cfg["k"]]
            if not target:
                continue
            try:
                rows = client.query(cfg["sqls"][qi], settings=cfg["settings"]).result_rows
                got = [int(r[0]) for r in rows[:cfg["k"]]]
            except Exception:
                got = []
                errors += 1
            sum_recall += len(set(got) & set(target)) / len(target)
            sum_returned += len(got)
            if len(got) < len(target):
                underfill += 1
            count += 1
    finally:
        try:
            client.close()
        except Exception:
            pass
    return sum_recall, count, errors, sum_returned, underfill


def recall_stats_parallel(sqls, gt, indices, settings, port, k=10, workers=16):
    global RECALL_CTX
    if not indices:
        return 0.0, 0, 0.0, 0.0
    RECALL_CTX = {"sqls": sqls, "gt": gt, "settings": settings, "port": port, "k": k}
    n_workers = min(workers, len(indices))
    buckets = [[] for _ in range(n_workers)]
    for j, qi in enumerate(indices):
        buckets[j % n_workers].append(qi)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        parts = pool.map(_recall_worker, list(enumerate(buckets)))
    sum_recall = sum(p[0] for p in parts)
    count = sum(p[1] for p in parts)
    errors = sum(p[2] for p in parts)
    sum_returned = sum(p[3] for p in parts)
    underfill = sum(p[4] for p in parts)
    recall = sum_recall / count if count else 0.0
    returned = sum_returned / count if count else 0.0
    underfill_rate = underfill / count if count else 0.0
    return recall, errors, returned, underfill_rate


def connect_engine(engine: str):
    if engine == "ck":
        return suite.connect(port=CK_PORT), CK_PORT
    if engine == "ms":
        return ms_suite.connect(), MS_PORT
    if engine == "msdb":
        return msdb_suite.connect(), MSDB_PORT
    raise ValueError(engine)


def load_table(conn, engine: str, table: str, scale: str, batch_size: int):
    if engine == "ck":
        load_sec, rows, labels, _ids = suite.load_cohere_table(conn, table, scale, batch_size=batch_size)
        return load_sec, rows
    if engine == "ms":
        load_sec, rows, labels = ms_suite.load_cohere_table_ms(conn, table, scale, batch_size=batch_size)
        return load_sec, rows
    load_sec, rows, labels = msdb_suite.load_cohere_table_ms(conn, table, scale, batch_size=batch_size)
    return load_sec, rows


def add_index(conn, engine: str, table: str, dim: int, m: int, ef_c: int) -> float:
    idx_name = "vec_idx"
    if engine == "ck":
        return suite.add_vector_index(conn, table, idx_name, dim, "cosineDistance", m, ef_c)
    if engine == "ms":
        return ms_suite.add_vector_index_ms(conn, table, idx_name, dim, m, ef_c)
    return msdb_suite.add_vector_index_ms(conn, table, idx_name, dim, m, ef_c)


def index_size(conn, engine: str, table: str) -> int:
    idx_name = "vec_idx"
    if engine == "ck":
        return suite.index_size_bytes(conn, table, idx_name)
    if engine == "ms":
        return ms_suite.index_size_ms(conn, table, idx_name)
    return msdb_suite.index_size_ms(conn, table, idx_name)


def build_modes(engine: str, table: str, label: str, lit_vecs: list[str], k: int, ef_search: int, fetch_list: list[int]):
    modes = []
    if engine == "ck":
        where_sqls = [
            f"SELECT id FROM default.{table} WHERE labels='{label}' "
            f"ORDER BY cosineDistance(embedding,{lit}) LIMIT {k}"
            for lit in lit_vecs
        ]
        base = {
            "hnsw_candidate_list_size_for_search": ef_search,
            "vector_search_with_rescoring": 0,
        }
        modes.append({
            "strategy": "prefilter", "fetch": "",
            "sqls": where_sqls,
            "settings": dict(base, vector_search_filter_strategy="prefilter"),
        })
        for fetch in fetch_list:
            settings = dict(
                base,
                vector_search_filter_strategy="postfilter",
                vector_search_index_fetch_multiplier=float(fetch),
                max_limit_for_vector_search_queries=max(1000, k * fetch),
            )
            modes.append({
                "strategy": "postfilter", "fetch": str(fetch),
                "sqls": where_sqls,
                "settings": settings,
            })
        return modes

    dist_exprs = [f"distance('ef_s={ef_search}')(embedding,{lit})" for lit in lit_vecs]
    pre_sqls = [
        f"SELECT id FROM default.{table} PREWHERE labels='{label}' "
        f"ORDER BY {dist} ASC LIMIT {k}"
        for dist in dist_exprs
    ]
    modes.append({
        "strategy": "in_traversal_filter", "fetch": "",
        "sqls": pre_sqls, "settings": {},
    })

    def post_sqls(inner_limit: int):
        return [
            f"SELECT id FROM ("
            f"SELECT id, labels, {dist} AS d FROM default.{table} ORDER BY d ASC LIMIT {inner_limit}"
            f") WHERE labels='{label}' ORDER BY d ASC LIMIT {k}"
            for dist in dist_exprs
        ]

    for fetch in fetch_list:
        modes.append({
            "strategy": "postfilter", "fetch": str(fetch),
            "sqls": post_sqls(k * fetch), "settings": {},
        })
    return modes


def run_engine_scale(engine: str, scale: str, args, conn, port: int) -> None:
    ds_dir = suite.cohere_dir(scale)
    labels_df = pl.read_parquet(ds_dir / "scalar_labels.parquet").sort("id")
    rows_n = int(labels_df.shape[0])
    table = f"vdb_fs2_{engine}_{scale}"
    suite.log(f"[{engine}] loading Cohere {scale} ({table}, rows={rows_n})")
    load_sec, rows = load_table(conn, engine, table, scale, args.load_batch_size)
    suite.log(f"[{engine}] loaded {rows} rows in {load_sec:.2f}s")
    idx_sec = add_index(conn, engine, table, args.dim, args.m, args.ef_c)
    idx_bytes = index_size(conn, engine, table)
    suite.log(f"[{engine}] index built in {idx_sec:.2f}s, size={idx_bytes}")

    test_df = pl.read_parquet(ds_dir / "test.parquet")
    test_ids = [int(x) for x in test_df["id"].to_list()]
    test_vecs = test_df["emb"].to_list()
    lit_vecs = [suite.cast_vector_literal(v) for v in test_vecs]
    ratios = [float(x) for x in args.filter_ratios.split(",") if x.strip()]
    fetch_list = [int(x) for x in args.fetch_list.split(",") if x.strip()]
    concurrency, duration, repeats = args.concurrency, args.duration, args.repeats
    k = args.k
    ef_search = args.ef_search
    n_q = len(test_vecs)
    chunk_size = max(1, n_q // repeats)

    cached_gt = None
    for ratio in ratios:
        lf = LabelFilter(label_percentage=ratio)
        label = lf.label_value
        gt_path = ds_dir / lf.groundtruth_file
        if not gt_path.exists():
            from fair_data import files, fingerprint, oracle, read
            if k > 100:
                raise ValueError("local oracle supports k <= 100")
            if cached_gt is None:
                cached_gt = oracle(pathlib.Path(config.RESULTS_LOCAL_DIR) / "fair_cache", scale,
                                   fingerprint(files(scale)), *read(scale))
            gt = cached_gt[label][:, :k].tolist()
        else:
            gt = suite.read_gt_arrays(gt_path, test_ids, k)
        modes = build_modes(engine, table, label, lit_vecs, k, ef_search, fetch_list)
        for mode in modes:
            strategy = mode["strategy"]
            fetch = mode["fetch"]
            sqls = mode["sqls"]
            settings = mode["settings"]
            for qi in range(min(5, len(sqls))):
                conn.query(sqls[qi], settings=settings)
            for run in range(1, repeats + 1):
                res = suite.concurrent_query_bench(sqls, settings, concurrency, duration, port=port)
                start = (run - 1) * chunk_size
                end = n_q if run == repeats else min(n_q, start + chunk_size)
                rec, rec_err, rows_ret, underfill = recall_stats_parallel(
                    sqls, gt, list(range(start, end)), settings,
                    port=port, k=k, workers=concurrency,
                )
                row = {
                    "engine": engine, "scale": scale,
                    "filter_ratio": f"{ratio:g}", "filter_label": label,
                    "strategy": strategy, "fetch": fetch,
                    "concurrency": concurrency, "run": run, "duration_s": duration,
                    "qps": f"{res['qps']:.4f}",
                    "latency_avg_ms": f"{res['latency_avg_ms']:.4f}",
                    "latency_p50_ms": f"{res['latency_p50_ms']:.4f}",
                    "latency_p95_ms": f"{res['latency_p95_ms']:.4f}",
                    "latency_p99_ms": f"{res['latency_p99_ms']:.4f}",
                    "recall": f"{rec:.6f}",
                    "errors": res["errors"] + rec_err,
                    "rows_returned_avg": f"{rows_ret:.4f}",
                    "underfill_rate": f"{underfill:.6f}",
                    "load_sec": f"{load_sec:.4f}",
                    "index_build_sec": f"{idx_sec:.4f}",
                    "index_size_bytes": idx_bytes,
                    "notes": (
                        f"engine={engine}; strategy={strategy}; fetch={fetch or '-'}; "
                        f"cast literal; recall vs filtered GT top{k}"
                    ),
                }
                append_raw(row)
                suite.log(
                    f"[{engine}] {scale} ratio={ratio:g} strategy={strategy} fetch={fetch or '-'} "
                    f"run={run}/{repeats}: QPS={res['qps']:.1f} "
                    f"p99={res['latency_p99_ms']:.2f}ms recall={rec:.4f} "
                    f"rows={rows_ret:.2f} underfill={underfill:.2f} "
                    f"err={res['errors'] + rec_err}"
                )

    suite.drop_table(conn, table)
    suite.log(f"[{engine}] dropped table {table}")


def build_summary() -> None:
    if not RAW_CSV.exists():
        return
    rows = list(csv.DictReader(RAW_CSV.open()))
    if not rows:
        return
    group_keys = ["engine", "scale", "filter_ratio", "strategy", "fetch"]
    numeric = [
        "qps", "latency_avg_ms", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
        "recall", "errors", "rows_returned_avg", "underfill_rate",
        "load_sec", "index_build_sec", "index_size_bytes",
    ]
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(k, "") for k in group_keys)].append(r)
    out_rows = []
    for key, grp in groups.items():
        out = dict(zip(group_keys, key))
        out["runs"] = len(grp)
        for col in numeric:
            vals = []
            for r in grp:
                v = r.get(col, "")
                if v in ("", None, "nan"):
                    continue
                try:
                    vals.append(float(v))
                except ValueError:
                    pass
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                out[f"{col}_mean"] = float(arr.mean())
                out[f"{col}_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            else:
                out[f"{col}_mean"] = ""
                out[f"{col}_std"] = ""
        out_rows.append(out)
    out_rows.sort(key=lambda r: (
        r["engine"], r["scale"], float(r["filter_ratio"] or 0),
        r["strategy"], int(r["fetch"] or 0),
    ))
    with SUMMARY_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    suite.log(f"wrote summary {SUMMARY_CSV} ({len(out_rows)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True, choices=["ck", "ms", "msdb"])
    parser.add_argument("--scales", default="100k,1m")
    parser.add_argument("--filter-ratios", default="0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.2,0.5")
    parser.add_argument("--fetch-list", default="1,10,100,1000")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--ef-search", type=int, default=100)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--ef-c", type=int, default=100)
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--load-batch-size", type=int, default=10000)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suite.log(f"filter strategy suite engine={args.engine} fetch={args.fetch_list} output={OUT_DIR}")
    conn, port = connect_engine(args.engine)
    try:
        for scale in [s.strip() for s in args.scales.split(",") if s.strip()]:
            run_engine_scale(args.engine, scale, args, conn, port)
    finally:
        conn.close()
        build_summary()
        suite.log(f"raw={RAW_CSV} summary={SUMMARY_CSV}")


if __name__ == "__main__":
    main()
