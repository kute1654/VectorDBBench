#!/usr/bin/env python3
"""MyScaleDB experiment suite (same matrix as ck/ms suites).

Uses VectorDBBench datasets/metrics and MyScale-specific SQL:
  - cast(...) vector literal with distance('ef_s=...') ascending
  - HNSWFLAT vector index with m/ef_c parameters, waiting on system.vector_indices status
  - PREWHERE label filter
  - DELETE+reinsert churn for update workloads
  - Tantivy FTS TextSearch (single/AND/OR/phrase) for text retrieval
"""

from __future__ import annotations

import argparse
import csv
import os
import pathlib
import sys
import threading
import time
from collections import defaultdict

import numpy as np
import polars as pl
import pyarrow.parquet as pq

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

import ck_experiment_suite as suite  # noqa: E402
from vectordb_bench import config  # noqa: E402
from vectordb_bench.backend.filter import LabelFilter  # noqa: E402

MSDB_PORT = int(os.getenv("FAIR_MSDB_PORT","8224"))
MSDB_RESULTS_DIR = pathlib.Path(os.environ.get("MSDB_RESULTS_DIR", pathlib.Path(config.RESULTS_LOCAL_DIR) / "msdb_experiments"))
suite.RESULTS_DIR = MSDB_RESULTS_DIR
suite.RAW_CSV = MSDB_RESULTS_DIR / "raw.csv"
suite.SUMMARY_CSV = MSDB_RESULTS_DIR / "summary.csv"


def connect():
    return suite.connect(port=MSDB_PORT)


def drop_vector_index_ms(conn, table: str, idx_name: str) -> None:
    rows = conn.query(
        "SELECT count() FROM system.vector_indices "
        "WHERE database='default' AND table=%(t)s AND name=%(n)s",
        parameters={"t": table, "n": idx_name},
    ).result_rows
    if rows and int(rows[0][0] or 0) > 0:
        conn.command(f"ALTER TABLE default.{table} DROP VECTOR INDEX {idx_name}")


def wait_vector_index_built(conn, table: str, idx_name: str, timeout: float = 7200.0) -> None:
    deadline = time.time() + timeout
    while True:
        rows = conn.query(
            "SELECT status, total_parts, parts_with_vector_index, latest_fail_reason "
            "FROM system.vector_indices "
            "WHERE database='default' AND table=%(t)s AND name=%(n)s",
            parameters={"t": table, "n": idx_name},
        ).result_rows
        if rows:
            status, total_parts, built_parts, reason = rows[0]
            if status == "Built":
                return
            if status == "Error":
                raise RuntimeError(
                    f"MSDB vector index {idx_name} on {table} failed: "
                    f"{built_parts}/{total_parts} parts, reason={reason}"
                )
        if time.time() > deadline:
            raise TimeoutError(f"MSDB vector index {idx_name} on {table} not built within {timeout:.0f}s")
        time.sleep(0.5)


def add_vector_index_ms(conn, table: str, idx_name: str, dim: int, M: int, ef_c: int) -> float:
    t0 = time.perf_counter()
    conn.command(
        f"ALTER TABLE default.{table} ADD VECTOR INDEX {idx_name} embedding "
        f"TYPE HNSWFLAT('metric_type=Cosine','m={M}','ef_c={ef_c}')"
    )
    wait_vector_index_built(conn, table, idx_name)
    return time.perf_counter() - t0


def index_size_ms(conn, table: str, idx_name: str) -> int:
    rows = conn.query(
        "SELECT coalesce(sum(disk_usage_bytes),0) FROM system.vector_index_segments "
        "WHERE database='default' AND table=%(t)s AND name=%(n)s",
        parameters={"t": table, "n": idx_name},
    ).result_rows
    return int(rows[0][0]) if rows and rows[0][0] is not None else 0


def load_cohere_table_ms(conn, table: str, scale: str, batch_size: int = 10000) -> tuple[float, int, list[str]]:
    ds_dir = suite.cohere_dir(scale)
    labels_df = pl.read_parquet(ds_dir / "scalar_labels.parquet")
    labels_sorted = labels_df.sort("id")["labels"].to_list()
    suite.drop_table(conn, table)
    conn.command(
        f"CREATE TABLE default.{table} ("
        "id UInt32, "
        "embedding Array(Float32), "
        "labels LowCardinality(String), "
        "CONSTRAINT same_length CHECK length(embedding)=768"
        ") ENGINE=MergeTree ORDER BY id"
    )
    t0 = time.perf_counter()
    rows_loaded = 0
    parquet_file = pq.ParquetFile(ds_dir / "train.parquet", memory_map=True, pre_buffer=False)
    for batch in parquet_file.iter_batches(batch_size=batch_size, columns=["id", "emb"]):
        ids = [int(x) for x in batch.column(0).to_pylist()]
        embs = batch.column(1).to_pylist()
        labels = [labels_sorted[i] for i in ids]
        conn.insert(
            table=table,
            data=[ids, embs, labels],
            column_names=["id", "embedding", "labels"],
            column_oriented=True,
        )
        rows_loaded += len(ids)
    conn.command(f"OPTIMIZE TABLE default.{table} FINAL")
    load_sec = time.perf_counter() - t0
    return load_sec, rows_loaded, labels_sorted


def load_text_table_ms(conn, table: str, docs: list[tuple[int, str]], batch_size: int = 20000) -> tuple[float, float]:
    suite.drop_table(conn, table)
    conn.command(f"CREATE TABLE default.{table} (doc_id UInt32, text String) ENGINE=MergeTree ORDER BY doc_id")
    t0 = time.perf_counter()
    for start in range(0, len(docs), batch_size):
        chunk = docs[start:start + batch_size]
        conn.insert(
            table=table,
            data=[[int(r[0]) for r in chunk], [r[1] for r in chunk]],
            column_names=["doc_id", "text"],
            column_oriented=True,
        )
    t_load = time.perf_counter() - t0
    conn.command(f"OPTIMIZE TABLE default.{table} FINAL")
    t1 = time.perf_counter()
    conn.command(
        f"ALTER TABLE default.{table} ADD INDEX fts_idx (text) "
        "TYPE fts('{\"text\":{\"tokenizer\":{\"type\":\"default\"}}}') GRANULARITY 1"
    )
    conn.command(f"ALTER TABLE default.{table} MATERIALIZE INDEX fts_idx")
    # FTS materialization is asynchronous; poll TextSearch until ready.
    probe = f"SELECT doc_id, TextSearch(text,'a') AS s FROM default.{table} ORDER BY s DESC LIMIT 1"
    deadline = time.time() + 600
    while True:
        try:
            conn.query(probe)
            break
        except Exception:
            if time.time() > deadline:
                raise
            time.sleep(0.5)
    t_idx = time.perf_counter() - t1
    return t_load, t_idx


def run_vector_experiments(args) -> None:
    global WORKER_CTX  # noqa: F824
    scales = [s.strip() for s in args.scales.split(",") if s.strip()]
    params = []
    for item in args.m_ef_list.split(","):
        m_s, ef_s = item.strip().split(":")
        params.append((int(m_s), int(ef_s)))
    experiments = {int(x) for x in args.experiments.split(",") if x.strip()}
    exps = experiments & {1, 3, 4, 5}
    if not exps:
        return
    conn = connect()
    dim, k = 768, args.k
    concurrency, duration, repeats = args.concurrency, args.duration, args.repeats
    filter_label = LabelFilter(label_percentage=args.filter_percentage).label_value
    filter_gt_name = LabelFilter(label_percentage=args.filter_percentage).groundtruth_file
    ef_search = args.ef_search

    for scale in scales:
        table = f"vdb_msdb_vec_{scale}"
        suite.log(f"=== MSDB loading Cohere {scale} ({table}) ===")
        load_sec, rows, labels = load_cohere_table_ms(conn, table, scale, batch_size=args.load_batch_size)
        suite.log(f"MSDB loaded {rows} rows in {load_sec:.2f}s")
        ds_dir = suite.cohere_dir(scale)
        test_df = pl.read_parquet(ds_dir / "test.parquet")
        test_ids = [int(x) for x in test_df["id"].to_list()]
        test_vecs = test_df["emb"].to_list()
        gt_unfiltered = suite.read_gt_arrays(ds_dir / "neighbors.parquet", test_ids, 100)
        gt_filtered = suite.read_gt_arrays(ds_dir / filter_gt_name, test_ids, 100)
        sqls_unfiltered = []
        sqls_filtered = []
        for vec in test_vecs:
            lit = suite.cast_vector_literal(vec)
            dist = f"distance('ef_s={ef_search}')(embedding,{lit})"
            sqls_unfiltered.append(
                f"SELECT id FROM default.{table} ORDER BY {dist} ASC LIMIT {k}"
            )
            sqls_filtered.append(
                f"SELECT id FROM default.{table} PREWHERE labels='{filter_label}' "
                f"ORDER BY {dist} ASC LIMIT {k}"
            )
        settings = {}
        # update pool excluding GT top-k
        protected = set()
        for g in gt_unfiltered:
            protected.update(g[:k])
        for g in gt_filtered:
            protected.update(g[:k])
        update_batch = args.update_batch_100k if scale.endswith("100k") else args.update_batch_1m
        target_pool = max(update_batch * 2, 4000 if scale.endswith("100k") else 8000)
        update_ids = []
        for rid in range(rows - 1, -1, -1):
            if rid not in protected:
                update_ids.append(rid)
                if len(update_ids) >= target_pool:
                    break
        suite.log(f"MSDB preparing {len(update_ids)} update rows")
        update_pool = suite.gather_update_rows(ds_dir, labels, update_ids)
        idx_name = "vec_idx"

        for M, ef_c in params:
            suite.log(f"=== MSDB scale={scale} M={M} ef_c={ef_c} ===")
            drop_vector_index_ms(conn, table, idx_name)
            idx_sec = add_vector_index_ms(conn, table, idx_name, dim, M, ef_c)
            idx_bytes = index_size_ms(conn, table, idx_name)
            suite.log(f"MSDB index built in {idx_sec:.2f}s, size={idx_bytes}")
            for qi in range(min(5, len(sqls_unfiltered))):
                conn.query(sqls_unfiltered[qi], settings=settings)
                conn.query(sqls_filtered[qi], settings=settings)

            for exp in (1, 3):
                if exp not in exps:
                    continue
                is_filtered = exp == 3
                sqls = sqls_filtered if is_filtered else sqls_unfiltered
                gt = gt_filtered if is_filtered else gt_unfiltered
                exp_name = "3_filtered_vector" if is_filtered else "1_unfiltered_vector"
                n_q = len(sqls)
                chunk_size = max(1, n_q // repeats)
                for run in range(1, repeats + 1):
                    res = suite.concurrent_query_bench(sqls, settings, concurrency, duration, port=MSDB_PORT)
                    start = (run - 1) * chunk_size
                    end = n_q if run == repeats else min(n_q, start + chunk_size)
                    rec = suite.recall_on_chunk(conn, sqls, gt, list(range(start, end)), settings, k=k)
                    row = {
                        "experiment": exp_name, "dataset": "Cohere", "scale": scale,
                        "dim": dim, "metric": "cosine", "M": M, "ef_c": ef_c,
                        "ef_search": ef_search, "concurrency": concurrency,
                        "filter_label": filter_label if is_filtered else "",
                        "filter_strategy": "PREWHERE" if is_filtered else "",
                        "run": run, "duration_s": duration,
                        "qps": f"{res['qps']:.4f}",
                        "latency_avg_ms": f"{res['latency_avg_ms']:.4f}",
                        "latency_p50_ms": f"{res['latency_p50_ms']:.4f}",
                        "latency_p95_ms": f"{res['latency_p95_ms']:.4f}",
                        "latency_p99_ms": f"{res['latency_p99_ms']:.4f}",
                        "recall": f"{rec:.6f}", "errors": res["errors"], "rows": rows,
                        "load_sec": f"{load_sec:.4f}", "index_build_sec": f"{idx_sec:.4f}",
                        "index_size_bytes": idx_bytes,
                        "notes": "cast literal; recall chunk %d/%d" % (run, repeats),
                    }
                    suite.append_raw(row)
                    suite.log(f"{exp_name} scale={scale} M={M} ef_c={ef_c} run={run}/{repeats}: "
                              f"QPS={res['qps']:.1f} p99={res['latency_p99_ms']:.2f}ms "
                              f"recall={rec:.4f} err={res['errors']}")

            for exp in (4, 5):
                if exp not in exps:
                    continue
                is_filtered = exp == 5
                sqls = sqls_filtered if is_filtered else sqls_unfiltered
                gt = gt_filtered if is_filtered else gt_unfiltered
                exp_name = "5_update_filtered_vector" if is_filtered else "4_update_vector"
                n_q = len(sqls)
                chunk_size = max(1, n_q // repeats)
                for run in range(1, repeats + 1):
                    suite.WORKER_CTX = {
                        "sqls": sqls, "settings": settings, "duration": duration, "port": MSDB_PORT,
                    }
                    ctx = suite.mp.get_context("fork")
                    start_evt = ctx.Event()
                    ready_q = ctx.Queue()
                    procs, conns = [], []
                    for i in range(concurrency):
                        parent, child = ctx.Pipe(duplex=False)
                        p = ctx.Process(target=suite._query_worker, args=(i, ready_q, start_evt, child))
                        p.start(); procs.append(p); conns.append(parent)
                    for _ in range(concurrency):
                        ready_q.get(timeout=120)
                    start_evt.set()
                    rows_upd, upd_err, upd_elapsed = suite.run_update_writer(
                        conn, table, update_pool, update_batch, args.update_interval, duration
                    )
                    results = [c.recv() for c in conns]
                    for p in procs:
                        p.join(timeout=30)
                    total = sum(r[1] for r in results)
                    errors = sum(r[2] for r in results)
                    lats, starts, ends = [], [], []
                    for _idx, _cnt, _err, lat, st, en in results:
                        lats.extend(lat); starts.append(st); ends.append(en)
                    elapsed = max(ends) - min(starts) if ends else duration
                    if lats:
                        arr = np.asarray(lats, dtype=np.float64)
                        avg = float(arr.mean() * 1000)
                        p50 = float(np.percentile(arr, 50) * 1000)
                        p95 = float(np.percentile(arr, 95) * 1000)
                        p99 = float(np.percentile(arr, 99) * 1000)
                    else:
                        avg = p50 = p95 = p99 = float("nan")
                    qps = total / elapsed if elapsed > 0 else 0.0
                    start_q = (run - 1) * chunk_size
                    end_q = n_q if run == repeats else min(n_q, start_q + chunk_size)
                    rec = suite.recall_on_chunk(conn, sqls, gt, list(range(start_q, end_q)), settings, k=k)
                    row = {
                        "experiment": exp_name, "dataset": "Cohere", "scale": scale,
                        "dim": dim, "metric": "cosine", "M": M, "ef_c": ef_c,
                        "ef_search": ef_search, "concurrency": concurrency,
                        "filter_label": filter_label if is_filtered else "",
                        "filter_strategy": "PREWHERE" if is_filtered else "",
                        "write_mode": "delete+reinsert_same_vector",
                        "write_batch": update_batch, "write_interval_s": args.update_interval,
                        "run": run, "duration_s": duration,
                        "qps": f"{qps:.4f}",
                        "latency_avg_ms": f"{avg:.4f}",
                        "latency_p50_ms": f"{p50:.4f}",
                        "latency_p95_ms": f"{p95:.4f}",
                        "latency_p99_ms": f"{p99:.4f}",
                        "recall": f"{rec:.6f}", "errors": errors + upd_err, "rows": rows,
                        "load_sec": f"{load_sec:.4f}", "index_build_sec": f"{idx_sec:.4f}",
                        "index_size_bytes": idx_bytes,
                        "update_rows_total": rows_upd,
                        "update_rows_per_sec": f"{(rows_upd / upd_elapsed) if upd_elapsed > 0 else 0:.4f}",
                        "notes": "cast literal; recall chunk %d/%d" % (run, repeats),
                    }
                    suite.append_raw(row)
                    suite.log(f"{exp_name} scale={scale} M={M} ef_c={ef_c} run={run}/{repeats}: "
                              f"QPS={qps:.1f} p99={p99:.2f}ms recall={rec:.4f} upd={rows_upd} err={errors+upd_err}")

            drop_vector_index_ms(conn, table, idx_name)
            suite.log(f"MSDB optimizing {table} after update churn")
            conn.command(f"OPTIMIZE TABLE default.{table} FINAL")
            parts = conn.query(
                "SELECT count() FROM system.parts WHERE database='default' AND table=%(t)s AND active",
                parameters={"t": table},
            ).result_rows[0][0]
            suite.log(f"MSDB table {table} active parts after optimize: {parts}")
        suite.drop_table(conn, table)
        suite.build_summary()
    conn.close()


def run_text_experiment(args) -> None:
    experiments = {int(x) for x in args.experiments.split(",") if x.strip()}
    if 2 not in experiments:
        return
    scales = [s.strip() for s in args.scales.split(",") if s.strip()]
    max_docs = max(suite.TEXT_SIZES[s] for s in scales)
    docs, queries = suite.extract_msmarco(max_docs)
    vocab = set()
    for _pid, text in docs[:min(len(docs), 100_000)]:
        vocab.update(suite.tokenize(text))
    usable = []
    for qid, toks in queries:
        if toks[0] in vocab and toks[1] in vocab:
            usable.append((qid, toks))
        if len(usable) >= 1000:
            break
    suite.log(f"MSDB usable dev queries: {len(usable)}")
    conn = connect()
    concurrency, duration, repeats = args.concurrency, args.duration, args.repeats
    query_types = ["single", "and", "or", "phrase"]
    for scale in scales:
        n_docs = suite.TEXT_SIZES[scale]
        table = getattr(args, "text_table", None) or f"vdb_msdb_text_{scale}"
        suite.log(f"=== MSDB loading MS MARCO {scale} ({table}) ===")
        t_load, t_idx = load_text_table_ms(conn, table, docs[:n_docs], batch_size=args.load_batch_size)
        suite.log(f"MSDB loaded {n_docs} docs in {t_load:.2f}s, FTS index ready in {t_idx:.2f}s")
        gt_t0 = time.perf_counter()
        gt_by_type = suite.build_text_bm25_gt(docs, n_docs, usable, scale, k=10)
        suite.log(f"MSDB BM25 text GT ready for {scale} in {time.perf_counter() - gt_t0:.2f}s")
        sqls_by_type: dict[str, list[str]] = {qt: [] for qt in query_types}
        for _qid, toks in usable:
            t1, t2 = toks[0], toks[1]
            t1e = t1.replace("'", "\\'")
            t2e = t2.replace("'", "\\'")
            sqls_by_type["single"].append(
                f"SELECT doc_id, TextSearch(text,'{t1e}') AS s FROM default.{table} ORDER BY s DESC LIMIT 10"
            )
            sqls_by_type["and"].append(
                f"SELECT doc_id, TextSearch('operator=AND')(text,'{t1e} {t2e}') AS s "
                f"FROM default.{table} ORDER BY s DESC LIMIT 10"
            )
            sqls_by_type["or"].append(
                f"SELECT doc_id, TextSearch('operator=OR')(text,'{t1e} {t2e}') AS s "
                f"FROM default.{table} ORDER BY s DESC LIMIT 10"
            )
            sqls_by_type["phrase"].append(
                f"SELECT doc_id, TextSearch(text,'\"{t1e} {t2e}\"') AS s "
                f"FROM default.{table} ORDER BY s DESC LIMIT 10"
            )
        settings = {}
        for qt in query_types:
            sqls = sqls_by_type[qt]
            n_q = len(sqls)
            chunk_size = max(1, n_q // repeats)
            for qi in range(min(5, len(sqls))):
                conn.query(sqls[qi], settings=settings)
            for run in range(1, repeats + 1):
                res = suite.concurrent_query_bench(sqls, settings, concurrency, duration, port=MSDB_PORT)
                start = (run - 1) * chunk_size
                end = n_q if run == repeats else min(n_q, start + chunk_size)
                rec, rec_err = suite.recall_on_chunk_parallel(
                    sqls, gt_by_type[qt], list(range(start, end)), settings,
                    port=MSDB_PORT, k=10, workers=concurrency,
                )
                row = {
                    "experiment": "2_text_retrieval", "dataset": "MS MARCO passage",
                    "scale": scale, "dim": "", "metric": "", "M": "", "ef_c": "", "ef_search": "",
                    "concurrency": concurrency, "text_query_type": qt, "run": run,
                    "duration_s": duration,
                    "qps": f"{res['qps']:.4f}",
                    "latency_avg_ms": f"{res['latency_avg_ms']:.4f}",
                    "latency_p50_ms": f"{res['latency_p50_ms']:.4f}",
                    "latency_p95_ms": f"{res['latency_p95_ms']:.4f}",
                    "latency_p99_ms": f"{res['latency_p99_ms']:.4f}",
                    "recall": f"{rec:.6f}", "errors": res["errors"] + rec_err, "rows": n_docs,
                    "load_sec": f"{t_load:.4f}", "index_build_sec": f"{t_idx:.4f}",
                    "notes": "MyScaleDB Tantivy FTS BM25 TextSearch; recall chunk %d/%d vs exact BM25 GT; cast N/A" % (run, repeats),
                }
                suite.append_raw(row)
                suite.log(f"2_text_retrieval scale={scale} type={qt} run={run}/{repeats}: "
                          f"QPS={res['qps']:.1f} p99={res['latency_p99_ms']:.2f}ms recall={rec:.4f} err={res['errors'] + rec_err}")
        suite.drop_table(conn, table)
        suite.build_summary()
    conn.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", default="1,2,3")
    parser.add_argument("--scales", default="100k,1m")
    parser.add_argument("--m-ef-list", default="16:100,16:200,32:100,32:200")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--ef-search", type=int, default=100)
    parser.add_argument("--filter-percentage", type=float, default=0.005)
    parser.add_argument("--load-batch-size", type=int, default=10000)
    parser.add_argument("--update-batch-100k", type=int, default=2000)
    parser.add_argument("--update-batch-1m", type=int, default=5000)
    parser.add_argument("--update-interval", type=float, default=1.0)
    parser.add_argument("--only-text", action="store_true")
    args = parser.parse_args()
    if args.only_text:
        args.experiments = "2"
    if {"4", "5"} & {x.strip() for x in args.experiments.split(",")}:
        parser.error("Use fair_suite.py run --experiments 4 5 for VectorDBBench batch inserts")
    if not args.only_text and set(args.scales.split(",")) - {"100k", "1m"}:
        parser.error("Use fair_suite.py for multi-shard vector data or --only-text for full MS MARCO")
    MSDB_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suite.log(f"MSDB output dir: {MSDB_RESULTS_DIR}")
    try:
        if not args.only_text:
            run_vector_experiments(args)
        run_text_experiment(args)
    finally:
        suite.build_summary()
        suite.log(f"MSDB raw={suite.RAW_CSV} summary={suite.SUMMARY_CSV}")


if __name__ == "__main__":
    main()
