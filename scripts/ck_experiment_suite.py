#!/usr/bin/env python3
"""ClickHouse experiment suite built on VectorDBBench datasets and metrics.

Experiments (--experiments):
  1 unfiltered vector search (cast literal)
  2 text retrieval (ClickHouse boolean text-index queries ordered by doc_id; recall vs exact BM25 GT)
  3 filtered vector search (label filter, prefilter strategy)
  4 update-load vector search (concurrent same-vector delete+reinsert churn)
  5 update-load filtered vector search

Each (experiment, dataset/scale, M/ef_c) configuration is measured for
--repeats runs (default 10); raw rows and mean/std summary CSVs are written
under <VectorDBBench results>/ck_experiments/.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import multiprocessing as mp
import os
import pathlib
import random
import re
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from typing import Any

import clickhouse_connect
import numpy as np
import polars as pl
import pyarrow.parquet as pq

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
# benchmark package path for dataset filter/metric helpers if imported as script
_BENCH_DIR = _PROJECT_ROOT / "benchmark"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from vectordb_bench import config  # noqa: E402
from vectordb_bench.backend.filter import LabelFilter  # noqa: E402

TEXT_SIZES = {"100k": 100_000, "1m": 1_000_000, "full": 8_841_823}
RESULTS_DIR = pathlib.Path(config.RESULTS_LOCAL_DIR) / "ck_experiments"
RAW_CSV = RESULTS_DIR / "raw.csv"
SUMMARY_CSV = RESULTS_DIR / "summary.csv"
TEXT_GT_DIR = pathlib.Path(config.RESULTS_LOCAL_DIR) / "text_bm25_gt"

RAW_FIELDS = [
    "experiment",
    "dataset",
    "scale",
    "dim",
    "metric",
    "M",
    "ef_c",
    "ef_search",
    "concurrency",
    "filter_label",
    "filter_strategy",
    "write_mode",
    "write_batch",
    "write_interval_s",
    "text_query_type",
    "text_mode",
    "run",
    "duration_s",
    "qps",
    "latency_avg_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "recall",
    "errors",
    "rows",
    "load_sec",
    "index_build_sec",
    "index_size_bytes",
    "update_rows_total",
    "update_rows_per_sec",
    "notes",
]

WORKER_CTX: dict[str, Any] = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def connect(port: int = 8123, database: str = "default"):
    return clickhouse_connect.get_client(
        host="127.0.0.1",
        port=port,
        username="default",
        password="",
        database=database,
        send_receive_timeout=600,
    )


# ---------------------------------------------------------------------------
# concurrent query workers (fork; inherited globals avoid pickling SQL arrays)
# ---------------------------------------------------------------------------
def _query_worker(idx: int, ready_q, start_evt, result_conn) -> None:
    cfg = WORKER_CTX
    client = clickhouse_connect.get_client(
        host="127.0.0.1",
        port=cfg["port"],
        username="default",
        password="",
        database="default",
        send_receive_timeout=600,
    )
    try:
        client.query("SELECT 1")
        ready_q.put(idx)
        start_evt.wait()
        sqls = cfg["sqls"]
        settings = cfg["settings"]
        n = len(sqls)
        pos = (idx * 997 + 13) % n
        latencies = []
        errors = 0
        started = time.perf_counter()
        deadline = started + cfg["duration"]
        while True:
            now = time.perf_counter()
            if now >= deadline:
                break
            t0 = time.perf_counter()
            try:
                client.query(sqls[pos], settings=settings)
                latencies.append(time.perf_counter() - t0)
            except Exception:
                errors += 1
            pos += 1
            if pos >= n:
                pos = 0
        finished = time.perf_counter()
        result_conn.send((idx, len(latencies), errors, latencies, started, finished))
    except Exception as e:  # noqa: BLE001
        try:
            result_conn.send((idx, 0, 1, [], time.perf_counter(), time.perf_counter()))
        except Exception:
            pass
        log(f"worker {idx} failed: {e}")
    finally:
        try:
            client.close()
        except Exception:
            pass
        try:
            result_conn.close()
        except Exception:
            pass


def concurrent_query_bench(
    sqls: list[str],
    settings: dict[str, Any],
    concurrency: int,
    duration: float,
    port: int = 8123,
) -> dict[str, Any]:
    global WORKER_CTX
    WORKER_CTX = {
        "sqls": sqls,
        "settings": settings,
        "duration": duration,
        "port": port,
    }
    ctx = mp.get_context("fork")
    start_evt = ctx.Event()
    ready_q = ctx.Queue()
    procs = []
    conns = []
    for i in range(concurrency):
        parent, child = ctx.Pipe(duplex=False)
        p = ctx.Process(target=_query_worker, args=(i, ready_q, start_evt, child))
        p.start()
        procs.append(p)
        conns.append(parent)
    for _ in range(concurrency):
        ready_q.get(timeout=120)
    wall0 = time.perf_counter()
    start_evt.set()
    results = [c.recv() for c in conns]
    wall1 = time.perf_counter()
    for p in procs:
        p.join(timeout=30)
    total = sum(r[1] for r in results)
    errors = sum(r[2] for r in results)
    lats = []
    starts = []
    ends = []
    for _idx, cnt, err, lat, st, en in results:
        lats.extend(lat)
        starts.append(st)
        ends.append(en)
    elapsed = max(ends) - min(starts) if ends else max(wall1 - wall0, 1e-9)
    if lats:
        arr = np.asarray(lats, dtype=np.float64)
        avg = float(arr.mean() * 1000)
        p50 = float(np.percentile(arr, 50) * 1000)
        p95 = float(np.percentile(arr, 95) * 1000)
        p99 = float(np.percentile(arr, 99) * 1000)
    else:
        avg = p50 = p95 = p99 = float("nan")
    qps = total / elapsed if elapsed > 0 else 0.0
    return {
        "qps": qps,
        "latency_avg_ms": avg,
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "latency_p99_ms": p99,
        "errors": errors,
        "elapsed": elapsed,
    }


# ---------------------------------------------------------------------------
# vector helpers
# ---------------------------------------------------------------------------
def cast_vector_literal(vec: list[float]) -> str:
    vals = ",".join(f"{float(x):.8g}" for x in vec)
    return f"cast('[{vals}]','Array(Float32)')"


def drop_table(conn, table: str) -> None:
    conn.command(f"DROP TABLE IF EXISTS default.{table} SYNC")


def drop_vector_index(conn, table: str, idx_name: str) -> None:
    rows = conn.query(
        "SELECT count() FROM system.data_skipping_indices "
        "WHERE database='default' AND table=%(t)s AND name=%(n)s",
        parameters={"t": table, "n": idx_name},
    ).result_rows
    if rows and int(rows[0][0] or 0) > 0:
        conn.command(f"ALTER TABLE default.{table} DROP INDEX {idx_name}")


def add_vector_index(conn, table: str, idx_name: str, dim: int, metric: str, M: int, ef_c: int) -> float:
    t0 = time.perf_counter()
    conn.command(
        f"ALTER TABLE default.{table} ADD INDEX {idx_name} embedding "
        f"TYPE vector_similarity('hnsw','{metric}',{dim},'f32',{M},{ef_c}) GRANULARITY 100000000"
    )
    conn.command(
        f"ALTER TABLE default.{table} MATERIALIZE INDEX {idx_name} SETTINGS mutations_sync=2"
    )
    return time.perf_counter() - t0


def index_size_bytes(conn, table: str, idx_name: str) -> int:
    rows = conn.query(
        "SELECT data_compressed_bytes FROM system.data_skipping_indices "
        "WHERE database='default' AND table=%(t)s AND name=%(n)s",
        parameters={"t": table, "n": idx_name},
    ).result_rows
    return int(rows[0][0]) if rows and rows[0][0] is not None else 0


def cohere_dir(scale: str) -> pathlib.Path:
    name = {"100k": "cohere_small_100k", "1m": "cohere_medium_1m"}.get(scale, f"cohere_{scale}")
    return pathlib.Path(config.DATASET_LOCAL_DIR) / "cohere" / name


def load_cohere_table(conn, table: str, scale: str, batch_size: int = 10000) -> tuple[float, int, list[str], list[int]]:
    """Load VectorDBBench Cohere dataset into ClickHouse; returns load_sec, rows, labels_list, ids_list."""
    ds_dir = cohere_dir(scale)
    train_path = ds_dir / "train.parquet"
    labels_df = pl.read_parquet(ds_dir / "scalar_labels.parquet")
    # Cohere ids are 0..N-1; sort labels by id for O(1) lookup.
    labels_sorted = labels_df.sort("id")["labels"].to_list()
    assert labels_df["id"][0] == 0 and labels_df["id"][-1] == len(labels_sorted) - 1
    drop_table(conn, table)
    conn.command(
        f"CREATE TABLE default.{table} ("
        "id UInt32, "
        "embedding Array(Float32) CODEC(NONE), "
        "labels LowCardinality(String)"
        ") ENGINE=MergeTree ORDER BY id"
    )
    t0 = time.perf_counter()
    rows_loaded = 0
    parquet_file = pq.ParquetFile(train_path, memory_map=True, pre_buffer=False)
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
    return load_sec, rows_loaded, labels_sorted, list(range(rows_loaded))


def read_gt_arrays(path: pathlib.Path, query_ids: list[int], k: int) -> list[list[int]]:
    df = pl.read_parquet(path)
    df = df.with_columns(pl.col("neighbors_id").list.slice(0, k))
    by_q = {int(row_id): [int(x) for x in row] for row_id, row in zip(df["id"].to_list(), df["neighbors_id"].to_list())}
    return [by_q[int(qid)] for qid in query_ids]


def recall_on_chunk(client, sqls: list[str], gt: list[list[int]], indices: list[int], settings: dict, k: int = 10) -> float:
    if not indices:
        return 0.0
    vals = []
    for qi in indices:
        try:
            rows = client.query(sqls[qi], settings=settings).result_rows
            got = [int(r[0]) for r in rows[:k]]
        except Exception:
            got = []
        vals.append(len(set(got) & set(gt[qi][:k])) / k)
    return float(sum(vals) / len(vals))


def gather_update_rows(
    ds_dir: pathlib.Path,
    labels_sorted: list[str],
    update_ids: list[int],
    batch_size: int = 20000,
) -> list[tuple[int, list[float], str]]:
    wanted = set(update_ids)
    out = []
    pf = pq.ParquetFile(ds_dir / "train.parquet", memory_map=True, pre_buffer=False)
    for batch in pf.iter_batches(batch_size=batch_size, columns=["id", "emb"]):
        ids = batch.column(0).to_pylist()
        hits = [i for i, rid in enumerate(ids) if rid in wanted]
        if not hits:
            continue
        embs = batch.column(1)
        for i in hits:
            rid = int(ids[i])
            out.append((rid, embs[i].as_py(), labels_sorted[rid]))
            wanted.discard(rid)
        if not wanted:
            break
    out.sort(key=lambda x: x[0])
    return out


def run_update_writer(
    conn,
    table: str,
    update_pool: list[tuple[int, list[float], str]],
    batch_size: int,
    interval_s: float,
    duration: float,
) -> tuple[int, int, float]:
    """Run delete+reinsert churn loop for ~duration seconds; returns rows_updated, errors, elapsed."""
    t0 = time.perf_counter()
    deadline = t0 + duration
    rows_updated = 0
    errors = 0
    pos = 0
    batch_count = 0
    n = len(update_pool)
    while time.perf_counter() < deadline and n > 0:
        cycle_t0 = time.perf_counter()
        batch = [update_pool[(pos + j) % n] for j in range(batch_size)]
        pos = (pos + batch_size) % n
        ids = [r[0] for r in batch]
        id_list = ",".join(str(x) for x in ids)
        try:
            conn.command(f"DELETE FROM default.{table} WHERE id IN ({id_list})")
            # column-oriented: embedding first, then id, then labels
            conn.insert(
                table=table,
                data=[[r[1] for r in batch], ids, [r[2] for r in batch]],
                column_names=["embedding", "id", "labels"],
                column_oriented=True,
            )
            rows_updated += len(batch)
            batch_count += 1
        except Exception as e:  # noqa: BLE001
            errors += 1
            log(f"update writer error: {e}")
        elapsed_cycle = time.perf_counter() - cycle_t0
        if interval_s > 0:
            sleep_for = interval_s - elapsed_cycle
            remaining = deadline - time.perf_counter()
            if sleep_for > 0 and remaining > 0:
                time.sleep(min(sleep_for, remaining))
    elapsed = time.perf_counter() - t0
    return rows_updated, errors, elapsed


# ---------------------------------------------------------------------------
# MS MARCO text helpers
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def tokenize_ck(text: str) -> list[str]:
    """Mirror ClickHouse splitByNonAlpha: ASCII non-alnum are separators, non-ASCII bytes stay in tokens."""
    out: list[str] = []
    start = None
    for i, ch in enumerate(text):
        if ord(ch) < 128 and not ch.isalnum():
            if start is not None:
                out.append(text[start:i].lower())
                start = None
        elif start is None:
            start = i
    if start is not None:
        out.append(text[start:].lower())
    return out


def extract_msmarco(max_docs: int) -> tuple[list[tuple[int, str]], list[tuple[str, list[str]]]]:
    archive = pathlib.Path(config.DATASET_LOCAL_DIR) / "vectordb_bench" / "fts_raw" / "collectionandqueries.tar.gz"
    if not archive.exists():
        # fallback when DATASET_LOCAL_DIR already points at vectordb_bench
        archive = pathlib.Path(config.DATASET_LOCAL_DIR) / "fts_raw" / "collectionandqueries.tar.gz"
    log(f"extracting MS MARCO corpus (first {max_docs} docs) and dev queries from {archive}")
    t0 = time.perf_counter()
    docs: list[tuple[int, str]] = []
    proc = subprocess.Popen(
        ["tar", "-xzOf", str(archive), "collection.tsv"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    try:
        for raw in proc.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip("\n")
            if not line or "\t" not in line:
                continue
            pid_s, text = line.split("\t", 1)
            try:
                pid = int(pid_s)
            except ValueError:
                continue
            docs.append((pid, text))
            if len(docs) >= max_docs:
                break
    finally:
        proc.stdout.close()
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
    log(f"loaded {len(docs)} corpus docs in {time.perf_counter() - t0:.1f}s")

    t1 = time.perf_counter()
    qproc = subprocess.run(
        ["tar", "-xzOf", str(archive), "queries.dev.small.tsv"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    queries: list[tuple[str, list[str]]] = []
    for raw in qproc.stdout.splitlines():
        line = raw.decode("utf-8", errors="replace")
        if "\t" not in line:
            continue
        qid, text = line.split("\t", 1)
        toks = tokenize(text)
        if len(toks) >= 2:
            queries.append((qid, toks))
    log(f"loaded {len(queries)} dev queries in {time.perf_counter() - t1:.1f}s")
    if len(docs) != max_docs or not queries:
        raise ValueError(f"MS MARCO incomplete, got {len(docs)} of {max_docs} docs")
    return docs, queries


def load_text_table(conn, table: str, docs: list[tuple[int, str]], batch_size: int = 20000) -> tuple[float, float]:
    drop_table(conn, table)
    conn.command(
        f"CREATE TABLE default.{table} (doc_id UInt32, text String) ENGINE=MergeTree ORDER BY doc_id"
    )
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
        f"ALTER TABLE default.{table} ADD INDEX text_idx text "
        "TYPE text(tokenizer='splitByNonAlpha', preprocessor=lower(text)) GRANULARITY 100000000"
    )
    conn.command(
        f"ALTER TABLE default.{table} MATERIALIZE INDEX text_idx SETTINGS mutations_sync=2"
    )
    t_idx = time.perf_counter() - t1
    return t_load, t_idx


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------
def append_raw(row: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not RAW_CSV.exists() or RAW_CSV.stat().st_size == 0
    if not new_file:
        with RAW_CSV.open(newline="") as src:
            if next(csv.reader(src)) != RAW_FIELDS:
                raise ValueError(f"CSV schema mismatch, refusing to append to {RAW_CSV}")
    with RAW_CSV.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in RAW_FIELDS})


def build_summary() -> None:
    if not RAW_CSV.exists():
        return
    rows = list(csv.DictReader(RAW_CSV.open()))
    if not rows:
        return
    group_keys = [
        "experiment", "dataset", "scale", "dim", "metric", "M", "ef_c", "ef_search",
        "concurrency", "filter_label", "filter_strategy", "write_mode", "write_batch",
        "write_interval_s", "text_query_type", "text_mode",
    ]
    numeric = [
        "qps", "latency_avg_ms", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
        "recall", "errors", "update_rows_per_sec", "index_build_sec", "index_size_bytes",
    ]
    groups: dict[tuple, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(k, "") for k in group_keys)].append(r)
    summary_rows = []
    for key, grp in groups.items():
        out = {k: v for k, v in zip(group_keys, key)}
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
        summary_rows.append(out)
    if not summary_rows:
        return
    fields = list(summary_rows[0].keys())
    with SUMMARY_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary_rows)
    # per-experiment CSVs
    by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in summary_rows:
        by_exp[str(r["experiment"])].append(r)
    for exp, exp_rows in by_exp.items():
        p = RESULTS_DIR / f"exp{exp}_summary.csv"
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(exp_rows)


# ---------------------------------------------------------------------------
# experiments
# ---------------------------------------------------------------------------
def run_vector_experiments(args) -> None:
    global WORKER_CTX
    scales = [s.strip() for s in args.scales.split(",") if s.strip()]
    param_list = []
    for item in args.m_ef_list.split(","):
        m_s, ef_s = item.strip().split(":")
        param_list.append((int(m_s), int(ef_s)))
    experiments = {int(x) for x in args.experiments.split(",") if x.strip()}
    vector_exps = experiments & {1, 3, 4, 5}
    if not vector_exps:
        return

    conn = connect()
    dim = 768
    metric = "cosineDistance"
    k = args.k
    concurrency = args.concurrency
    duration = args.duration
    filter_pct = args.filter_percentage
    filter_label = LabelFilter(label_percentage=filter_pct).label_value
    filter_gt_name = LabelFilter(label_percentage=filter_pct).groundtruth_file
    filter_strategy = args.filter_strategy
    repeats = args.repeats

    for scale in scales:
        table = f"vdb_ck_vec_{scale}"
        log(f"=== loading Cohere {scale} ({table}) ===")
        load_sec, rows, labels, _ = load_cohere_table(conn, table, scale, batch_size=args.load_batch_size)
        log(f"loaded {rows} rows in {load_sec:.2f}s")
        ds_dir = cohere_dir(scale)
        test_df = pl.read_parquet(ds_dir / "test.parquet")
        test_ids = [int(x) for x in test_df["id"].to_list()]
        test_vecs = test_df["emb"].to_list()
        gt_unfiltered = read_gt_arrays(ds_dir / "neighbors.parquet", test_ids, max(100, k))
        gt_filtered = read_gt_arrays(ds_dir / filter_gt_name, test_ids, max(100, k))
        # build SQL templates: cast literal fixed per query; table/filter/settings fixed
        sqls_unfiltered = []
        sqls_filtered = []
        for vec in test_vecs:
            lit = cast_vector_literal(vec)
            sqls_unfiltered.append(
                f"SELECT id FROM default.{table} ORDER BY cosineDistance(embedding,{lit}) LIMIT {k}"
            )
            sqls_filtered.append(
                f"SELECT id FROM default.{table} WHERE labels='{filter_label}' "
                f"ORDER BY cosineDistance(embedding,{lit}) LIMIT {k}"
            )
        settings_unfiltered = {
            "hnsw_candidate_list_size_for_search": args.ef_search,
            "vector_search_with_rescoring": 0,
        }
        settings_filtered = {
            "hnsw_candidate_list_size_for_search": args.ef_search,
            "vector_search_with_rescoring": 0,
            "vector_search_filter_strategy": filter_strategy,
        }

        # update pool: IDs not in any GT top-k (protect recall), weighted enough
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
        log(f"preparing {len(update_ids)} update rows (outside protected GT ids)")
        update_pool = gather_update_rows(ds_dir, labels, update_ids)

        idx_name = "vec_idx"
        for M, ef_c in param_list:
            log(f"=== scale={scale} M={M} ef_c={ef_c} ===")
            drop_vector_index(conn, table, idx_name)
            idx_sec = add_vector_index(conn, table, idx_name, dim, metric, M, ef_c)
            idx_bytes = index_size_bytes(conn, table, idx_name)
            log(f"index built in {idx_sec:.2f}s, size={idx_bytes}")

            # warm index cache
            for qi in range(min(5, len(sqls_unfiltered))):
                conn.query(sqls_unfiltered[qi], settings=settings_unfiltered)
                conn.query(sqls_filtered[qi], settings=settings_filtered)

            # static experiments 1 and 3
            for exp in (1, 3):
                if exp not in vector_exps:
                    continue
                is_filtered = exp == 3
                sqls = sqls_filtered if is_filtered else sqls_unfiltered
                settings = settings_filtered if is_filtered else settings_unfiltered
                gt = gt_filtered if is_filtered else gt_unfiltered
                exp_name = "3_filtered_vector" if is_filtered else "1_unfiltered_vector"
                n_q = len(sqls)
                chunk_size = max(1, n_q // repeats)
                for run in range(1, repeats + 1):
                    res = concurrent_query_bench(sqls, settings, concurrency, duration)
                    start = (run - 1) * chunk_size
                    end = n_q if run == repeats else min(n_q, start + chunk_size)
                    indices = list(range(start, end))
                    rec = recall_on_chunk(conn, sqls, gt, indices, settings, k=k)
                    row = {
                        "experiment": exp_name,
                        "dataset": "Cohere",
                        "scale": scale,
                        "dim": dim,
                        "metric": "cosine",
                        "M": M,
                        "ef_c": ef_c,
                        "ef_search": args.ef_search,
                        "concurrency": concurrency,
                        "filter_label": filter_label if is_filtered else "",
                        "filter_strategy": filter_strategy if is_filtered else "",
                        "run": run,
                        "duration_s": duration,
                        "qps": f"{res['qps']:.4f}",
                        "latency_avg_ms": f"{res['latency_avg_ms']:.4f}",
                        "latency_p50_ms": f"{res['latency_p50_ms']:.4f}",
                        "latency_p95_ms": f"{res['latency_p95_ms']:.4f}",
                        "latency_p99_ms": f"{res['latency_p99_ms']:.4f}",
                        "recall": f"{rec:.6f}",
                        "errors": res["errors"],
                        "rows": rows,
                        "load_sec": f"{load_sec:.4f}",
                        "index_build_sec": f"{idx_sec:.4f}",
                        "index_size_bytes": idx_bytes,
                        "notes": "cast literal; recall chunk %d/%d" % (run, repeats),
                    }
                    append_raw(row)
                    log(f"{exp_name} scale={scale} M={M} ef_c={ef_c} run={run}/{repeats}: "
                        f"QPS={res['qps']:.1f} p99={res['latency_p99_ms']:.2f}ms "
                        f"recall={rec:.4f} err={res['errors']}")

            # update experiments 4 and 5
            for exp in (4, 5):
                if exp not in vector_exps:
                    continue
                is_filtered = exp == 5
                sqls = sqls_filtered if is_filtered else sqls_unfiltered
                settings = settings_filtered if is_filtered else settings_unfiltered
                gt = gt_filtered if is_filtered else gt_unfiltered
                exp_name = "5_update_filtered_vector" if is_filtered else "4_update_vector"
                n_q = len(sqls)
                chunk_size = max(1, n_q // repeats)
                for run in range(1, repeats + 1):
                    # start query workers that wait on start event
                    WORKER_CTX = {
                        "sqls": sqls,
                        "settings": settings,
                        "duration": duration,
                        "port": 8123,
                    }
                    ctx = mp.get_context("fork")
                    start_evt = ctx.Event()
                    ready_q = ctx.Queue()
                    procs = []
                    conns = []
                    for i in range(concurrency):
                        parent, child = ctx.Pipe(duplex=False)
                        p = ctx.Process(target=_query_worker, args=(i, ready_q, start_evt, child))
                        p.start()
                        procs.append(p)
                        conns.append(parent)
                    for _ in range(concurrency):
                        ready_q.get(timeout=120)
                    start_evt.set()
                    rows_upd, upd_err, upd_elapsed = run_update_writer(
                        conn, table, update_pool, update_batch, args.update_interval, duration
                    )
                    results = [c.recv() for c in conns]
                    for p in procs:
                        p.join(timeout=30)
                    total = sum(r[1] for r in results)
                    errors = sum(r[2] for r in results)
                    lats = []
                    starts = []
                    ends = []
                    for _idx, _cnt, _err, lat, st, en in results:
                        lats.extend(lat)
                        starts.append(st)
                        ends.append(en)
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
                    res = {
                        "qps": qps,
                        "latency_avg_ms": avg,
                        "latency_p50_ms": p50,
                        "latency_p95_ms": p95,
                        "latency_p99_ms": p99,
                        "errors": errors + upd_err,
                    }
                    start_q = (run - 1) * chunk_size
                    end_q = n_q if run == repeats else min(n_q, start_q + chunk_size)
                    rec = recall_on_chunk(conn, sqls, gt, list(range(start_q, end_q)), settings, k=k)
                    row = {
                        "experiment": exp_name,
                        "dataset": "Cohere",
                        "scale": scale,
                        "dim": dim,
                        "metric": "cosine",
                        "M": M,
                        "ef_c": ef_c,
                        "ef_search": args.ef_search,
                        "concurrency": concurrency,
                        "filter_label": filter_label if is_filtered else "",
                        "filter_strategy": filter_strategy if is_filtered else "",
                        "write_mode": "delete+reinsert_same_vector",
                        "write_batch": update_batch,
                        "write_interval_s": args.update_interval,
                        "run": run,
                        "duration_s": duration,
                        "qps": f"{res['qps']:.4f}",
                        "latency_avg_ms": f"{res['latency_avg_ms']:.4f}",
                        "latency_p50_ms": f"{res['latency_p50_ms']:.4f}",
                        "latency_p95_ms": f"{res['latency_p95_ms']:.4f}",
                        "latency_p99_ms": f"{res['latency_p99_ms']:.4f}",
                        "recall": f"{rec:.6f}",
                        "errors": res["errors"],
                        "rows": rows,
                        "load_sec": f"{load_sec:.4f}",
                        "index_build_sec": f"{idx_sec:.4f}",
                        "index_size_bytes": idx_bytes,
                        "update_rows_total": rows_upd,
                        "update_rows_per_sec": f"{(rows_upd / upd_elapsed) if upd_elapsed > 0 else 0:.4f}",
                        "notes": "cast literal; recall chunk %d/%d" % (run, repeats),
                    }
                    append_raw(row)
                    log(f"{exp_name} scale={scale} M={M} ef_c={ef_c} run={run}/{repeats}: "
                        f"QPS={res['qps']:.1f} p99={res['latency_p99_ms']:.2f}ms "
                        f"recall={rec:.4f} upd={rows_upd} err={res['errors']}")

            # reset table to clean single part without vector index for next param
            drop_vector_index(conn, table, idx_name)
            log(f"optimizing table {table} to clear update churn parts/masks")
            conn.command(f"OPTIMIZE TABLE default.{table} FINAL")
            # check active parts
            parts = conn.query(
                "SELECT count() FROM system.parts WHERE database='default' AND table=%(t)s AND active",
                parameters={"t": table},
            ).result_rows[0][0]
            log(f"table {table} active parts after optimize: {parts}")
        log(f"dropping table {table}")
        drop_table(conn, table)
        build_summary()
    conn.close()


BM25_K1 = 1.2
BM25_B = 0.75


def _bm25_corpus_stats(docs: list[tuple[int, str]], n_docs: int, needed_tokens: set[str]) -> dict[str, Any]:
    """Compute document-frequency and average document length for manual BM25 SQL."""
    df = {t: 0 for t in needed_tokens}
    total_len = 0
    for _pid, text in docs[:n_docs]:
        toks = tokenize_ck(text)
        total_len += len(toks)
        seen = set()
        for t in toks:
            if t in df and t not in seen:
                df[t] += 1
                seen.add(t)
    return {"N": n_docs, "avgdl": total_len / max(1, n_docs), "df": df}


def _bm25_term_expr(tf_col: str, idf: float, avgdl: float) -> str:
    k1 = BM25_K1
    b = BM25_B
    return (
        f"({idf:.8f} * ({tf_col} * {k1 + 1.0:.1f}) / "
        f"({tf_col} + {k1:.1f} * ({1.0 - b:.2f} + {b:.2f} * dl / {avgdl:.6f})))"
    )


def _bm25_sql(
    table: str,
    query_type: str,
    t1: str,
    t2: str,
    stats: dict[str, Any],
    k: int,
) -> str:
    """Build manual BM25 top-k SQL (ORDER BY score DESC, no doc_id tie-break)."""
    n_docs = stats["N"]
    avgdl = stats["avgdl"]
    df = stats["df"]

    def idf(tok: str) -> float:
        d = df.get(tok, 0)
        return math.log(1.0 + (n_docs - d + 0.5) / (d + 0.5))

    t1e = t1.replace("'", "\\'")
    t2e = t2.replace("'", "\\'")
    if query_type == "single":
        pred = f"hasAllTokens(text,['{t1e}'])"
        tf_cols = f"arrayCount(x -> x = '{t1e}', toks) AS tf1"
        score = _bm25_term_expr("tf1", idf(t1), avgdl)
        outer_where = "tf1 > 0"
    elif query_type in ("and", "or", "phrase"):
        if query_type == "and":
            pred = f"hasAllTokens(text,['{t1e}','{t2e}'])"
            outer_where = "tf1 > 0 AND tf2 > 0"
        elif query_type == "or":
            pred = f"hasAnyTokens(text,['{t1e}','{t2e}'])"
            outer_where = "tf1 + tf2 > 0"
        else:
            pred = f"hasPhrase(text,'{t1e} {t2e}')"
            outer_where = "tf1 + tf2 > 0"
        tf_cols = (
            f"arrayCount(x -> x = '{t1e}', toks) AS tf1, "
            f"arrayCount(x -> x = '{t2e}', toks) AS tf2"
        )
        score = (
            f"({_bm25_term_expr('tf1', idf(t1), avgdl)} + "
            f"{_bm25_term_expr('tf2', idf(t2), avgdl)})"
        )
    else:
        raise ValueError(f"unknown text query type: {query_type}")

    return (
        f"SELECT doc_id, {score} AS score\n"
        "FROM (\n"
        f"    SELECT doc_id, length(toks) AS dl, {tf_cols}\n"
        "    FROM (\n"
        "        SELECT doc_id, tokens(lower(text), 'splitByNonAlpha') AS toks\n"
        f"        FROM default.{table}\n"
        f"        WHERE {pred}\n"
        "    )\n"
        ")\n"
        f"WHERE {outer_where}\n"
        "ORDER BY score DESC\n"
        f"LIMIT {k}"
    )


def build_text_bm25_gt(docs: list[tuple[int, str]], n_docs: int, usable: list[tuple[str, list[str]]], scale: str, k: int = 10) -> dict[str, list[list[int]]]:
    """Build exact BM25 top-k ground truth (per query type) on the corpus, cached on disk."""
    TEXT_GT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = TEXT_GT_DIR / f"bm25_gt_{scale}_{n_docs}_{k}.json"
    qids = [str(qid) for qid, _ in usable]
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        if cached.get("qids") == qids and cached.get("k") == k:
            return {qt: cached[qt] for qt in ("single", "and", "or", "phrase")}

    t0 = time.perf_counter()
    needed = {tok for _qid, toks in usable for tok in toks[:2]}
    phrase_pairs = {(toks[0], toks[1]) for _qid, toks in usable}
    postings: dict[str, list[list[int]]] = {t: [[], [], []] for t in needed}  # pid, tf, dl
    phrase_postings: dict[tuple[str, str], list[list[int]]] = {pair: [[], [], [], []] for pair in phrase_pairs}
    df = {t: 0 for t in needed}
    total_len = 0
    for pid, text in docs[:n_docs]:
        pid_i = int(pid)
        toks = tokenize_ck(text)
        dl = len(toks)
        total_len += dl
        counts = {}
        for tok in toks:
            if tok in needed:
                counts[tok] = counts.get(tok, 0) + 1
        for tok, tf in counts.items():
            df[tok] += 1
            post = postings[tok]
            post[0].append(pid_i)
            post[1].append(tf)
            post[2].append(dl)
        if len(toks) > 1:
            matched = set()
            for i in range(len(toks) - 1):
                pair = (toks[i], toks[i + 1])
                if pair in phrase_pairs:
                    matched.add(pair)
            for pair in matched:
                t1, t2 = pair
                post = phrase_postings[pair]
                post[0].append(pid_i)
                post[1].append(counts.get(t1, 0))
                post[2].append(counts.get(t2, 0))
                post[3].append(dl)

    avgdl = total_len / max(1, n_docs)
    inv = BM25_K1 * BM25_B / avgdl
    intercept = BM25_K1 * (1.0 - BM25_B)
    mult = BM25_K1 + 1.0
    idf = {t: math.log(1.0 + (n_docs - df[t] + 0.5) / (df[t] + 0.5)) for t in needed}

    def topk_with_scores(scored):
        best = heapq.nlargest(k, scored, key=lambda x: (x[0], -x[1]))
        return [pid for _score, pid in best]

    single_cache: dict[str, list[int]] = {}
    and_cache: dict[tuple[str, str], list[int]] = {}
    or_cache: dict[tuple[str, str], list[int]] = {}
    phrase_cache: dict[tuple[str, str], list[int]] = {}

    def single(tok: str) -> list[int]:
        if tok in single_cache:
            return single_cache[tok]
        post = postings[tok]
        ii = idf[tok]
        scored = (
            (ii * (tf * mult) / (tf + intercept + inv * dl), pid)
            for pid, tf, dl in zip(*post)
        )
        res = topk_with_scores(scored)
        single_cache[tok] = res
        return res

    def pair_key(t1: str, t2: str) -> tuple[str, str]:
        return (t1, t2) if t1 <= t2 else (t2, t1)

    def and_query(t1: str, t2: str) -> list[int]:
        key = pair_key(t1, t2)
        if key in and_cache:
            return and_cache[key]
        if key[0] == key[1]:
            res = single(key[0])
        else:
            p1 = postings[key[0]]
            p2 = postings[key[1]]
            i1 = i2 = 0
            n1 = len(p1[0])
            n2 = len(p2[0])
            idf1 = idf[key[0]]
            idf2 = idf[key[1]]
            scored = []
            while i1 < n1 and i2 < n2:
                a = p1[0][i1]
                b = p2[0][i2]
                if a == b:
                    s1 = p1[1][i1] * mult / (p1[1][i1] + intercept + inv * p1[2][i1])
                    s2 = p2[1][i2] * mult / (p2[1][i2] + intercept + inv * p2[2][i2])
                    scored.append((idf1 * s1 + idf2 * s2, a))
                    i1 += 1
                    i2 += 1
                elif a < b:
                    i1 += 1
                else:
                    i2 += 1
            res = topk_with_scores(scored)
        and_cache[key] = res
        return res

    def or_query(t1: str, t2: str) -> list[int]:
        key = pair_key(t1, t2)
        if key in or_cache:
            return or_cache[key]
        if key[0] == key[1]:
            res = single(key[0])
        else:
            p1 = postings[key[0]]
            p2 = postings[key[1]]
            i1 = i2 = 0
            n1 = len(p1[0])
            n2 = len(p2[0])
            idf1 = idf[key[0]]
            idf2 = idf[key[1]]
            scored = []
            while i1 < n1 or i2 < n2:
                a = p1[0][i1] if i1 < n1 else None
                b = p2[0][i2] if i2 < n2 else None
                if b is None or (a is not None and a < b):
                    s1 = p1[1][i1] * mult / (p1[1][i1] + intercept + inv * p1[2][i1])
                    scored.append((idf1 * s1, a))
                    i1 += 1
                elif a is None or b < a:
                    s2 = p2[1][i2] * mult / (p2[1][i2] + intercept + inv * p2[2][i2])
                    scored.append((idf2 * s2, b))
                    i2 += 1
                else:
                    s1 = p1[1][i1] * mult / (p1[1][i1] + intercept + inv * p1[2][i1])
                    s2 = p2[1][i2] * mult / (p2[1][i2] + intercept + inv * p2[2][i2])
                    scored.append((idf1 * s1 + idf2 * s2, a))
                    i1 += 1
                    i2 += 1
            res = topk_with_scores(scored)
        or_cache[key] = res
        return res

    def phrase_query(t1: str, t2: str) -> list[int]:
        key = (t1, t2)
        if key in phrase_cache:
            return phrase_cache[key]
        post = phrase_postings[key]
        ii1 = idf[t1]
        ii2 = idf[t2]

        def gen():
            for pid, c1, c2, dl in zip(*post):
                s1 = c1 * mult / (c1 + intercept + inv * dl) if c1 else 0.0
                s2 = c2 * mult / (c2 + intercept + inv * dl) if c2 else 0.0
                yield (ii1 * s1 + ii2 * s2, pid)

        res = topk_with_scores(gen())
        phrase_cache[key] = res
        return res

    out = {"qids": qids, "k": k, "single": [], "and": [], "or": [], "phrase": []}
    for _qid, toks in usable:
        t1, t2 = toks[0], toks[1]
        out["single"].append(single(t1))
        out["and"].append(and_query(t1, t2))
        out["or"].append(or_query(t1, t2))
        out["phrase"].append(phrase_query(t1, t2))
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(cache_path)
    log(f"BM25 text GT {scale}: N={n_docs} tokens={len(needed)} pairs={len(phrase_pairs)} "
        f"avgdl={avgdl:.4f} in {time.perf_counter() - t0:.2f}s -> {cache_path}")
    return {qt: out[qt] for qt in ("single", "and", "or", "phrase")}


RECALL_CTX: dict[str, Any] = {}


def _recall_worker(args: tuple[int, list[int]]) -> tuple[float, int, int]:
    _widx, indices = args
    cfg = RECALL_CTX
    client = clickhouse_connect.get_client(
        host="127.0.0.1",
        port=cfg["port"],
        username="default",
        password="",
        database="default",
        send_receive_timeout=600,
    )
    total = 0.0
    count = 0
    errors = 0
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
            total += len(set(got) & set(target)) / len(target)
            count += 1
    finally:
        try:
            client.close()
        except Exception:
            pass
    return total, count, errors


def recall_on_chunk_parallel(
    sqls: list[str],
    gt: list[list[int]],
    indices: list[int],
    settings: dict[str, Any],
    port: int = 8123,
    k: int = 10,
    workers: int = 16,
) -> tuple[float, int]:
    """Parallel recall@k on a query chunk; returns (recall, query_errors)."""
    global RECALL_CTX
    if not indices:
        return 0.0, 0
    RECALL_CTX = {"sqls": sqls, "gt": gt, "settings": settings, "port": port, "k": k}
    n_workers = min(workers, len(indices))
    buckets: list[list[int]] = [[] for _ in range(n_workers)]
    for j, qi in enumerate(indices):
        buckets[j % n_workers].append(qi)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        parts = pool.map(_recall_worker, list(enumerate(buckets)))
    total = sum(p[0] for p in parts)
    count = sum(p[1] for p in parts)
    errors = sum(p[2] for p in parts)
    return (total / count if count else 0.0), errors


def run_text_experiment(args) -> None:
    experiments = {int(x) for x in args.experiments.split(",") if x.strip()}
    if 2 not in experiments:
        return
    scales = [s.strip() for s in args.scales.split(",") if s.strip()]
    max_docs = max(TEXT_SIZES[s] for s in scales)
    docs, queries = extract_msmarco(max_docs)
    # filter query tokens to vocabulary of first 100k docs to avoid empty lookups skew
    vocab = set()
    for _pid, text in docs[:min(len(docs), 100_000)]:
        vocab.update(tokenize(text))
    usable = []
    for qid, toks in queries:
        if toks[0] in vocab and toks[1] in vocab:
            usable.append((qid, toks))
        if len(usable) >= 1000:
            break
    log(f"usable dev queries: {len(usable)}")
    conn = connect()
    concurrency = args.concurrency
    duration = args.duration
    repeats = args.repeats
    k = 10
    query_types = ["single", "and", "or", "phrase"]

    for scale in scales:
        n_docs = TEXT_SIZES[scale]
        table = getattr(args, "text_table", None) or f"vdb_ck_text_{scale}"
        log(f"=== loading MS MARCO {scale} ({table}) ===")
        t_load, t_idx = load_text_table(conn, table, docs[:n_docs], batch_size=args.load_batch_size)
        log(f"loaded {n_docs} docs in {t_load:.2f}s, text index built in {t_idx:.2f}s")
        needed_tokens = {tok for _qid, toks in usable for tok in toks[:2]}
        stats_t0 = time.perf_counter()
        bm25_stats = _bm25_corpus_stats(docs, n_docs, needed_tokens)
        log(f"BM25 corpus stats: N={n_docs} avgdl={bm25_stats['avgdl']:.4f} "
            f"tokens={len(needed_tokens)} in {time.perf_counter() - stats_t0:.2f}s")
        gt_t0 = time.perf_counter()
        gt_by_type = build_text_bm25_gt(docs, n_docs, usable, scale, k)
        log(f"BM25 text GT ready for {scale} in {time.perf_counter() - gt_t0:.2f}s")

        modes = ["order_by_id", "order_by_score_desc"]
        sqls_by_mode: dict[str, dict[str, list[str]]] = {
            mode: {qt: [] for qt in query_types} for mode in modes
        }
        for _qid, toks in usable:
            t1, t2 = toks[0], toks[1]
            t1e = t1.replace("'", "\\'")
            t2e = t2.replace("'", "\\'")
            # mode 1: ClickHouse boolean text-index query ordered by doc_id
            sqls_by_mode["order_by_id"]["single"].append(
                f"SELECT doc_id FROM default.{table} WHERE hasAllTokens(text,['{t1e}']) ORDER BY doc_id LIMIT {k}"
            )
            sqls_by_mode["order_by_id"]["and"].append(
                f"SELECT doc_id FROM default.{table} WHERE hasAllTokens(text,['{t1e}','{t2e}']) ORDER BY doc_id LIMIT {k}"
            )
            sqls_by_mode["order_by_id"]["or"].append(
                f"SELECT doc_id FROM default.{table} WHERE hasAnyTokens(text,['{t1e}','{t2e}']) ORDER BY doc_id LIMIT {k}"
            )
            sqls_by_mode["order_by_id"]["phrase"].append(
                f"SELECT doc_id FROM default.{table} WHERE hasPhrase(text,'{t1e} {t2e}') ORDER BY doc_id LIMIT {k}"
            )
            # mode 2: manual BM25 score, ORDER BY score DESC only (no doc_id ASC tie-break)
            for qt in query_types:
                sqls_by_mode["order_by_score_desc"][qt].append(
                    _bm25_sql(table, qt, t1, t2, bm25_stats, k)
                )

        settings = {"use_skip_indexes": 1}
        for mode in modes:
            for qt in query_types:
                sqls = sqls_by_mode[mode][qt]
                n_q = len(sqls)
                chunk_size = max(1, n_q // repeats)
                # warm
                for qi in range(min(5, len(sqls))):
                    conn.query(sqls[qi], settings=settings)
                for run in range(1, repeats + 1):
                    res = concurrent_query_bench(sqls, settings, concurrency, duration)
                    start = (run - 1) * chunk_size
                    end = n_q if run == repeats else min(n_q, start + chunk_size)
                    rec, rec_err = recall_on_chunk_parallel(
                        sqls, gt_by_type[qt], list(range(start, end)), settings,
                        port=8123, k=k, workers=concurrency,
                    )
                    if mode == "order_by_id":
                        notes = (
                            "CK boolean text-index query ORDER BY doc_id LIMIT 10; "
                            "recall chunk %d/%d vs exact BM25 GT; cast N/A" % (run, repeats)
                        )
                    else:
                        notes = (
                            "CK manual BM25 (k1=1.2,b=0.75) via tokens()+doc_len; "
                            "ORDER BY score DESC LIMIT 10 (no doc_id ASC); "
                            "recall chunk %d/%d vs exact BM25 GT; cast N/A" % (run, repeats)
                        )
                    row = {
                        "experiment": "2_text_retrieval",
                        "dataset": "MS MARCO passage",
                        "scale": scale,
                        "dim": "",
                        "metric": "",
                        "M": "",
                        "ef_c": "",
                        "ef_search": "",
                        "concurrency": concurrency,
                        "text_query_type": qt,
                        "text_mode": mode,
                        "run": run,
                        "duration_s": duration,
                        "qps": f"{res['qps']:.4f}",
                        "latency_avg_ms": f"{res['latency_avg_ms']:.4f}",
                        "latency_p50_ms": f"{res['latency_p50_ms']:.4f}",
                        "latency_p95_ms": f"{res['latency_p95_ms']:.4f}",
                        "latency_p99_ms": f"{res['latency_p99_ms']:.4f}",
                        "recall": f"{rec:.6f}",
                        "errors": res["errors"] + rec_err,
                        "rows": n_docs,
                        "load_sec": f"{t_load:.4f}",
                        "index_build_sec": f"{t_idx:.4f}",
                        "notes": notes,
                    }
                    append_raw(row)
                    log(f"2_text_retrieval scale={scale} type={qt} mode={mode} run={run}/{repeats}: "
                        f"QPS={res['qps']:.1f} p99={res['latency_p99_ms']:.2f}ms recall={rec:.4f} err={res['errors'] + rec_err}")
        drop_table(conn, table)
        build_summary()
    conn.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", default="1,3", help="comma list of 1..5")
    parser.add_argument("--scales", default="100k,1m")
    parser.add_argument("--m-ef-list", default="16:100,16:200,32:100,32:200",
                        help="comma list M:ef_c")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--ef-search", type=int, default=100)
    parser.add_argument("--filter-percentage", type=float, default=0.005)
    parser.add_argument("--filter-strategy", default="prefilter")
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
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log(f"output dir: {RESULTS_DIR}")
    try:
        if not args.only_text:
            run_vector_experiments(args)
        run_text_experiment(args)
    finally:
        build_summary()
        log(f"raw={RAW_CSV} summary={SUMMARY_CSV}")


if __name__ == "__main__":
    main()
