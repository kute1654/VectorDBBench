#!/usr/bin/env python3
"""Unfiltered vector benchmark for external VectorDBBench-supported databases.

Engines: pgvector, pgvecto_rs, qdrant, milvus_lite.
Same methodology as ck/ms/msdb suites: Cohere 100k/1m, k=10, M=16, ef_c=100,
ef_search=100, concurrency=16, duration=2s, 10 repeats, recall@10 vs neighbors.parquet.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import pathlib
import sys
import threading
import time
from collections import defaultdict

import numpy as np
import polars as pl
import psycopg
from psycopg import sql
import pyarrow.parquet as pq
from pgvecto_rs.types import Hnsw, IndexOption
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from pymilvus import DataType, MilvusClient

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))
import ck_experiment_suite as suite  # noqa: E402
from vectordb_bench import config  # noqa: E402

OUT_DIR = pathlib.Path(os.environ.get("EXT_DB_OUT_DIR", pathlib.Path(config.RESULTS_LOCAL_DIR) / "external_db_experiments"))
RAW_CSV = OUT_DIR / "raw.csv"
SUMMARY_CSV = OUT_DIR / "summary.csv"

PGVECTOR = {"host": "10.255.0.8", "port": 5432, "user": "postgres", "password": "postgres", "dbname": "vdbbench"}
PGVECTO = {"host": "10.255.0.9", "port": 5432, "user": "postgres", "password": "postgres", "dbname": "vdbbench"}
QDRANT_HOST = "10.255.0.7"
QDRANT_HTTP_PORT = 6333
QDRANT_GRPC_PORT = 6334
MILVUS_DIR = pathlib.Path("/home/tmp/msdb")

RAW_FIELDS = [
    "engine", "scale", "dataset", "dim", "metric", "M", "ef_c", "ef_search", "k",
    "concurrency", "run", "duration_s", "qps",
    "latency_avg_ms", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
    "recall", "errors", "rows", "load_sec", "index_build_sec", "notes",
]


def append_raw(row: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not RAW_CSV.exists()
    with RAW_CSV.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RAW_FIELDS)
        if new_file:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in RAW_FIELDS})


def vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{float(x):.8g}" for x in vec) + "]"


def iter_train_batches(scale: str, batch_size: int):
    ds_dir = suite.cohere_dir(scale)
    pf = pq.ParquetFile(ds_dir / "train.parquet", memory_map=True, pre_buffer=False)
    for batch in pf.iter_batches(batch_size=batch_size, columns=["id", "emb"]):
        ids = [int(x) for x in batch.column(0).to_pylist()]
        embs = batch.column(1).to_pylist()
        yield ids, embs


def prepare_scale(scale: str, k: int):
    ds_dir = suite.cohere_dir(scale)
    test_df = pl.read_parquet(ds_dir / "test.parquet")
    test_ids = [int(x) for x in test_df["id"].to_list()]
    test_vecs = test_df["emb"].to_list()
    gt = suite.read_gt_arrays(ds_dir / "neighbors.parquet", test_ids, k)
    labels_df = pl.read_parquet(ds_dir / "scalar_labels.parquet")
    rows_n = int(labels_df.shape[0])
    return test_vecs, gt, rows_n


def pg_connect(params: dict, autocommit: bool = False):
    return psycopg.connect(**params, autocommit=autocommit, connect_timeout=30)


# ---------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------
def load_pgvector(scale: str, table: str, batch_size: int, m: int, ef_c: int):
    conn = pg_connect(PGVECTOR)
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    cur.execute(sql.SQL("DROP TABLE IF EXISTS public.{}").format(sql.Identifier(table)))
    cur.execute(sql.SQL("CREATE TABLE public.{} (id BIGINT PRIMARY KEY, embedding vector(768))").format(sql.Identifier(table)))
    conn.commit()
    t0 = time.perf_counter()
    with conn.cursor() as c:
        for ids, embs in iter_train_batches(scale, batch_size):
            with c.copy(sql.SQL("COPY public.{} (id, embedding) FROM STDIN").format(sql.Identifier(table))) as copy:
                for rid, emb in zip(ids, embs):
                    copy.write_row((rid, vec_literal(emb)))
            conn.commit()
    load_sec = time.perf_counter() - t0
    c = conn.cursor()
    c.execute("SET maintenance_work_mem = '8GB'")
    c.execute("SET max_parallel_maintenance_workers = 4")
    conn.commit()
    t1 = time.perf_counter()
    c.execute(sql.SQL(
        "CREATE INDEX {} ON public.{} USING hnsw (embedding vector_cosine_ops) WITH (m = {}, ef_construction = {})"
    ).format(sql.Identifier(table + "_idx"), sql.Identifier(table), sql.Literal(m), sql.Literal(ef_c)))
    conn.commit()
    idx_sec = time.perf_counter() - t1
    c.close()
    conn.close()
    return load_sec, idx_sec


def load_pgvecto(scale: str, table: str, batch_size: int, m: int, ef_c: int):
    conn = pg_connect(PGVECTO)
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vectors")
    cur.execute(sql.SQL("DROP TABLE IF EXISTS public.{}").format(sql.Identifier(table)))
    cur.execute(sql.SQL("CREATE TABLE public.{} (id BIGINT PRIMARY KEY, embedding vector(768))").format(sql.Identifier(table)))
    conn.commit()
    t0 = time.perf_counter()
    with conn.cursor() as c:
        for ids, embs in iter_train_batches(scale, batch_size):
            with c.copy(sql.SQL("COPY public.{} (id, embedding) FROM STDIN").format(sql.Identifier(table))) as copy:
                for rid, emb in zip(ids, embs):
                    copy.write_row((rid, vec_literal(emb)))
            conn.commit()
    load_sec = time.perf_counter() - t0
    option = IndexOption(index=Hnsw(m=m, ef_construction=ef_c), threads=4)
    t1 = time.perf_counter()
    conn.cursor().execute(sql.SQL(
        "CREATE INDEX {} ON public.{} USING vectors (embedding vector_cos_ops) WITH (options = {})"
    ).format(sql.Identifier(table + "_idx"), sql.Identifier(table), sql.Literal(option.dumps())))
    conn.commit()
    idx_sec = time.perf_counter() - t1
    conn.close()
    return load_sec, idx_sec


def qdrant_client():
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_HTTP_PORT, grpc_port=QDRANT_GRPC_PORT,
                        prefer_grpc=True, check_compatibility=False, timeout=120)


def load_qdrant(scale: str, table: str, batch_size: int, m: int, ef_c: int, rows_n: int):
    client = qdrant_client()
    if client.collection_exists(table):
        client.delete_collection(table)
    client.create_collection(
        collection_name=table,
        vectors_config=qm.VectorParams(size=768, distance=qm.Distance.COSINE, on_disk=False),
        hnsw_config=qm.HnswConfigDiff(m=m, ef_construct=ef_c, on_disk=False),
        optimizers_config=qm.OptimizersConfigDiff(indexing_threshold=1000, default_segment_number=1, max_optimization_threads=4),
    )
    t0 = time.perf_counter()
    for ids, embs in iter_train_batches(scale, batch_size):
        client.upsert(
            collection_name=table,
            points=qm.Batch(ids=ids, vectors=embs),
            wait=False,
        )
    load_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    deadline = time.time() + 3600
    while True:
        info = client.get_collection(table)
        if (info.status == qm.CollectionStatus.GREEN and info.points_count >= rows_n
                and (info.indexed_vectors_count or 0) >= rows_n):
            break
        if time.time() > deadline:
            suite.log(f"[qdrant] waiting index timeout: points={info.points_count} indexed={info.indexed_vectors_count} status={info.status}")
            break
        time.sleep(1.0)
    idx_sec = time.perf_counter() - t1
    client.close()
    return load_sec, idx_sec


def load_milvus_lite(scale: str, table: str, batch_size: int, m: int, ef_c: int, rows_n: int):
    db_path = MILVUS_DIR / f"milvus_{scale}.db"
    for suffix in ["", ".lock"]:
        p = pathlib.Path(str(db_path) + suffix)
        if p.exists():
            p.unlink()
    client = MilvusClient(uri=str(db_path))
    if client.has_collection(table):
        client.drop_collection(table)
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("pk", DataType.INT64, is_primary=True)
    schema.add_field("id", DataType.INT64)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=768)
    index_params = client.prepare_index_params()
    index_params.add_index(field_name="vector", index_type="HNSW", metric_type="COSINE",
                           params={"M": m, "efConstruction": ef_c})
    client.create_collection(collection_name=table, schema=schema, index_params=index_params)
    t0 = time.perf_counter()
    for ids, embs in iter_train_batches(scale, batch_size):
        rows = [{"pk": rid, "id": rid, "vector": emb} for rid, emb in zip(ids, embs)]
        client.insert(collection_name=table, data=rows)
    load_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    deadline = time.time() + 1800
    while True:
        try:
            info = client.describe_index(table, "vector")
            if info.get("state") == "Finished" and int(info.get("indexed_rows", 0)) >= rows_n:
                break
        except Exception:
            pass
        if time.time() > deadline:
            suite.log("[milvus_lite] waiting index timeout")
            break
        time.sleep(1.0)
    idx_sec = time.perf_counter() - t1
    client.close()
    return load_sec, idx_sec


# ---------------------------------------------------------------------------
# queries and benchmark workers
# ---------------------------------------------------------------------------
BENCH_CTX: dict = {}


def open_query_client(engine: str, table: str, ef_search: int):
    if engine == "pgvector":
        conn = pg_connect(PGVECTOR, autocommit=True)
        cur = conn.cursor()
        cur.execute(f"SET hnsw.ef_search = {int(ef_search)}")
        return conn, cur
    if engine == "pgvecto_rs":
        conn = pg_connect(PGVECTO, autocommit=True)
        cur = conn.cursor()
        cur.execute(f"SET vectors.hnsw_ef_search = {int(ef_search)}")
        return conn, cur
    if engine == "qdrant":
        return qdrant_client()
    if engine == "milvus_lite":
        return MilvusClient(uri=str(MILVUS_DIR / f"milvus_{BENCH_CTX['scale']}.db"))
    raise ValueError(engine)


def search_client(engine: str, client_obj, table: str, query, limit: int, ef_search: int) -> list[int]:
    if engine in ("pgvector", "pgvecto_rs"):
        conn, cur = client_obj
        cur.execute(
            sql.SQL("SELECT id FROM public.{} ORDER BY embedding <=> %s::vector LIMIT {}").format(
                sql.Identifier(table), sql.Literal(limit)
            ),
            (query,),
        )
        return [int(r[0]) for r in cur.fetchall()]
    if engine == "qdrant":
        client = client_obj
        pts = client.query_points(
            collection_name=table,
            query=query,
            limit=limit,
            search_params=qm.SearchParams(hnsw_ef=ef_search, exact=False),
            with_payload=False,
            with_vectors=False,
        ).points
        return [int(p.id) for p in pts]
    if engine == "milvus_lite":
        hits = client_obj.search(
            collection_name=table,
            data=[query],
            anns_field="vector",
            limit=limit,
            search_params={"metric_type": "COSINE", "params": {"ef": ef_search}},
        )
        return [int(h["id"]) for h in hits[0]]
    raise ValueError(engine)


def close_client(engine: str, client_obj) -> None:
    try:
        if engine in ("pgvector", "pgvecto_rs"):
            client_obj[1].close()
            client_obj[0].close()
        else:
            client_obj.close()
    except Exception:
        pass


def _query_worker(idx, ready_q, start_evt, result_conn):
    cfg = BENCH_CTX
    engine = cfg["engine"]
    try:
        client_obj = open_query_client(engine, cfg["table"], cfg["ef_search"])
        search_client(engine, client_obj, cfg["table"], cfg["queries"][0], cfg["k"], cfg["ef_search"])
        ready_q.put(idx)
        start_evt.wait()
        queries = cfg["queries"]
        n = len(queries)
        pos = (idx * 997 + 13) % n
        lats = []
        errors = 0
        started = time.perf_counter()
        deadline = started + cfg["duration"]
        while True:
            now = time.perf_counter()
            if now >= deadline:
                break
            t0 = time.perf_counter()
            try:
                search_client(engine, client_obj, cfg["table"], queries[pos], cfg["k"], cfg["ef_search"])
                lats.append(time.perf_counter() - t0)
            except Exception:
                errors += 1
            pos += 1
            if pos >= n:
                pos = 0
        finished = time.perf_counter()
        result_conn.send((idx, len(lats), errors, lats, started, finished))
    except Exception as e:
        try:
            result_conn.send((idx, 0, 1, [], time.perf_counter(), time.perf_counter()))
        except Exception:
            pass
        suite.log(f"worker {idx} failed: {e}")
    finally:
        try:
            close_client(engine, client_obj)
        except Exception:
            pass
        try:
            result_conn.close()
        except Exception:
            pass


def concurrent_bench_engine(engine: str, table: str, scale: str, queries: list,
                            duration: float, concurrency: int, k: int, ef_search: int):
    global BENCH_CTX
    BENCH_CTX = {
        "engine": engine, "table": table, "scale": scale, "queries": queries,
        "duration": duration, "concurrency": concurrency, "k": k, "ef_search": ef_search,
    }
    if engine == "milvus_lite":
        return concurrent_bench_milvus(table, scale, queries, duration, concurrency, k, ef_search)
    ctx = mp.get_context("fork")
    start_evt = ctx.Event()
    ready_q = ctx.Queue()
    procs, conns = [], []
    for i in range(concurrency):
        parent, child = ctx.Pipe(duplex=False)
        p = ctx.Process(target=_query_worker, args=(i, ready_q, start_evt, child))
        p.start()
        procs.append(p)
        conns.append(parent)
    for _ in range(concurrency):
        ready_q.get(timeout=300)
    wall0 = time.perf_counter()
    start_evt.set()
    results = [c.recv() for c in conns]
    wall1 = time.perf_counter()
    for p in procs:
        p.join(timeout=60)
    total = sum(r[1] for r in results)
    errors = sum(r[2] for r in results)
    lats, starts, ends = [], [], []
    for _idx, _cnt, _err, lat, st, en in results:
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
    return {"qps": qps, "latency_avg_ms": avg, "latency_p50_ms": p50,
            "latency_p95_ms": p95, "latency_p99_ms": p99, "errors": errors, "elapsed": elapsed}


def concurrent_bench_milvus(table, scale, queries, duration, concurrency, k, ef_search):
    client_obj = MilvusClient(uri=str(MILVUS_DIR / f"milvus_{scale}.db"))
    results = []
    ready_cnt = 0
    ready_lock = threading.Lock()
    ready_evt = threading.Event()
    start_evt = threading.Event()

    def worker(idx):
        nonlocal ready_cnt
        try:
            search_client("milvus_lite", client_obj, table, queries[0], k, ef_search)
            with ready_lock:
                ready_cnt += 1
                if ready_cnt == concurrency:
                    ready_evt.set()
            start_evt.wait()
            pos = (idx * 997 + 13) % len(queries)
            lats = []
            errors = 0
            started = time.perf_counter()
            deadline = started + duration
            while time.perf_counter() < deadline:
                t0 = time.perf_counter()
                try:
                    search_client("milvus_lite", client_obj, table, queries[pos], k, ef_search)
                    lats.append(time.perf_counter() - t0)
                except Exception:
                    errors += 1
                pos += 1
                if pos >= len(queries):
                    pos = 0
            results.append((idx, len(lats), errors, lats, started, time.perf_counter()))
        except Exception:
            results.append((idx, 0, 1, [], time.perf_counter(), time.perf_counter()))

    threads = [threading.Thread(target=worker, args=(i,), daemon=False) for i in range(concurrency)]
    for t in threads:
        t.start()
    ready_evt.wait(timeout=120)
    start_evt.set()
    for t in threads:
        t.join()
    client_obj.close()
    total = sum(r[1] for r in results)
    errors = sum(r[2] for r in results)
    lats, starts, ends = [], [], []
    for _idx, _cnt, _err, lat, st, en in results:
        lats.extend(lat)
        starts.append(st)
        ends.append(en)
    elapsed = max(ends) - min(starts) if ends else 1e-9
    if lats:
        arr = np.asarray(lats, dtype=np.float64)
        avg = float(arr.mean() * 1000)
        p50 = float(np.percentile(arr, 50) * 1000)
        p95 = float(np.percentile(arr, 95) * 1000)
        p99 = float(np.percentile(arr, 99) * 1000)
    else:
        avg = p50 = p95 = p99 = float("nan")
    qps = total / elapsed if elapsed > 0 else 0.0
    return {"qps": qps, "latency_avg_ms": avg, "latency_p50_ms": p50,
            "latency_p95_ms": p95, "latency_p99_ms": p99, "errors": errors, "elapsed": elapsed}


def recall_chunk(engine, table, queries, gt, indices, k, ef_search):
    conn = open_query_client(engine, table, ef_search)
    vals = []
    errs = 0
    try:
        for qi in indices:
            target = gt[qi][:k]
            if not target:
                continue
            try:
                got = search_client(engine, conn, table, queries[qi], k, ef_search)[:k]
            except Exception:
                got = []
                errs += 1
            vals.append(len(set(got) & set(target)) / len(target))
    finally:
        close_client(engine, conn)
    return (sum(vals) / len(vals) if vals else 0.0), errs


def materialize_queries(engine: str, test_vecs: list[list[float]]):
    if engine in ("pgvector", "pgvecto_rs"):
        return [vec_literal(v) for v in test_vecs]
    return test_vecs


def run_engine_scale(engine: str, scale: str, args):
    test_vecs, gt, rows_n = prepare_scale(scale, args.k)
    queries = materialize_queries(engine, test_vecs)
    table = f"vdb_ext_{engine}_{scale}"
    suite.log(f"[{engine}] loading Cohere {scale} ({table}, rows={rows_n})")
    if engine == "pgvector":
        load_sec, idx_sec = load_pgvector(scale, table, args.load_batch_size, args.m, args.ef_c)
    elif engine == "pgvecto_rs":
        load_sec, idx_sec = load_pgvecto(scale, table, args.load_batch_size, args.m, args.ef_c)
    elif engine == "qdrant":
        load_sec, idx_sec = load_qdrant(scale, table, args.load_batch_size, args.m, args.ef_c, rows_n)
    elif engine == "milvus_lite":
        load_sec, idx_sec = load_milvus_lite(scale, table, args.load_batch_size, args.m, args.ef_c, rows_n)
    else:
        raise ValueError(engine)
    suite.log(f"[{engine}] loaded in {load_sec:.2f}s, index built in {idx_sec:.2f}s")

    n_q = len(queries)
    chunk_size = max(1, n_q // args.repeats)
    for run in range(1, args.repeats + 1):
        res = concurrent_bench_engine(
            engine, table, scale, queries, args.duration, args.concurrency, args.k, args.ef_search
        )
        start = (run - 1) * chunk_size
        end = n_q if run == args.repeats else min(n_q, start + chunk_size)
        rec, rec_err = recall_chunk(engine, table, queries, gt, list(range(start, end)), args.k, args.ef_search)
        row = {
            "engine": engine, "scale": scale, "dataset": "Cohere", "dim": 768, "metric": "cosine",
            "M": args.m, "ef_c": args.ef_c, "ef_search": args.ef_search, "k": args.k,
            "concurrency": args.concurrency, "run": run, "duration_s": args.duration,
            "qps": f"{res['qps']:.4f}",
            "latency_avg_ms": f"{res['latency_avg_ms']:.4f}",
            "latency_p50_ms": f"{res['latency_p50_ms']:.4f}",
            "latency_p95_ms": f"{res['latency_p95_ms']:.4f}",
            "latency_p99_ms": f"{res['latency_p99_ms']:.4f}",
            "recall": f"{rec:.6f}",
            "errors": res["errors"] + rec_err,
            "rows": rows_n, "load_sec": f"{load_sec:.4f}",
            "index_build_sec": f"{idx_sec:.4f}",
            "notes": f"{engine} HNSW M={args.m}, ef_construction/ef_c={args.ef_c}, ef_search={args.ef_search}; "
                     f"recall chunk {run}/{args.repeats}",
        }
        append_raw(row)
        suite.log(f"[{engine}] {scale} run={run}/{args.repeats}: QPS={res['qps']:.1f} "
                  f"p99={res['latency_p99_ms']:.2f}ms recall={rec:.4f} err={res['errors'] + rec_err}")

    # cleanup table/collection
    try:
        if engine == "pgvector":
            conn = pg_connect(PGVECTOR, autocommit=True)
            conn.cursor().execute(sql.SQL("DROP TABLE IF EXISTS public.{}").format(sql.Identifier(table)))
            conn.close()
        elif engine == "pgvecto_rs":
            conn = pg_connect(PGVECTO, autocommit=True)
            conn.cursor().execute(sql.SQL("DROP TABLE IF EXISTS public.{}").format(sql.Identifier(table)))
            conn.close()
        elif engine == "qdrant":
            c = qdrant_client()
            if c.collection_exists(table):
                c.delete_collection(table)
            c.close()
        elif engine == "milvus_lite":
            c = MilvusClient(uri=str(MILVUS_DIR / f"milvus_{scale}.db"))
            if c.has_collection(table):
                c.drop_collection(table)
            c.close()
    except Exception as e:
        suite.log(f"[{engine}] cleanup warning: {e}")


def build_summary():
    if not RAW_CSV.exists():
        return
    rows = list(csv.DictReader(RAW_CSV.open()))
    if not rows:
        return
    group_keys = ["engine", "scale", "dataset", "M", "ef_c", "ef_search", "k", "concurrency"]
    numeric = ["qps", "latency_avg_ms", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
               "recall", "errors", "load_sec", "index_build_sec"]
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
                try:
                    v = float(r.get(col, ""))
                    if not np.isnan(v):
                        vals.append(v)
                except Exception:
                    pass
            out[f"{col}_mean"] = float(np.mean(vals)) if vals else ""
            out[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if vals else "")
        out_rows.append(out)
    out_rows.sort(key=lambda r: (r["engine"], r["scale"]))
    with SUMMARY_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    suite.log(f"wrote summary {SUMMARY_CSV} ({len(out_rows)} rows)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True, choices=["pgvector", "pgvecto_rs", "qdrant", "milvus_lite"])
    parser.add_argument("--scales", default="100k,1m")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--ef-search", type=int, default=100)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--ef-c", type=int, default=100)
    parser.add_argument("--load-batch-size", type=int, default=10000)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suite.log(f"external db suite engine={args.engine} output={OUT_DIR}")
    try:
        for scale in [s.strip() for s in args.scales.split(",") if s.strip()]:
            run_engine_scale(args.engine, scale, args)
    finally:
        build_summary()
        suite.log(f"raw={RAW_CSV} summary={SUMMARY_CSV}")


if __name__ == "__main__":
    main()
