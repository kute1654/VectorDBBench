"""Measure four query phases on an index configured before ingestion."""
import json
import queue
import os
import time
from contextlib import contextmanager, nullcontext
from itertools import product
from threading import Event
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from fair_clients import connect, wait
from vector_plan import MILESTONE_RATES
from vectordb_bench.backend.runner.rate_runner import RatedMultiThreadingInsertRunner


PREFILL_BATCH = 10000


def prepare(db, engine):
    if engine == "ck":
        db.c.command(f"ALTER TABLE {db.t} ADD INDEX vec_idx embedding TYPE "
                     "vector_similarity('hnsw','cosineDistance',768,'f32',32,200) GRANULARITY 100000000")
    elif engine == "ms":
        db.c.command(f"ALTER TABLE {db.t} ADD VECTOR INDEX vec_idx embedding "
                     "TYPE HNSWFLAT('metric_type=Cosine','m=32','ef_c=200')")
    else:
        db.build(32, 200, 0)


def settle(db, engine, n):
    if engine in ("ck", "ms"):
        deadline = time.monotonic() + 7200
        while time.monotonic() < deadline:
            snap = db.merge_snapshot()
            parts = snap["parts"]
            if not isinstance(parts, list) or not isinstance(snap["merges"], list):
                raise RuntimeError(f"Unable to verify static layout: {snap}")
            if len(parts) == 1 and parts[0]["rows"] == n and not snap["merges"]:
                if engine == "ck" and parts[0]["secondary_indices_compressed_bytes"] > 0:
                    return snap
                if engine == "ms" and any(
                    x["status"] == "Built" and x["total_parts"] == x["parts_with_vector_index"] == 1
                    for x in snap["vector_indices"]
                ):
                    return snap
            elif not snap["merges"]:
                db.c.command(f"OPTIMIZE TABLE {db.t} FINAL")
            time.sleep(5)
        raise TimeoutError(f"{engine} did not reach one fully indexed part")
    if engine == "milvus":
        db.c.flush(db.t)
        job = db.c.optimize(db.t, target_size="4GB", timeout=7200)
        if job.status != "success" or job.compaction_id <= 0:
            raise RuntimeError(f"Milvus Force Merge failed: {job}")
        def ready():
            info = db.c.describe_index(db.t, "vec_idx")
            return str(info["state"]) == "Finished" and int(info["indexed_rows"]) >= n
        wait(ready)
        return {"force_merge_job": job.compaction_id, "index": db.c.describe_index(db.t, "vec_idx")}
    if engine == "qdrant":
        wait(lambda: db.c.get_collection(db.t).status == db.mod.CollectionStatus.GREEN)
        info = db.c.get_collection(db.t)
        return {"segments": info.segments_count, "indexed_vectors": info.indexed_vectors_count,
                "points": info.points_count, "optimizer_status": str(info.optimizer_status)}
    row = db.c.execute(
        "SELECT indisready, indisvalid, pg_relation_size(indexrelid) "
        "FROM pg_index WHERE indexrelid = %s::regclass", (db.t + "_idx",),
    ).fetchone()
    if row is None or not all(row[:2]):
        raise RuntimeError("pgvector HNSW index is not ready and valid")
    return {"index_ready": row[0], "index_valid": row[1], "index_bytes": row[2]}


def stream_layout(db, engine):
    if engine == "ms" and os.getenv("MS_INSERT_DIAGNOSTICS"):
        from ms_insert_diagnostics import snapshot
        return snapshot(db)
    params = {"table": db.t}
    where = " WHERE database='default' AND table={table:String}"
    rows = db.c.query("SELECT rows FROM system.parts" + where + " AND active ORDER BY rows",
                      parameters=params).result_rows
    merges = db.c.query("SELECT count() FROM system.merges" + where, parameters=params).result_rows[0][0]
    snapshot = {"part_rows": [row[0] for row in rows], "active_parts": len(rows), "active_merges": merges}
    if engine == "ms":
        snapshot["coverage"] = db.c.query(
            "SELECT status, total_parts, parts_with_vector_index FROM system.vector_indices" + where,
            parameters=params,
        ).result_rows
    return snapshot


@contextmanager
def track_layout(engine, name, folder, rep, rate, k, concurrency):
    stop = Event()
    def sample():
        with connect(engine, name) as observer, (folder / "part_timeline.jsonl").open("a") as out:
            while not stop.is_set():
                snapshot = stream_layout(observer, engine)
                print(json.dumps(dict(engine=engine, rep=rep, rate=rate, k=k,
                                      concurrency=concurrency, monotonic=time.monotonic(), wall_time=time.time(), **snapshot)), file=out, flush=True)
                stop.wait(5)
    with ThreadPoolExecutor(1) as executor:
        future = executor.submit(sample)
        try:
            yield
        finally:
            stop.set()
            future.result()


def run(a, folder, x, labels, q, gt, ctx, worker_init, query, metrics, writer_cls, batches):
    n = len(x)
    halfway, eighty = n // 2, n * 4 // 5
    ef = 200
    concurrencies = (32,) if a.milestone_part_smoke else (8, 16, 32)
    mode = "Strong" if a.engine == "milvus" else None
    diagnostics = a.engine == "ms" and os.getenv("MS_INSERT_DIAGNOSTICS")
    rates = (1000,) if a.milestone_part_smoke else MILESTONE_RATES
    if diagnostics:
        rates = (5000,)
        os.environ["MS_SCAN_SAMPLES"] = str(folder / "scan_samples.jsonl")
    completed = set()
    if a.engine == "pgvector" and a.milestone_fast_prefill and os.getenv("PG_MILESTONE_CHECKPOINT"):
        from pathlib import Path
        previous = Path(os.environ["PG_MILESTONE_CHECKPOINT"])
        groups = {}
        for line in previous.read_text().splitlines():
            row = json.loads(line)
            if (row["engine"], row["m"], row["ef_c"], row["ef_search"], row["fast_prefill"]) != (
                "pgvector", 32, 200, ef, True
            ) or row["batch"] != row["rate"]:
                raise ValueError("Incompatible pgvector milestone checkpoint")
            key = (row["rep"], row["rate"], row["concurrency"], row["k"])
            groups.setdefault(key, []).append(row)
        with (folder / "milestones.jsonl").open("x") as out:
            for key, records in groups.items():
                if [r["phase"] for r in records] == ["50%", "80%", "100%", "static"]:
                    for row in records:
                        print(json.dumps(row), file=out)
                    completed.add(key)
                    print("Reused pgvector", key, previous, flush=True)
    for rep in range(a.repeats):
        order = np.random.default_rng(42 + rep).permutation(n)
        for rate in rates:
            for concurrency, k in product(concurrencies, (10, 100)):
                if (rep + 1, rate, concurrency, k) in completed:
                    continue
                name = f"vdbmilestone_{rep}_{rate}_{concurrency}_{k}"
                print(a.engine, rep + 1, rate, concurrency, k, "create empty index", flush=True)
                with connect(a.engine, name) as db:
                    options = {}
                    if a.engine == "ms":
                        options["min_bytes_to_build_vector_index"] = 16 * 1024**2
                    if a.engine == "qdrant":
                        options["force_graph"] = True
                    db.create(32, 200, **options)
                    try:
                        prepare(db, a.engine)
                        ack = np.full(n, np.inf)
                        # Use the same one-second batch on every engine.
                        batch = rate

                        def insert(start, end):
                            writer = writer_cls(a.engine, name, labels, ack)
                            runner = RatedMultiThreadingInsertRunner(
                                rate, writer, batches(x, order[start:end], batch), batch_size=batch
                            )
                            runner.run_with_rate(queue.Queue())

                        def measure(pool, phase, until=None, writer=None, evidence=None):
                            warm = 10 if phase in ("50%", "static") else 0
                            pending = pool.map_async(
                                query, [(i, ("none", None), ef, warm, 30, mode, "unfiltered", k, 7200)
                                        for i in range(concurrency)], chunksize=1,
                            )
                            barrier.wait(timeout=300)
                            if until:
                                until()
                            before = int(np.isfinite(ack).sum())
                            epoch.value = time.monotonic()
                            barrier.wait(timeout=300)
                            chunks = pending.get(timeout=700)
                            end = epoch.value + warm + 30
                            if phase == "80%" and writer.done():
                                raise RuntimeError("insert finished during the 80% query window")
                            samples = np.concatenate([trace for trace, _ in chunks])
                            start = epoch.value + warm
                            after = int(np.count_nonzero(ack <= end))
                            actual = int(np.count_nonzero((ack >= start) & (ack < end))) / 30
                            row = dict(engine=a.engine, rep=rep + 1, rate=rate, k=k, m=32, ef_c=200,
                                       ef_search=ef, concurrency=concurrency, phase=phase, warm=warm,
                                       rows_before=before, rows_after=after, actual_rate=actual,
                                       ready_evidence=evidence, batch=batch, fast_prefill=a.milestone_fast_prefill,
                                       window_start=start, window_end=end,
                                       **metrics(samples, gt, ack, start))
                            if a.engine in ("ck", "ms"):
                                row["parts_after"] = db.merge_snapshot()
                            with (folder / "milestones.jsonl").open("a") as out:
                                print(json.dumps(row, default=str), file=out)
                            print(a.engine, rep + 1, rate, concurrency, k, phase, before, after, row["qps"], row["recall"], flush=True)

                        tracker = track_layout(a.engine, name, folder, rep + 1, rate, k, concurrency) \
                            if a.engine in ("ck", "ms") else nullcontext()
                        with tracker:
                            if a.milestone_fast_prefill:
                                for offset in range(0, halfway, PREFILL_BATCH):
                                    ids = order[offset:min(offset + PREFILL_BATCH, halfway)]
                                    db.insert(ids.tolist(), x[ids].tolist(), labels[ids].tolist())
                                    ack[ids] = time.monotonic()
                            else:
                                insert(0, halfway)
                            db.verify(halfway)
                            barrier = ctx.Barrier(concurrency + 1)
                            epoch = ctx.Value("d", 0)
                            with ctx.Pool(concurrency, worker_init, (barrier, epoch, a.engine, name, q)) as pool:
                                measure(pool, "50%")
                                with ThreadPoolExecutor(1) as executor:
                                    future = executor.submit(insert, halfway, n)
                                    def wait_for_rows(target):
                                        while np.isfinite(ack).sum() < target:
                                            if future.done():
                                                future.result()
                                                raise RuntimeError(f"Insufficient acknowledged rows at {target}")
                                            time.sleep(0.1)
                                    measure(pool, "80%", until=lambda: wait_for_rows(eighty), writer=future)
                                    measure(pool, "100%", until=lambda: wait_for_rows(n))
                                    future.result()
                                db.verify(n)
                                evidence = settle(db, a.engine, n)
                                measure(pool, "static", evidence=evidence)
                        if diagnostics:
                            from ms_insert_diagnostics import save_merges
                            save_merges(db, folder)
                    finally:
                        db.drop()
