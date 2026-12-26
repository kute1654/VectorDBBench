"""One-million-vector, same-index transport and configuration comparison."""

import argparse
import csv
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager, closing
from threading import BrokenBarrierError

import numpy as np

from fair_clients import ch_vector_literal, connect, literal
from fair_data import files, fingerprint, oracle, read
from serial_job import BINARIES, DATA, PIN, PORTS, RESULTS_ROOT, external, instance
from serial_queue import ROOT, emit

PINNED_OUT = ROOT / "1M协议与配置对照_M32"
SHARED_OUT = ROOT / "1M协议与配置对照_M32_共享32CPU"
TOP100_OUT = ROOT / "1M_Top100_共享32CPU"
TOP_K = int(os.getenv("VDB_TRANSPORT_TOP_K", "10"))
OUT = TOP100_OUT if TOP_K == 100 else SHARED_OUT if os.getenv("VDB_CPU_MODE") == "shared" else PINNED_OUT
TCP = {"ck": 19000, "ms": 19100}
WORKERS = 16
VECTOR_COUNT = 1_000_000
M, EF_C, EF_S = 32, 200, 100
WARM, DURATION, REPEATS = 10, 30, 3
VARIANTS = [
    ("ck", "tcp"),
    ("ms", "tcp"),
    ("milvus", "seal-012"),
    ("milvus", "seal-080"),
    ("qdrant", "rest-grpc"),
    ("pgvector", "buffers-2g"),
    ("pgvector", "buffers-16g"),
    ("pgvector", "buffers-128m"),
]


def fastest_shared_modes():
    with (SHARED_OUT / "汇总.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    return {
        engine: max(
            (r for r in rows if r["engine"] == engine and int(r["rounds"]) == REPEATS and int(r["ef_s"]) == EF_S),
            key=lambda r: float(r["qps"]),
        )
        for engine, _ in VARIANTS
    }


def ch_sql(name, engine, ef, queries):
    result = []
    for query in queries:
        fn = "cosineDistance" if engine == "ck" else f"distance('ef_s={ef}')"
        result.append(f"SELECT id FROM {name} ORDER BY {fn}(embedding,{ch_vector_literal(query, 'cast')}) LIMIT {TOP_K}")
    return result


def pg_inline_queries(name, queries):
    return [
        f"SELECT id, embedding <=> '{literal(q)}'::vector AS dis FROM {name} ORDER BY dis LIMIT {TOP_K}" for q in queries
    ]


@contextmanager
def search_client(engine, name, mode, ef, queries):
    if engine in TCP:
        from clickhouse_driver import Client

        client = Client(
            host="127.0.0.1",
            port=TCP[engine],
            connect_timeout=15,
            send_receive_timeout=120,
        )
        settings = {"max_threads": 9, "use_query_cache": 0}
        if engine == "ck":
            settings.update(hnsw_candidate_list_size_for_search=ef, vector_search_with_rescoring=0)
        sqls = ch_sql(name, engine, ef, queries)
        try:
            yield lambda index: [row[0] for row in client.execute(sqls[index], settings=settings)]
        finally:
            client.disconnect_connection()
        return
    if engine == "qdrant" and mode == "grpc":
        from qdrant_client import QdrantClient, models

        with closing(
            QdrantClient(host="127.0.0.1", port=16333, grpc_port=16334, prefer_grpc=True, timeout=120)
        ) as client:
            yield lambda i: [
                p.id
                for p in client.query_points(
                    name,
                    query=queries[i],
                    limit=TOP_K,
                    with_payload=False,
                    with_vectors=False,
                    search_params=models.SearchParams(hnsw_ef=ef),
                ).points
            ]
        return
    if engine == "pgvector":
        with connect(engine, name) as client:
            conn = client.c
            if mode == "pg-bind-no-prepare-8":
                conn.prepare_threshold = None
            if mode == "pg-inline-8":
                conn.execute(f"SET hnsw.ef_search={ef}")
                sqls = pg_inline_queries(name, queries)

                def search(i):
                    return [row[0] for row in conn.execute(sqls[i], prepare=False)]
            else:
                search = client.searcher(("none", None), ef, queries, top_k=TOP_K)

            def plans():
                return [
                    dict(generic=generic, custom=custom)
                    for generic, custom in conn.execute(
                        "SELECT generic_plans, custom_plans FROM pg_prepared_statements "
                        "WHERE statement LIKE 'SELECT id FROM transport_1m%'"
                    )
                ]

            search.plans = plans
            yield search
        return
    with connect(engine, name) as client:
        opts = {"consistency": mode, "top_k": TOP_K} if engine == "milvus" else {}
        yield client.searcher(("none", None), ef, queries, **opts)


def init_client(barrier, epoch, engine, name, queries, truth):
    global STATE
    STATE = barrier, epoch, engine, name, queries, truth


def count_hits(ids, qids, truth):
    # Encode query ID and neighbor ID together, avoiding a requests × K × K array.
    offsets = np.arange(len(truth), dtype=np.int64) * VECTOR_COUNT
    known = np.sort((offsets[:, None] + truth).ravel())
    encoded = offsets[qids, None] + ids
    positions = np.searchsorted(known, encoded)
    return np.count_nonzero((ids >= 0) & (known[positions.clip(max=len(known) - 1)] == encoded))


def worker(job):
    barrier, epoch, engine, name, queries, truth = STATE
    try:
        idx, mode, ef, concurrency = job
        pos = idx * len(queries) // concurrency
        with search_client(engine, name, mode, ef, queries) as search:
            if not search(pos):
                raise RuntimeError(f"{engine} returned no neighbors during the unfiltered query preflight")
            barrier.wait(timeout=120)
            barrier.wait(timeout=120)
            start = epoch.value + WARM
            stop = start + DURATION
            qids, results, latencies, ends = [], [], [], []
            while (sent := time.monotonic()) < stop:
                ids = search(pos)
                end = time.monotonic()
                if sent >= start:
                    if len(ids) > TOP_K or len(ids) != len(set(ids)) or any(not 0 <= i < VECTOR_COUNT for i in ids):
                        raise ValueError(f"{engine} returned invalid IDs")
                    qids.append(pos)
                    results.append(ids + [-1] * (TOP_K - len(ids)))
                    latencies.append(end - sent)
                    ends.append(end)
                pos = (pos + 1) % len(queries)
            plans = search.plans() if hasattr(search, "plans") else []
        ids = np.asarray(results, dtype=int)
        if not len(ids):
            raise RuntimeError("No requests measured")
        hits = count_hits(ids, qids, truth)
        return latencies, max(ends), int(hits), int((ids[:, -1] == -1).sum()), set(qids), plans
    except BaseException:
        import traceback

        traceback.print_exc()
        barrier.abort()
        raise


def python_point(pool, barrier, epoch, mode, ef, concurrency=WORKERS, plan_path=None):
    pending = pool.map_async(worker, [(i, mode, ef, concurrency) for i in range(concurrency)], chunksize=1)
    try:
        barrier.wait(timeout=120)
        epoch.value = time.monotonic()
        barrier.wait(timeout=120)
    except BrokenBarrierError:
        pending.get(timeout=10)
        raise
    rows = pending.get(timeout=WARM + DURATION + 120)
    if plan_path is not None:
        plan_path.write_text(json.dumps([row[5] for row in rows], indent=2) + "\n")
    lat = np.concatenate([r[0] for r in rows]) * 1000
    elapsed = max(r[1] for r in rows) - epoch.value - WARM
    return dict(
        requests=len(lat),
        qps=len(lat) / elapsed,
        avg_ms=float(lat.mean()),
        p99_ms=float(np.percentile(lat, 99)),
        recall=sum(r[2] for r in rows) / (TOP_K * len(lat)),
        underfill=sum(r[3] for r in rows) / len(lat),
        distinct_queries=len(set.union(*(r[4] for r in rows))),
    )


def cli_point(engine, query_file, block, rep):
    # Settings are attached to the exact same query text in the benchmark SQL file.
    args = [
        str(BINARIES[engine]),
        "benchmark",
        "--host",
        "127.0.0.1",
        "--port",
        str(TCP[engine]),
        "--concurrency",
        str(WORKERS),
        "--timelimit",
        str(DURATION),
        "--delay",
        "0",
        "--iterations",
        "0",
    ]
    for phase in ("warm", "timed"):
        command = args.copy()
        if phase == "warm":
            command[command.index("--timelimit") + 1] = str(WARM)
        with query_file.open("rb") as source, (block / f"cli-{rep}-{phase}.log").open("w") as log:
            subprocess.run(
                command, stdin=source, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=DURATION + 100
            )
    output = (block / f"cli-{rep}-timed.log").read_text()
    qps = re.findall(r"\bQPS:\s*([0-9.eE+\-]+)", output)
    if not qps or not float(qps[-1]) > 0:
        raise ValueError("No successful QPS report from clickhouse benchmark")
    p99 = re.findall(r"^\s*99(?:\.0+)?%\s+([0-9.]+)\s+(sec|ms)", output, re.M)
    return dict(
        requests=None,
        qps=float(qps[-1]),
        avg_ms=None,
        p99_ms=float(p99[-1][0]) * (1000 if p99[-1][1] == "sec" else 1) if p99 else None,
        recall=None,
        underfill=None,
        distinct_queries=None,
    )


def pgbench_point(query_file, block, rep, query_count):
    from psycopg.conninfo import conninfo_to_dict

    cfg = conninfo_to_dict(os.environ["PGVECTOR_DSN"])
    env = {**os.environ, "PGPASSWORD": cfg["password"], "PGOPTIONS": f"-c hnsw.ef_search={EF_S}"}
    args = [
        "/usr/local/pgsql/bin/pgbench",
        "-h",
        cfg["host"],
        "-p",
        cfg["port"],
        "-U",
        cfg["user"],
        "-n",
        "-c",
        "8",
        "-j",
        "8",
        "-M",
        "simple",
        "-f",
        str(query_file),
        "-r",
    ]
    outputs = {}
    for phase, duration in (("warm", WARM), ("timed", DURATION)):
        path = block / f"pgbench-{rep}-{phase}.log"
        with path.open("w") as log:
            subprocess.run(
                [*args, "-T", str(duration), cfg["dbname"]],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=DURATION + 120,
            )
        outputs[phase] = path.read_text()
    output = outputs["timed"]
    failed = re.search(r"^number of failed transactions:\s+(\d+)", output, re.M)
    transactions = re.search(r"^number of transactions actually processed:\s+(\d+)", output, re.M)
    tps = re.search(r"^tps = ([0-9.]+)", output, re.M)
    latency = re.search(r"^latency average = ([0-9.]+) ms", output, re.M)
    if (failed and int(failed[1])) or not transactions or not tps or int(transactions[1]) == 0:
        raise RuntimeError(f"No valid pgbench run: {block}")
    if latency and float(latency[1]) > 0:
        (block / f"pgbench-{rep}-历史公式.json").write_text(
            json.dumps(
                {
                    "tps_reported_qps": float(tps[1]) * query_count,
                    "latency_formula_qps": 8000 * query_count / float(latency[1]),
                    "queries_per_script": query_count,
                    "completed_scripts": int(transactions[1]),
                },
                indent=2,
            )
            + "\n"
        )
    return dict(
        requests=int(transactions[1]) * query_count,
        qps=float(tps[1]) * query_count,
        avg_ms=None,
        p99_ms=None,
        recall=None,
        underfill=None,
        distinct_queries=None,
    )


def pg_io(db):
    keys = ("read_ops", "read_bytes", "shared_hits", "evictions")
    values = db.c.execute(
        "SELECT coalesce(sum(reads),0), coalesce(sum(read_bytes),0), coalesce(sum(hits),0), "
        "coalesce(sum(evictions),0) FROM pg_stat_io "
        "WHERE backend_type='client backend' AND object='relation'"
    ).fetchone()
    return dict(zip(keys, map(int, values), strict=True))


def run_client(block, engine, variant, version):
    cpu_layout = json.loads(subprocess.check_output([PIN, "layout"]))
    actual_cpus = sorted(os.sched_getaffinity(0))
    if actual_cpus != cpu_layout["client"]:
        raise RuntimeError(f"Unexpected client CPU affinity: {actual_cpus}")
    paths = files("1m")
    digest = fingerprint(paths)
    x, y, q = read("1m")
    truth = oracle(RESULTS_ROOT / "fair_cache", "1m", digest, x, y, q)["none"][:, :TOP_K]
    if truth.shape != (len(q), TOP_K) or (truth < 0).any():
        raise ValueError(f"Incomplete exact ground truth for top {TOP_K}")
    queries = q.tolist()
    name = "transport_1m"
    with connect(engine, name) as db:
        db.create(M, EF_C)
        started = time.monotonic()
        order = np.random.default_rng(42).permutation(len(x))
        for end in range(0, len(x), 1000):
            ix = order[end : end + 1000]
            db.insert(ix.tolist(), x[ix].tolist(), y[ix].tolist())
        load_s = time.monotonic() - started
        print(f"{engine} {variant}: loaded in {load_s:.1f}s, building HNSW", flush=True)
        index_s, index_bytes = db.build(M, EF_C, len(x))
        db.verify(len(x))
        evidence = dict(
            sha256=digest,
            version=version,
            cpu_mode=os.getenv("VDB_CPU_MODE", "split"),
            client_cpus=actual_cpus,
            server_cpus=cpu_layout["db"],
            m=M,
            ef_c=EF_C,
            ef_s=EF_S,
            top_k=TOP_K,
            load_s=load_s,
            index_s=index_s,
            index_bytes=index_bytes,
        )
        if engine in TCP:
            evidence["active_parts"] = db.index_layout()
        elif engine == "milvus":
            from pymilvus import utility

            segments = utility.get_query_segment_info(name, using=db.c._using)
            evidence["segments"] = [dict(id=str(s.segmentID), rows=s.num_rows) for s in segments]
        elif engine == "qdrant":
            evidence["segments"] = db.c.get_collection(name).segments_count
        else:
            evidence["pg"] = db.cache_evidence(queries[0], EF_S, top_k=TOP_K)
            rtt = []
            for _ in range(32):
                start = time.perf_counter()
                db.c.execute("SELECT 1", prepare=False).fetchone()
                rtt.append((time.perf_counter() - start) * 1000)
            evidence["pg"]["select1_roundtrip_median_ms"] = float(np.median(rtt))
        (block / "配置与索引.json").write_text(json.dumps(evidence, indent=2, default=str) + "\n")
        print(f"{engine} {variant}: built in {index_s:.1f}s, querying", flush=True)
        if engine in TCP:
            query_file = block / "查询.sql"
            settings = " SETTINGS max_threads=9, use_query_cache=0"
            if engine == "ck":
                settings += f", hnsw_candidate_list_size_for_search={EF_S}, vector_search_with_rescoring=0"
            query_file.write_text("".join(sql + settings + "\n" for sql in ch_sql(name, engine, EF_S, queries)))
        elif engine == "milvus":
            variant_modes = ["Session"]
        elif engine == "qdrant":
            variant_modes = ["http", "grpc"]
        else:
            variant_modes = ["pg-bind-16", "pg-bind-8", "pg-bind-no-prepare-8", "pg-inline-8", "pgbench-simple-8"]
            if variant == "buffers-128m":
                variant_modes = ["pg-bind-16", "pg-bind-8"]
            query_file = block / "pgbench-查询.sql"
            query_file.write_text("".join(sql + ";\n" for sql in pg_inline_queries(name, queries)))
        if TOP_K == 100:
            fastest = fastest_shared_modes()[engine]["mode"]
            points = [("python-tcp", EF_S), (fastest, EF_S)] if fastest == "clickhouse benchmark" else [(fastest, EF_S)]
        else:
            points = [("python-tcp", EF_S), ("clickhouse benchmark", EF_S)] if engine in TCP else [
                (mode, EF_S) for mode in variant_modes
            ]
            if engine == "milvus":
                points.extend([("Bounded", EF_S), ("Strong", EF_S)])
        del x, y, order
        ctx = mp.get_context("spawn")
        rows = []
        with ExitStack() as stack:
            pools = {}
            for concurrency in sorted({8 if mode.endswith("-8") else WORKERS for mode, _ in points}):
                barrier, epoch = ctx.Barrier(concurrency + 1), ctx.Value("d", 0)
                pool = stack.enter_context(
                    ctx.Pool(concurrency, init_client, (barrier, epoch, engine, name, queries, truth))
                )
                pools[concurrency] = pool, barrier, epoch
            for rep in range(REPEATS):
                offset = rep % len(points)
                for mode, ef in points[offset:] + points[:offset]:
                    if engine == "pgvector":
                        before = pg_io(db)
                    concurrency = 8 if engine == "pgvector" and mode.endswith("-8") else WORKERS
                    if mode == "clickhouse benchmark":
                        data = cli_point(engine, query_file, block, rep)
                    elif mode == "pgbench-simple-8":
                        data = pgbench_point(query_file, block, rep, len(queries))
                    else:
                        plan_path = block / f"pg-plans-{rep + 1}-{mode}.json" if engine == "pgvector" else None
                        data = python_point(*pools[concurrency], mode, ef, concurrency, plan_path)
                    if engine == "pgvector":
                        after = pg_io(db)
                        (block / f"pg_io-{rep + 1}-{mode}-{ef}.json").write_text(
                            json.dumps(
                                dict(before=before, after=after, delta={k: after[k] - before[k] for k in before}),
                                indent=2,
                                default=str,
                            )
                            + "\n"
                        )
                    row = dict(
                        engine=engine, variant=variant, mode=mode, ef_s=ef, concurrency=concurrency, rep=rep + 1, **data
                    )
                    rows.append(row)
                    emit(block / "逐轮.csv", rows)
                    publish()
                    print(row, flush=True)
        (block / "complete").touch()


@contextmanager
def serve_variant(engine, tmp, log_dir):
    if engine in TCP:
        db_cpus = json.loads(subprocess.check_output([PIN, "layout"]))["db"]
        with instance(engine, tmp / "server", PORTS[engine], db_cpus, tcp_port=TCP[engine]) as pid:
            try:
                yield pid, subprocess.check_output([BINARIES[engine], "client", "--version"], text=True).strip()
            finally:
                import shutil

                shutil.copyfile(tmp / "server/server.log", log_dir / "server.log")
    else:
        with external(engine, tmp, log_dir) as result:
            yield result


def publish():
    from statistics import median

    summaries, pairs = [], []
    for engine, variant in VARIANTS:
        block = OUT / f"{engine}_{variant}"
        if not (block / "逐轮.csv").is_file():
            continue
        with (block / "逐轮.csv").open(encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        for mode, ef in dict.fromkeys((r["mode"], r["ef_s"]) for r in rows):
            group = [r for r in rows if (r["mode"], r["ef_s"]) == (mode, ef)]
            result = dict(engine=engine, variant=variant, mode=mode, ef_s=ef, rounds=len(group))
            for metric in ("qps", "avg_ms", "p99_ms", "recall", "underfill"):
                values = [float(r[metric]) for r in group if r[metric]]
                result[metric] = median(values) if values else None
            summaries.append(result)
        if engine in TCP:
            for rep in range(1, REPEATS + 1):
                group = {r["mode"]: r for r in rows if int(r["rep"]) == rep}
                if {"python-tcp", "clickhouse benchmark"} <= group.keys():
                    py, cli = (float(group[mode]["qps"]) for mode in ("python-tcp", "clickhouse benchmark"))
                    pairs.append(
                        dict(
                            engine=engine,
                            rep=rep,
                            python_tcp_qps=py,
                            cli_qps=cli,
                            cli_vs_python_pct=100 * (cli / py - 1),
                            recall_python=float(group["python-tcp"]["recall"]),
                        )
                    )
    if summaries:
        emit(OUT / "汇总.csv", summaries)
    if pairs:
        emit(OUT / "TCP配对差异.csv", pairs)
    if TOP_K == 100:
        publish_top100_comparison(summaries)
        return
    comparisons = []
    grouped = {(r["engine"], r["variant"], r["mode"], r["ef_s"]): r for r in summaries}
    designs = (
        ("milvus", "seal-012", "Session", "seal-080", "Session", "封段比例"),
        ("milvus", "seal-012", "Session", "seal-012", "Strong", "一致性"),
        ("milvus", "seal-012", "Session", "seal-012", "Bounded", "一致性"),
        ("pgvector", "buffers-2g", "pg-bind-16", "buffers-16g", "pg-bind-16", "共享缓冲区"),
        ("pgvector", "buffers-128m", "pg-bind-16", "buffers-2g", "pg-bind-16", "历史缓冲区"),
        ("pgvector", "buffers-128m", "pg-bind-16", "buffers-16g", "pg-bind-16", "历史缓冲区"),
        ("pgvector", "buffers-2g", "pg-bind-8", "buffers-2g", "pg-bind-16", "并发"),
        ("pgvector", "buffers-2g", "pg-bind-8", "buffers-2g", "pg-bind-no-prepare-8", "自动预备语句"),
        ("pgvector", "buffers-2g", "pg-bind-8", "buffers-2g", "pg-inline-8", "SQL及响应形态"),
        ("pgvector", "buffers-2g", "pg-inline-8", "buffers-2g", "pgbench-simple-8", "客户端"),
        ("pgvector", "buffers-16g", "pg-inline-8", "buffers-16g", "pgbench-simple-8", "客户端"),
        ("qdrant", "rest-grpc", "http", "rest-grpc", "grpc", "客户端协议"),
    )
    for engine, base, base_mode, other, other_mode, factor in designs:
        for ef in (str(EF_S),):
            a = grouped.get((engine, base, base_mode, ef))
            b = grouped.get((engine, other, other_mode, ef))
            if a is None or b is None:
                continue
            comparisons.append(
                dict(
                    engine=engine,
                    factor=factor,
                    ef_s=ef,
                    baseline=f"{base}/{base_mode}",
                    comparison=f"{other}/{other_mode}",
                    baseline_rounds=a["rounds"],
                    comparison_rounds=b["rounds"],
                    baseline_qps=a["qps"],
                    comparison_qps=b["qps"],
                    qps_change_pct=100 * (b["qps"] / a["qps"] - 1),
                    baseline_recall=a["recall"],
                    comparison_recall=b["recall"],
                    recall_change_pp=100 * (b["recall"] - a["recall"])
                    if a["recall"] is not None and b["recall"] is not None
                    else None,
                )
            )
    if comparisons:
        emit(OUT / "配置差异.csv", comparisons)
    if OUT == SHARED_OUT and summaries:
        publish_cpu_comparison(summaries)


def publish_top100_comparison(summaries):
    fastest = fastest_shared_modes()
    grouped = {(r["engine"], r["mode"]): r for r in summaries}
    rows = []
    for engine, previous in fastest.items():
        mode = previous["mode"]
        row = grouped.get((engine, mode))
        if row is None:
            continue
        block = f"{engine}_{row['variant']}"
        baseline = json.loads((SHARED_OUT / block / "配置与索引.json").read_text())
        current = json.loads((OUT / block / "配置与索引.json").read_text())
        compared_keys = ("sha256", "version", "m", "ef_c", "ef_s", "cpu_mode", "client_cpus", "server_cpus")
        if any(baseline[k] != current[k] for k in compared_keys):
            raise ValueError(f"Top10 and Top100 inputs differ for {block}")
        details = grouped.get((engine, "python-tcp"), row)
        rows.append(dict(
            engine=engine,
            variant=row["variant"],
            mode=mode,
            rounds=row["rounds"],
            top10_qps=float(previous["qps"]),
            top100_qps=row["qps"],
            qps_change_pct=100 * (row["qps"] / float(previous["qps"]) - 1),
            top100_p99_ms=row["p99_ms"],
            quality_mode=details["mode"],
            quality_rounds=details["rounds"],
            quality_qps=details["qps"],
            quality_avg_ms=details["avg_ms"],
            quality_p99_ms=details["p99_ms"],
            recall_at_100=details["recall"],
            underfill=details["underfill"],
        ))
    if rows:
        emit(OUT / "最高QPS模式_Top10与Top100对比.csv", rows)


def publish_cpu_comparison(shared):
    with (PINNED_OUT / "汇总.csv").open(encoding="utf-8-sig") as file:
        pinned = {(row["engine"], row["variant"], row["mode"], row["ef_s"]): row for row in csv.DictReader(file)}
    rows = []
    checked = set()
    for row in shared:
        engine, variant, mode, ef = (row[k] for k in ("engine", "variant", "mode", "ef_s"))
        baseline = pinned.get((engine, variant, mode, str(ef)))
        if baseline is None:
            continue
        block = f"{engine}_{variant}"
        if block not in checked:
            a = json.loads((PINNED_OUT / block / "配置与索引.json").read_text())
            b = json.loads((SHARED_OUT / block / "配置与索引.json").read_text())
            if any(a[k] != b[k] for k in ("sha256", "version", "m", "ef_c", "ef_s")):
                raise ValueError(f"CPU comparison inputs differ for {block}")
            checked.add(block)
        pinned_qps = float(baseline["qps"])
        rows.append(
            dict(
                engine=engine,
                variant=variant,
                mode=mode,
                ef_s=ef,
                pinned_rounds=int(baseline["rounds"]),
                shared_rounds=row["rounds"],
                pinned_qps=pinned_qps,
                shared_qps=row["qps"],
                shared_vs_pinned_pct=100 * (row["qps"] / pinned_qps - 1),
                pinned_recall=baseline["recall"],
                shared_recall=row["recall"],
                pinned_p99_ms=baseline["p99_ms"],
                shared_p99_ms=row["p99_ms"],
            )
        )
    if rows:
        emit(SHARED_OUT / "与分开绑核对比.csv", rows)


def main(selected, selected_variants=None):
    OUT.mkdir(exist_ok=True, parents=True)
    fastest = fastest_shared_modes() if TOP_K == 100 else {}
    env = dict(
        DATASET_LOCAL_DIR="/home/datasets/vectordb_bench",
        RESULTS_LOCAL_DIR=str(RESULTS_ROOT),
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
    )
    os.environ.update(env)
    with (ROOT / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for engine, variant in VARIANTS:
            if selected and engine not in selected:
                continue
            if selected_variants and variant not in selected_variants:
                continue
            if fastest and variant != fastest[engine]["variant"]:
                continue
            block = OUT / f"{engine}_{variant}"
            block.mkdir(exist_ok=True)
            if (block / "complete").is_file():
                publish()
                continue
            os.environ.pop("VDB_MILVUS_SEAL_PROPORTION", None)
            if engine == "milvus":
                os.environ["VDB_MILVUS_SEAL_PROPORTION"] = "0.12" if variant.endswith("012") else "0.80"
            if engine == "pgvector":
                os.environ["VDB_PG_SHARED_BUFFERS_MIB"] = str(
                    {"buffers-128m": 128, "buffers-2g": 2048, "buffers-16g": 16384}[variant]
                )
            print(f"{engine} {variant} · {block / 'client.log'}", flush=True)
            with tempfile.TemporaryDirectory(dir=DATA, prefix="transport_") as work:
                tmp = Path(work)
                tmp.chmod(0o755)
                with serve_variant(engine, tmp, block) as (_, version), (block / "client.log").open("w") as log:
                    subprocess.run(
                        [
                            PIN,
                            "client",
                            sys.executable,
                            "-u",
                            __file__,
                            "--worker",
                            str(block),
                            engine,
                            variant,
                            version,
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            publish()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        run_client(Path(sys.argv[2]), *sys.argv[3:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--engine", nargs="+", choices=sorted({e for e, _ in VARIANTS}))
        parser.add_argument("--variant", nargs="+", choices=[variant for _, variant in VARIANTS])
        parser.add_argument("--cpu-mode", choices=["split", "shared"], default="split")
        parser.add_argument("--top-k", type=int, choices=[10, 100], default=10)
        args = parser.parse_args()
        if args.top_k == 100 and args.cpu_mode != "shared":
            parser.error("--top-k 100 uses the fastest modes from the shared-CPU baseline")
        TOP_K = args.top_k
        os.environ["VDB_CPU_MODE"] = args.cpu_mode
        os.environ["VDB_TRANSPORT_TOP_K"] = str(TOP_K)
        OUT = TOP100_OUT if TOP_K == 100 else SHARED_OUT if args.cpu_mode == "shared" else PINNED_OUT
        main(args.engine, args.variant)
