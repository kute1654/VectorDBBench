"""Plan, validate and run isolated VectorDBBench experiment cells."""

import sys
import argparse
import importlib
from urllib.parse import urlparse
import csv
import fcntl
import json
import multiprocessing as mp
import os
import platform
import queue
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from pathlib import Path
import numpy as np
from fair_clients import CH_SQL_FORMS, CLIENTS, connect
from fair_data import SIZES, files, filters, fingerprint, oracle, read, targets
import vector_plan
from vectordb_bench import config
from vectordb_bench.backend.runner.rate_runner import RatedMultiThreadingInsertRunner

ROOT = Path(config.RESULTS_LOCAL_DIR)
BASE = (16, 100, 100)
RATES = {"100k": 500, "1m": 2000, "10m": 2000}
GRID = [(m, ec, ef) for m in (8, 16, 24, 32, 48, 64) for ec in (128, 256) for ef in (16, 32, 64, 100, 128, 256, 512)]


def plan(scale, engine, experiments, baseline=BASE):
    keys = list(filters(SIZES[scale]))[1:] if scale in SIZES else []
    if engine == "pinecone_local" and scale != "100k":
        return
    managed = engine in ("pinecone", "pinecone_local")
    fixed = (None, None, None) if managed else baseline
    for exp in experiments:
        if exp == 2 and scale == "10m" or exp != 2 and scale == "full":
            continue
        if exp == 2:
            if engine in ("ck", "ms", "msdb"):
                yield (exp, "text", None, None, None)
        elif exp == 1:
            for params in [fixed] if managed else [baseline, *GRID]:
                yield (exp, "none", *params)
        elif exp in (3, 5):
            for key in keys:
                yield (exp, key, *fixed)
        elif exp == 4:
            yield (exp, "none", *fixed)
        else:
            raise ValueError(exp)


def selected(a, scale, engine):
    if getattr(a, "m_curve", False):
        if a.experiments != [1] or engine in ("pinecone", "pinecone_local") or a.baseline:
            raise ValueError("M curve requires experiment 1 alone and a tunable engine")
        for m in (16, 32, 64):
            if (not a.m or m in a.m) and (not a.only or "none" in a.only):
                for ec in (128, 256):
                    if not a.ef_c or ec in a.ef_c:
                        yield (1, "none", m, ec, 100)
        return
    baseline = (BASE[0], getattr(a, "baseline_ef_c", BASE[1]), BASE[2])
    for cell in plan(scale, engine, a.experiments, baseline):
        exp, key, m, ec, ef = cell
        if a.only and key not in a.only:
            continue
        if a.m and m not in a.m:
            continue
        if a.ef_c and ec not in a.ef_c:
            continue
        if a.baseline and exp == 1 and cell[2:] != baseline and engine not in ("pinecone", "pinecone_local"):
            continue
        yield cell


def groups(cells):
    result = {}
    for exp, key, m, ec, ef in cells:
        # A static build can serve many queries. Streaming never inherits state.
        build = (m, ec, key if exp in (4, 5) else None)
        result.setdefault(build, []).append((exp, key, ef))
    return result


class Writer:
    thread_safe = True

    def __init__(self, engine, name, labels, ack):
        self.engine, self.name, self.labels, self.ack = engine, name, labels, ack
        self.commits = []

    def init(self):
        return nullcontext()

    def insert_embeddings(self, emb, metadata):
        # Never retry an ambiguous commit. Every ID belongs to one batch.
        with connect(self.engine, self.name) as client:
            client.insert(metadata, emb, self.labels[metadata].tolist())
            now = time.monotonic()
            self.ack[metadata] = now
            self.commits.append((now, len(metadata)))
        return len(metadata), None


def batches(x, order, size):
    import pandas as pd

    for start in range(0, len(order), size):
        ix = order[start : start + size]
        yield pd.DataFrame({"id": ix, "emb": list(x[ix])})


def worker_init(barrier, epoch, engine, name, q):
    global STATE
    STATE = barrier, epoch, engine, name, q.tolist()


def query(job):
    idx, pred, ef, warm, duration, mode, strategy, top_k, *timeouts = job
    barrier, epoch, engine, name, q = STATE
    try:
        with ExitStack() as stack:
            config = {"prefer_grpc": True} if engine == "qdrant" and strategy else {}
            c = stack.enter_context(connect(engine, name, **config))
            options = {}
            if engine == "milvus":
                options["consistency"] = mode
            elif engine in ("ck", "ms") and mode is not None:
                options["sql_form"] = mode
            elif engine == "pinecone_local":
                options["connection"] = mode
            if strategy is not None:
                options.update(filter_strategy=strategy, top_k=top_k)
                if engine in ("ck", "ms") and "FAIR_NATIVE_PORT" in os.environ:
                    from clickhouse_driver import Client

                    native = Client(
                        host="127.0.0.1", port=int(os.environ["FAIR_NATIVE_PORT"]),
                        connect_timeout=15, send_receive_timeout=120,
                    )
                    stack.callback(native.disconnect_connection)
                    options["native"] = native
                    if ef is not None:
                        options["fetch"] = min(ef, top_k * vector_plan.POSTFILTER_MULTIPLIER)
                    if engine == "ms":
                        options["check_plan"] = idx == 0
                elif engine == "pgvector":
                    options["check_plan"] = idx == 0
            search = c.searcher(pred, ef, q, **options)
            pos = (
                (idx * len(q) // (barrier.parties - 1) + 13) if os.getenv("FAIR_SPREAD") == "1" else (idx * 997 + 13)
            ) % len(q)
            search(pos)
            barrier.wait(timeout=300)
            barrier.wait(timeout=timeouts[0] if timeouts else 300)
            start = epoch.value + warm
            stop = start + duration
            samples = []
            while True:
                now = time.monotonic()
                if now >= stop:
                    break
                ids = search(pos)
                end = time.monotonic()
                if now >= start:
                    if len(ids) > top_k or len(set(ids)) != len(ids):
                        raise ValueError("invalid result IDs")
                    samples.append((now, end, pos, *ids, *([-1] * (top_k - len(ids)))))
                pos = (pos + 1) % len(q)
            if not samples:
                raise RuntimeError("worker completed no timed requests")
            return np.asarray(samples, dtype="f8"), getattr(c, "reconnects", 0)
    except BaseException:
        barrier.abort()
        raise


def metrics(samples, gt, ack, start, eligible_ids=None):
    hits = short = total = 0
    top_k = samples.shape[1] - 3
    visible_at = np.sort(ack[eligible_ids]) if eligible_ids is not None else None
    for chunk in np.array_split(samples, 1 + len(samples) // 10000):
        ids = chunk[:, 3:].astype("i8")
        query_ids = chunk[:, 2].astype(int)
        if visible_at is None:
            ref = targets(gt, ack, query_ids, chunk[:, 0], k=top_k)
            expected = np.full(len(chunk), top_k)
            rows, neighbors = np.repeat(np.arange(len(chunk)), top_k), ref.ravel()
        else:
            candidates = gt[query_ids]
            expected = np.minimum(top_k, np.searchsorted(visible_at, chunk[:, 0], side="right"))
            visible = (candidates >= 0) & (ack[candidates] <= chunk[:, 0, None])
            if (visible.sum(axis=1) < expected).any():
                raise ValueError("Insufficient exact ground truth for acknowledged rows")
            rows, cols = np.where(visible & (visible.cumsum(axis=1) <= expected[:, None]))
            neighbors = candidates[rows, cols]
        # Match IDs within a request without broadcasting K × K comparisons.
        stride = len(ack)
        keys = np.sort(rows * stride + neighbors)
        measured = np.arange(len(chunk))[:, None] * stride + ids
        if len(keys):
            pos = np.searchsorted(keys, measured)
            hits += int(np.count_nonzero((ids >= 0) & (keys[pos.clip(max=len(keys) - 1)] == measured)))
        short += int(((ids >= 0).sum(axis=1) < expected).sum())
        total += int(expected.sum())
    if not total:
        raise ValueError("No visible ground-truth neighbors")
    lat = (samples[:, 1] - samples[:, 0]) * 1000
    return dict(
        requests=len(lat),
        elapsed=samples[:, 1].max() - start,
        qps=len(lat) / (samples[:, 1].max() - start),
        recall=hits / total,
        avg_ms=lat.mean(),
        p99_ms=np.percentile(lat, 99),
        underfill=short / len(lat),
    )


def policy(a):
    info = dict(
        host=platform.node(), client_cpus=sorted(os.sched_getaffinity(0)),
        tier="smoke" if getattr(a, "quick_smoke", False) else a.tier,
    )
    if os.getenv("FAIR_SPREAD") == "1":
        info["query_start"] = "evenly_spaced"
    if a.tier in ("controlled", "pinned"):
        if a.engine == "pinecone":
            raise ValueError("hosted service must use online tier")
        if not a.profile:
            raise ValueError("controlled tier requires --profile")
        spec = json.loads(Path(a.profile).read_text())
        if a.engine in ("pgvector", "pgvecto_rs"):
            from psycopg.conninfo import conninfo_to_dict

            dsn = conninfo_to_dict(os.environ[a.engine.upper() + "_DSN"])
            host = dsn.get("hostaddr") or dsn.get("host")
        elif a.engine in ("milvus", "qdrant"):
            host = urlparse(
                os.getenv("MILVUS_URI" if a.engine == "milvus" else "QDRANT_URL", "http://127.0.0.1")
            ).hostname
        else:
            host = "127.0.0.1"
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("controlled service must be on loopback")
        if (
            not spec["storage"]
            or not spec["version"]
            or (a.tier == "controlled" and not spec["exclusive"])
            or not spec["local"]
        ):
            raise ValueError("dedicated local deployment required")
        cpus = set(spec["server_cpus"])
        cpu_mode = spec.get("cpu_mode", "split")
        if cpu_mode == "shared":
            if a.tier != "pinned" or cpus != set(info["client_cpus"]) or not cpus:
                raise ValueError("Shared CPU protocol requires identical nonempty CPU masks")
            info["cpu_mode"] = cpu_mode
        elif cpu_mode != "split" or cpus.intersection(info["client_cpus"]) or not cpus:
            raise ValueError("CPU overlap")
        if not spec["server_pids"] or (a.tier == "controlled" and spec["ram_gib"] <= 0):
            raise ValueError("missing server budget")
        for pid in spec["server_pids"]:
            proc = Path("/proc") / str(int(pid))
            group = (proc / "cgroup").read_text().split("0::")[-1].strip()
            cg = Path("/sys/fs/cgroup") / group.lstrip("/")
            if a.tier == "pinned":
                info["memory_max"] = (cg / "memory.max").read_text().strip()
                if info["client_cpus"] != spec["client_cpus"]:
                    raise ValueError("client CPU mask mismatch")
            elif (cg / "memory.max").read_text().strip() != str(spec["ram_gib"] * 2**30):
                raise ValueError("cgroup v2 memory.max mismatch")
            for task in (proc / "task").iterdir():
                try:
                    if not os.sched_getaffinity(int(task.name)) <= cpus:
                        raise ValueError("server task outside CPU budget")
                except ProcessLookupError:
                    continue
            quota = (cg / "cpu.max").read_text().strip()
            if "cpu_max" in info and info["cpu_max"] != quota:
                raise ValueError("mixed CPU quotas")
            info["cpu_max"] = quota
            if set(os.sched_getaffinity(int(pid))) != cpus:
                raise ValueError("server CPU mask mismatch")
            if info.get("group", group) != group:
                raise ValueError("all server processes must share the same cgroup")
            info["group"] = group
        info.pop("group")
        info.update({k: spec[k] for k in ("server_cpus", "storage", "ram_gib")})
    elif a.tier == "online":
        if not a.profile:
            raise ValueError("set --profile with service version, region and instance")
        spec = json.loads(Path(a.profile).read_text())
        if not spec["version"] or not spec["region"] or not spec["instance"]:
            raise ValueError("incomplete service profile")
        if a.engine == "pinecone" and spec.get("metric") != "cosine":
            raise ValueError("cosine index required")
        info.update({k: spec[k] for k in ("region", "instance")})
    return info


def read_modes(a):
    if getattr(a, "ch_sql_forms", None):
        if a.engine not in ("ck", "ms") or a.experiments != [1] or len(set(a.ch_sql_forms)) != len(a.ch_sql_forms):
            raise ValueError("--ch-sql-forms requires unique forms and a CK/MS unfiltered experiment")
        return a.ch_sql_forms
    if a.milvus_consistency and a.engine != "milvus":
        raise ValueError("--milvus-consistency requires milvus")
    if a.pinecone_local_connection and a.engine != "pinecone_local":
        raise ValueError("--pinecone-local-connection requires pinecone_local")
    if a.engine == "milvus":
        modes = a.milvus_consistency or ["Strong"]
    elif a.engine == "pinecone_local":
        modes = a.pinecone_local_connection or ["close"]
    else:
        return [None]
    if len(set(modes)) != len(modes):
        raise ValueError("duplicate read modes")
    if set(a.experiments) & {4, 5} and (len(modes) > 1 or (a.engine == "milvus" and modes != ["Strong"])):
        raise ValueError("streaming requires a single read mode and Strong for Milvus")
    return modes


def execute(a, scale, folder):
    n = SIZES[scale]
    digest = fingerprint(files(scale))
    x, labels, q = read(scale)
    width = 400 if a.fixed_hnsw and set(a.experiments) & {4, 5} else 100
    gt = oracle(ROOT / "fair_cache", scale, digest, x, labels, q, width=width)
    if a.action == "prepare":
        print(scale, len(gt), "oracles", digest, flush=True)
        return
    if a.insert_milestones:
        from insert_milestones import run

        return run(a, folder, x, labels, q, gt["none"], mp.get_context("spawn"),
                   worker_init, query, metrics, Writer, batches)
    sweep = a.fixed_hnsw
    if sweep:
        cases = [
            cell for cell in vector_plan.matrix(scale, a.engine, a.experiments)
            if not a.only or cell[1] in a.only
        ]
        if a.ms_flat_probe or a.ms_row_scan_probe:
            probe_strategy = "pre_flat" if a.ms_flat_probe else "pre_row_scan"
            cases = [
                (exp, key, None, None, None, probe_strategy)
                for exp, key, _, _, _, strategy in cases if strategy == "in_traversal"
            ]
        grouped = vector_plan.build_groups(cases)
    else:
        cases = list(selected(a, scale, a.engine))
        grouped = {build: [(*job, None) for job in jobs] for build, jobs in groups(cases).items()}
    if not cases:
        raise ValueError("no matching cases")
    concurrencies = (a.concurrency_grid or vector_plan.CONCURRENCIES) if sweep else (a.concurrency,)
    top_ks = (a.top_k_grid or vector_plan.TOP_K) if sweep else (10,)
    predicates = filters(n)
    rate = a.rate or RATES[scale]
    window_seconds = a.duration + a.warm + 2
    stream_windows = max((len(jobs) for (_, _, stream), jobs in grouped.items() if stream is not None), default=0)
    if stream_windows:
        ceiling = (n - n // 2) // (window_seconds * stream_windows)
        if sweep and a.rate is None:
            rate = min(rate, ceiling) // a.batch * a.batch
        if rate <= 0 or rate % a.batch or rate > ceiling:
            raise ValueError("rate must be divisible by batch and all windows must fit in the remaining rows")
    ctx = mp.get_context("spawn")
    static_sweep = sweep and not set(a.experiments) & {4, 5}
    for rep in range(1 if static_sweep else a.repeats):
        order = np.random.default_rng(42 + rep).permutation(n)
        builds = [
            (m, ec, stream, cs, ks, jobs)
            for (m, ec, stream), jobs in grouped.items()
            for cs, ks in (
                [((c,), (k,)) for c in concurrencies for k in top_ks]
                if stream else [(concurrencies, top_ks)]
            )
        ]
        np.random.default_rng(rep).shuffle(builds)
        for m, ec, stream, cs, ks, jobs in builds:
            env = policy(a)
            name = "vdbfair_" + uuid.uuid4().hex[:16]
            print(scale, rep, name, m, ec, stream, flush=True)
            count = n if stream is None else n // 2
            with connect(a.engine, name) as db:
                if sweep and a.engine == "qdrant" and a.experiments == [3]:
                    db.create(m, ec, force_graph=True)
                elif a.ms_row_scan_probe:
                    db.create(m, ec, native_row_scan=True)
                elif a.ms_min_vector_index_bytes is not None:
                    db.create(m, ec, min_bytes_to_build_vector_index=a.ms_min_vector_index_bytes)
                else:
                    db.create(m, ec)
                try:
                    if sweep and a.engine == "qdrant" and a.experiments[0] in (3, 5):
                        db.create_filter_indexes(include_id=a.experiments[0] == 5)
                    t = time.monotonic()
                    for offset in range(0, count, 1000):
                        ix = order[offset : min(offset + 1000, count)]
                        db.insert(ix.tolist(), x[ix].tolist(), labels[ix].tolist())
                        if a.quick_smoke and a.engine == "milvus" and offset + len(ix) == count // 2:
                            db.c.flush(name)
                    load = time.monotonic() - t
                    merge = {}
                    if sweep and a.engine == "milvus":
                        build, size = db.build(m, ec, count, force_merge=True)
                        merge = db.merge_evidence
                    elif a.ms_row_scan_probe:
                        build, size = db.prepare_row_scan()
                    elif a.ms_flat_probe or (sweep and a.engine == "ms" and m is None):
                        build, size = db.build(m, ec, count, flat=True)
                    else:
                        build, size = db.build(m, ec, count)
                    db.verify(count)
                    if a.ch_sql_forms:
                        with (folder / "reference_details.jsonl").open("a") as details:
                            print(json.dumps(dict(build=name, rep=rep, active_parts=db.index_layout())), file=details)
                    if a.pg_cache_probe:
                        with (folder / "reference_details.jsonl").open("a") as details:
                            print(
                                json.dumps(dict(build=name, rep=rep, **db.cache_evidence(q[0], jobs[0][2]))),
                                file=details,
                            )
                    ready = time.monotonic() - t
                    ack = np.full(n, np.inf)
                    ack[order[:count]] = 0
                    for concurrency in cs:
                        for read_rep in range(a.repeats) if static_sweep else (rep,):
                            run_trials(
                                a, scale, folder, n, digest, labels, x, gt, predicates, rate, window_seconds, ctx,
                                read_rep, env, name, count, db, load, build, size, ready, ack, order, stream, jobs,
                                concurrency, ks, q, merge, m, ec,
                            )
                finally:
                    db.drop()


def run_trials(a, scale, folder, n, digest, labels, x, gt, predicates, rate, window_seconds, ctx,
               rep, env, name, count, db, load, build, size, ready, ack, order, stream, jobs,
               concurrency, top_ks, q, merge, m, ec):
    sweep = a.fixed_hnsw
    next_index = count
    barrier = ctx.Barrier(concurrency + 1)
    epoch = ctx.Value("d", 0)
    with (
        ctx.Pool(concurrency, worker_init, (barrier, epoch, a.engine, name, q)) as pool,
        ThreadPoolExecutor(1) as executor,
    ):
        modes = read_modes(a)
        if a.ch_sql_forms:
            offset = rep % len(modes)
            modes = modes[offset:] + modes[:offset]
        trials = [
            (exp, key, ef, strategy, mode, k)
            for exp, key, ef, strategy in jobs for mode in modes for k in top_ks
        ]
        if sweep and stream:
            trials = vector_plan.stream_order(trials, rep, a.repeats)
        elif sweep:
            np.random.default_rng(rep).shuffle(trials)
        for window, (exp, key, ef, strategy, mode, k) in enumerate(trials, 1):
            initial_rows = next_index
            collect_parts = a.quick_smoke and exp == 4 and a.engine in ("ck", "ms")

            def record_parts(phase):
                observed = time.monotonic()
                snapshot = db.merge_snapshot()
                with (folder / "part_merge.jsonl").open("a") as out:
                    print(json.dumps(dict(
                        engine=a.engine, build=name, window=window, phase=phase,
                        concurrency=concurrency, top_k=k, ef_search=ef,
                        observed=observed, sample_seconds=time.monotonic() - observed,
                        epoch=epoch.value if phase != "before" else None,
                        min_bytes_to_build_vector_index=a.ms_min_vector_index_bytes,
                        rows_before=initial_rows, **snapshot,
                    ), default=str), file=out)

            if collect_parts:
                record_parts("before")
            qdrant_before = db.filter_telemetry() if sweep and exp == 3 and a.engine == "qdrant" else None
            profile_before = db.vector_profile_events() if a.topk_diagnostics else None
            pending = pool.map_async(
                query,
                [(i, predicates[key], ef, a.warm, a.duration, mode, strategy, k) for i in range(concurrency)],
                chunksize=1,
            )
            barrier.wait(timeout=300)
            if stream:
                end = initial_rows + rate * window_seconds
                w = Writer(a.engine, name, labels, ack)
                runner = RatedMultiThreadingInsertRunner(
                    rate, w, batches(x, order[initial_rows:end], a.batch), batch_size=a.batch
                )
            epoch.value = time.monotonic()
            if stream:
                future = executor.submit(runner.run_with_rate, queue.Queue())
            barrier.wait(timeout=300)
            start = epoch.value + a.warm
            if collect_parts:
                fractions = (0.25, 0.5, 0.75) if a.topk_diagnostics else (0.5,)
                for fraction in fractions:
                    time.sleep(max(0, start + a.duration * fraction - time.monotonic()))
                    record_parts("during")
            results = pending.get(timeout=a.warm + a.duration + 600)
            profile_after = db.vector_profile_events() if profile_before is not None else None
            samples = np.concatenate([trace for trace, _ in results])
            reconnects = sum(count for _, count in results)
            actual = None
            if stream:
                future.result()
                if collect_parts:
                    record_parts("after")
                db.verify(end)
                if not np.isfinite(ack).sum() == end:
                    raise ValueError("unconfirmed rows")
                next_index = end
                actual = (
                    sum(rows for t, rows in w.commits if start <= t < start + a.duration) / a.duration
                )
                if max(t for t, _ in w.commits) < samples[:, 1].max():
                    raise ValueError("reads outlasted stream")
                np.savez(
                    folder / f"{name}_window{window}_trace.npz",
                    commits=np.array(w.commits),
                    epoch=epoch.value,
                    order=order[initial_rows:end],
                    ack=ack[order[initial_rows:end]],
                )
            valid_ids = samples[:, 3:].astype("i8")
            valid_ids = valid_ids[valid_ids != -1]
            col, val = predicates[key]
            if (
                (valid_ids < 0).any()
                or (valid_ids >= n).any()
                or (col == "labels" and (labels[valid_ids] != val).any())
                or (col == "id" and (valid_ids < val).any())
            ):
                raise ValueError("query returned an ID outside the requested filter")
            eligible = None
            if sweep and col == "labels":
                eligible = np.flatnonzero(labels == val)
            elif sweep and col == "id":
                eligible = slice(val, None)
            stats = metrics(samples, gt[key], ack, start, eligible)
            if qdrant_before is not None:
                after = db.filter_telemetry()
                path_counts = {key: value - qdrant_before.get(key, 0) for key, value in after.items()}
            if policy(a) != env:
                raise ValueError("resource allocation changed")
            row = dict(
                engine=a.engine,
                read_mode=mode,
                reconnects_including_warmup=reconnects,
                distinct_queries=int(np.unique(samples[:, 2]).size),
                version=json.loads(Path(a.profile).read_text())["version"] if a.profile else None,
                scale=scale,
                exp=exp,
                predicate=key,
                m=m,
                ef_c=ec,
                ef_search=ef,
                rep=rep,
                build=name,
                load_s=load,
                index_s=build,
                ready_s=ready,
                index_bytes=size,
                k=k,
                concurrency=concurrency,
                duration=a.duration,
                warm=a.warm,
                rate=rate if stream else None,
                batch=a.batch if stream else None,
                actual_rate=actual,
                rate_ok=not stream or abs(actual / rate - 1) <= 0.05,
                env=env,
                sha256=digest,
                **stats,
            )
            if sweep:
                level, fraction = vector_plan.metadata(scale, key)
                row.update(
                    filter_strategy=strategy, filter_level=level, retained_fraction=fraction,
                    ef_search_applicable=(
                        False if strategy in ("pre_exact", "pre_flat", "pre_row_scan") else None if strategy in ("auto", "acorn") and exp != 3 else True
                    ),
                    window=window if stream else None,
                    rows_before=initial_rows,
                    rows_after=next_index,
                    milvus_merge=merge or None,
                )
                if qdrant_before is not None:
                    row["qdrant_path_counts"] = path_counts
            if profile_after is not None:
                row["server_event_deltas"] = {
                    key: value - profile_before.get(key, 0) for key, value in profile_after.items()
                }
            with (folder / "points.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            if a.traces:
                suffix = "".join(f"_{tag}" for tag in (mode, strategy) if tag)
                if sweep:
                    suffix += f"_c{concurrency}_k{k}"
                np.save(folder / f"{name}_{exp}_{key}_{ef}{suffix}.npy", samples)
            print(exp, key, ef, mode, strategy, concurrency, k, stats, flush=True)


def text_run(a, folder):
    env = policy(a)
    module = importlib.import_module(a.engine + "_experiment_suite")
    suite = importlib.import_module("ck_experiment_suite")
    suite.RESULTS_DIR = folder
    suite.RAW_CSV = folder / "raw.csv"
    suite.SUMMARY_CSV = folder / "summary.csv"
    suite.TEXT_GT_DIR = folder / "gt"
    (folder / "environment.json").write_text(json.dumps(env))
    table = "vdbfair_" + uuid.uuid4().hex[:16]
    args = argparse.Namespace(
        experiments="2",
        scales=a.scale,
        concurrency=a.concurrency,
        duration=a.duration,
        repeats=a.repeats,
        load_batch_size=10000,
        text_table=table,
    )
    try:
        module.run_text_experiment(args)
        with suite.RAW_CSV.open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != (8 if a.engine == "ck" else 4) * a.repeats or any(int(r["errors"]) for r in rows):
            raise ValueError("text run incomplete")
        if policy(a) != env:
            raise ValueError("environment changed")
    finally:
        with connect(a.engine, table) as db:
            suite.drop_table(db.c, table)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["plan", "check", "prepare", "run"])
    p.add_argument("--engine", choices=[*CLIENTS, "pinecone_local"])
    p.add_argument("--scale", choices=[*SIZES, "full"])
    p.add_argument("--m", nargs="+", type=int)
    p.add_argument("--ef-c", nargs="+", type=int)
    p.add_argument("--experiments", nargs="+", type=int, default=[1, 3, 4, 5])
    p.add_argument("--only", nargs="+")
    p.add_argument("--milvus-consistency", nargs="+", choices=["Strong", "Session", "Bounded"])
    p.add_argument("--pinecone-local-connection", nargs="+", choices=["close", "keep-alive", "keep-alive-reconnect"])
    p.add_argument("--m-curve", action="store_true", help="M 16/32/64 with ef_c 128/256 and ef_search 100")
    p.add_argument("--fixed-hnsw", action="store_true", help="M=32, ef_c=200, six ef_s values and supported filters")
    p.add_argument("--concurrency-grid", nargs="+", type=int, choices=vector_plan.CONCURRENCIES)
    p.add_argument("--top-k-grid", nargs="+", type=int, choices=vector_plan.TOP_K)
    p.add_argument("--quick-smoke", action="store_true", help="Short local 100k vector rehearsal")
    p.add_argument("--insert-milestones", action="store_true")
    p.add_argument("--milestone-part-smoke", action="store_true")
    p.add_argument("--milestone-fast-prefill", action="store_true")
    p.add_argument("--topk-diagnostics", action="store_true")
    p.add_argument("--ms-min-vector-index-bytes", type=int,
                   help="MS MergeTree threshold below which a part builds a FLAT index")
    ms_probe = p.add_mutually_exclusive_group()
    ms_probe.add_argument("--ms-flat-probe", action="store_true",
                          help="Standalone 100k MS exact FLAT filtered-search validation")
    ms_probe.add_argument("--ms-row-scan-probe", action="store_true",
                          help="Standalone 100k MS native index-free row scan validation")
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--baseline-ef-c", type=int, default=BASE[1])
    p.add_argument("--ch-sql-forms", nargs="+", choices=CH_SQL_FORMS)
    p.add_argument("--pg-cache-probe", action="store_true")
    p.add_argument("--traces", action="store_true")
    p.add_argument("--tier", choices=["controlled", "pinned", "online", "smoke"], default="smoke")
    p.add_argument("--profile")
    for k, v in dict(rate=None, batch=100, duration=60, warm=10, repeats=3, concurrency=16).items():
        p.add_argument("--" + k, type=int, default=v)
    a = p.parse_args()
    if a.milestone_fast_prefill and (not a.insert_milestones or a.milestone_part_smoke):
        p.error("--milestone-fast-prefill requires the formal milestone experiment")
    if a.milestone_part_smoke and (
        not a.insert_milestones or a.engine not in ("ck", "ms") or a.repeats != 1
    ):
        p.error("--milestone-part-smoke requires the CK/MS milestone experiment with one repetition")
    if a.insert_milestones and (
        a.action != "run" or a.scale != "1m" or a.experiments != [4] or not a.fixed_hnsw
        or a.engine not in vector_plan.ENGINES or a.repeats != (1 if a.milestone_part_smoke else 3)
    ):
        p.error("--insert-milestones requires a fixed-HNSW 1m experiment 4 with three repetitions")
    if a.topk_diagnostics and (
        a.engine not in ("ck", "ms") or a.experiments != [4] or not a.quick_smoke
    ):
        p.error("--topk-diagnostics requires a CK or MS experiment 4 smoke run")
    if a.ms_min_vector_index_bytes is not None and (
        a.ms_min_vector_index_bytes <= 0 or a.engine != "ms" or a.experiments != [4] or not a.fixed_hnsw
    ):
        p.error("--ms-min-vector-index-bytes requires a positive threshold and a fixed-HNSW MS experiment 4")
    if (a.ms_flat_probe or a.ms_row_scan_probe) and (
        not a.fixed_hnsw or not a.quick_smoke or a.engine != "ms" or a.scale != "100k" or a.experiments != [3]
        or a.concurrency_grid != [16]
    ):
        p.error("MS brute-force probes require --fixed-hnsw --quick-smoke --engine ms --scale 100k "
                "--experiments 3 --concurrency-grid 16")
    if a.quick_smoke and (
        not a.fixed_hnsw or a.scale != "100k" or a.experiments not in ([1], [3], [4]) or a.tier != "pinned"
    ):
        p.error("--quick-smoke requires a pinned 100k fixed-HNSW run for experiment 1, 3, or 4")
    for grid in (a.concurrency_grid, a.top_k_grid):
        if grid and (not a.fixed_hnsw or len(set(grid)) != len(grid)):
            p.error("Concurrency and Top-K grids require --fixed-hnsw and unique values")
    if a.baseline_ef_c < 2 * BASE[0]:
        p.error("--baseline-ef-c must be at least twice the baseline M")
    if a.pg_cache_probe and (a.engine != "pgvector" or a.experiments != [1]):
        p.error("--pg-cache-probe requires pgvector and experiment 1")
    if a.fixed_hnsw and (
        set(a.experiments) - {1, 3, 4, 5} or a.m or a.ef_c or a.m_curve or a.baseline or a.ch_sql_forms
        or (a.action == "run" and (len(a.experiments) != 1 or a.engine not in vector_plan.ENGINES))
    ):
        p.error("--fixed-hnsw uses the fixed vector grid; run one vector stage at a time")
    scales = [a.scale] if a.scale else list(SIZES)
    if a.action == "plan":
        try:
            requested = (
                read_modes(a) if (a.milvus_consistency or a.pinecone_local_connection or a.ch_sql_forms) else None
            )
        except ValueError as exc:
            p.error(str(exc))
        out = csv.writer(sys.stdout)
        if a.fixed_hnsw:
            out.writerow(["engine", "scale", "experiment", "filter", "M", "ef_c", "ef_search",
                          "filter_strategy", "filter_level", "retained_fraction", "concurrency", "top_k"])
            for engine in [a.engine] if a.engine else vector_plan.ENGINES:
                for scale in scales:
                    for cell in vector_plan.matrix(scale, engine, a.experiments):
                        if not a.only or cell[1] in a.only:
                            for concurrency in a.concurrency_grid or vector_plan.CONCURRENCIES:
                                for k in a.top_k_grid or vector_plan.TOP_K:
                                    out.writerow([
                                        engine, scale, *cell, *vector_plan.metadata(scale, cell[1]), concurrency, k
                                    ])
            return
        header = ["engine", "scale", "experiment", "filter", "M", "ef_c", "ef_search"]
        out.writerow(header + (["read_mode"] if requested else []))
        for e in [a.engine] if a.engine else CLIENTS:
            for s in scales if a.scale else [*SIZES, "full"]:
                for cell in selected(a, s, e):
                    if requested:
                        for mode in requested:
                            out.writerow([e, s, *cell, mode])
                    else:
                        out.writerow([e, s, *cell])
        return
    text_only = a.action == "run" and a.experiments == [2]
    if a.scale == "full" and not (a.action == "run" and text_only):
        p.error("full is for text only")
    if a.action == "check":
        missing = False
        for s in scales:
            missing |= any(not f.is_file() for f in files(s))
            print(s, len(filters(SIZES[s])) - 1, "filters; missing:", [str(f) for f in files(s) if not f.exists()])
        if missing:
            raise SystemExit(1)
        return
    if a.action == "run":
        if not (text_only or a.fixed_hnsw) and a.scale and a.engine and not list(selected(a, a.scale, a.engine)):
            p.error("empty selection; inspect plan with the same options")
        min_duration = 30 if a.fixed_hnsw else 60
        if a.tier != "smoke" and not a.quick_smoke and (
            (a.repeats < 3 and not a.milestone_part_smoke) or a.duration < min_duration or a.concurrency != 16 or a.warm < 10
        ):
            p.error(f"formal runs need 3+ repeats, {min_duration}s+ duration and warmup >=10s")
        if text_only and (a.engine not in ("ck", "ms", "msdb") or a.scale == "10m"):
            p.error("text supports ck ms msdb and 100k 1m full")
        if not a.engine or not a.scale or (2 in a.experiments and not text_only):
            p.error("run requires --engine and --scale; run experiment 2 separately")
        if min(a.duration, a.warm, a.repeats, a.batch, a.concurrency, a.rate or 1) <= 0 or a.rate == 0:
            p.error("positive parameters required")
        if a.engine == "pinecone_local" and (a.tier != "smoke" or a.scale != "100k"):
            p.error("Local emulator limited to 100k smoke runs")
        if a.engine == "pinecone" and a.tier != "online":
            p.error("Pinecone is online only")
        try:
            read_modes(a)
        except ValueError as exc:
            p.error(str(exc))
        policy(a)
    for s in [] if text_only else scales:
        for path in files(s):
            if not path.is_file():
                raise FileNotFoundError(path)
    root = ROOT / "fair_runs"
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = root / uuid.uuid4().hex
        if a.action == "run":
            folder.mkdir()
            print(folder, flush=True)
            (folder / "args.json").write_text(json.dumps(vars(a)))
            if a.profile:
                (folder / "profile.json").write_text(Path(a.profile).read_text())
        if text_only:
            text_run(a, folder)
        else:
            for s in scales:
                execute(a, s, folder)
        if a.action == "run":
            (folder / "complete").touch()


if __name__ == "__main__":
    main()
