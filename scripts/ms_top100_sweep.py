"""Measure MS Recall@100 and throughput across HNSW graph and search settings."""

import csv
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

import numpy as np

import transport_benchmark as benchmark

OUT = benchmark.ROOT / "1M_MS_Top100_HNSW"
BUILD_GRID = [(32, 200), (32, 400), (64, 200), (64, 400), (16, 200), (16, 400)]
SEARCH_GRID = (100, 200, 300, 400, 600, 1000)
WARM, DURATION, REPEATS = 5, 15, 3
SETTINGS = " SETTINGS max_threads=9, use_query_cache=0"


def reference():
    with (benchmark.TOP100_OUT / "汇总.csv").open(encoding="utf-8-sig") as file:
        row = next(
            row for row in csv.DictReader(file)
            if (row["engine"], row["variant"], row["mode"]) == ("milvus", "seal-080", "Bounded")
        )
    if int(row["rounds"]) != REPEATS:
        raise ValueError("Incomplete Milvus Top100 reference")
    return float(row["recall"]), float(row["qps"])


def output_block(m, ef_c):
    return OUT / f"m{m}_ec{ef_c}"


def summarize(rows, milvus_recall, milvus_qps):
    summary = []
    for m, ef_c, ef_s in dict.fromkeys((r["m"], r["ef_c"], r["ef_s"]) for r in rows):
        group = [r for r in rows if (r["m"], r["ef_c"], r["ef_s"]) == (m, ef_c, ef_s)]
        py = [r for r in group if r["mode"] == "python-tcp"]
        cli = [r for r in group if r["mode"] == "clickhouse benchmark"]

        def metric(source, key):
            values = [float(r[key]) for r in source if r[key] not in ("", None)]
            return median(values) if values else None

        recall = metric(py, "recall")
        summary.append(dict(
            m=m, ef_c=ef_c, ef_s=ef_s, python_rounds=len(py),
            python_qps=metric(py, "qps"), avg_ms=metric(py, "avg_ms"), p99_ms=metric(py, "p99_ms"),
            recall_at_100=recall, min_round_recall=min(float(r["recall"]) for r in py),
            underfill=metric(py, "underfill"),
            cli_rounds=len(cli), cli_qps=metric(cli, "qps"), cli_p99_ms=metric(cli, "p99_ms"),
            index_s=float(py[0]["index_s"]), index_bytes=metric(py, "index_bytes"),
            milvus_recall=milvus_recall, milvus_qps=milvus_qps,
            recall_vs_milvus_pp=100 * (recall - milvus_recall),
        ))
    return summary


def threshold_candidates(summary, milvus_recall, mode):
    qps_key = "cli_qps" if mode == "clickhouse benchmark" else "python_qps"
    rounds_key = "cli_rounds" if mode == "clickhouse benchmark" else "python_rounds"
    candidates = []
    for target, threshold, qualifies in (
        ("超过95%", 0.95, lambda recall: recall > 0.95),
        ("达到Milvus", milvus_recall, lambda recall: recall >= milvus_recall),
    ):
        eligible = [
            r for r in summary if r["python_rounds"] == r[rounds_key] == REPEATS and qualifies(r["recall_at_100"])
        ]
        if eligible:
            pick = max(eligible, key=lambda r: r[qps_key])
            candidates.append(dict(target=target, threshold=threshold, qps_mode=mode, **pick))
    return candidates


def publish(milvus_recall, milvus_qps):
    rows = []
    for m, ef_c in BUILD_GRID:
        path = output_block(m, ef_c) / "逐轮.csv"
        if path.exists():
            with path.open(encoding="utf-8-sig") as file:
                rows.extend(csv.DictReader(file))
    if rows:
        summary = summarize(rows, milvus_recall, milvus_qps)
        benchmark.emit(OUT / "汇总.csv", summary)
        candidates = [
            *threshold_candidates(summary, milvus_recall, "python-tcp"),
            *threshold_candidates(summary, milvus_recall, "clickhouse benchmark"),
        ]
        if candidates:
            benchmark.emit(OUT / "召回率达标配置.csv", candidates)


def init_client(*args):
    benchmark.WARM, benchmark.DURATION = WARM, DURATION
    benchmark.init_client(*args)


def run_client(version):
    benchmark.WARM, benchmark.DURATION = WARM, DURATION
    cpu_layout = json.loads(subprocess.check_output([benchmark.PIN, "layout"]))
    actual_cpus = sorted(os.sched_getaffinity(0))
    if actual_cpus != cpu_layout["client"] or actual_cpus != cpu_layout["db"]:
        raise RuntimeError(f"Expected client and server to share the same CPUs: {actual_cpus}")
    digest = benchmark.fingerprint(benchmark.files("1m"))
    x, y, q = benchmark.read("1m")
    truth = benchmark.oracle(benchmark.RESULTS_ROOT / "fair_cache", "1m", digest, x, y, q)["none"]
    if truth.shape != (len(q), 100) or (truth < 0).any():
        raise ValueError("Incomplete exact Top100 ground truth")
    for tag in ("ms_tcp", "milvus_seal-080"):
        info = json.loads((benchmark.TOP100_OUT / tag / "配置与索引.json").read_text())
        if digest != info["sha256"] or actual_cpus != info["client_cpus"] or actual_cpus != info["server_cpus"]:
            raise ValueError(f"Dataset or CPU scope differs from Top100 reference {tag}")
        if tag == "ms_tcp" and version != info["version"]:
            raise ValueError("MS version differs from Top100 reference")
    queries = q.tolist()
    milvus_recall, milvus_qps = reference()
    name = "transport_1m"
    with benchmark.connect("ms", name) as db:
        db.create(*BUILD_GRID[0])
        started = time.monotonic()
        order = np.random.default_rng(42).permutation(len(x))
        for start in range(0, len(x), 1000):
            ix = order[start : start + 1000]
            db.insert(ix.tolist(), x[ix].tolist(), y[ix].tolist())
        n = len(x)
        del x, y, order
        db.verify(n)
        load_s = time.monotonic() - started
        print(f"loaded {n} vectors in {load_s:.1f}s", flush=True)
        ctx = mp.get_context("spawn")
        barrier, epoch = ctx.Barrier(benchmark.WORKERS + 1), ctx.Value("d", 0)
        with ctx.Pool(benchmark.WORKERS, init_client, (barrier, epoch, "ms", name, queries, truth)) as pool:
            for m, ef_c in BUILD_GRID:
                block = output_block(m, ef_c)
                block.mkdir(exist_ok=True)
                if (block / "complete").exists():
                    continue
                print(f"m={m} ef_c={ef_c}: building HNSW", flush=True)
                index_s, index_bytes = db.build(m, ef_c, n)
                parts = db.index_layout()
                # The build routine confirms Built status on every part. MS can omit disk usage.
                if len(parts) != 1 or parts[0]["rows"] != n:
                    raise RuntimeError(f"Expected one indexed part containing all {n} vectors: {parts}")
                evidence = dict(
                    sha256=digest, version=version, client_cpus=actual_cpus, server_cpus=cpu_layout["db"],
                    top_k=100, m=m, ef_c=ef_c, load_s=load_s, index_s=index_s, index_bytes=index_bytes,
                    active_parts=parts, ef_s=SEARCH_GRID, warm_s=WARM, duration_s=DURATION,
                )
                (block / "配置与索引.json").write_text(json.dumps(evidence, indent=2) + "\n")
                rows = []

                def save(mode, ef_s, rep, data):
                    row = dict(
                        m=m, ef_c=ef_c, ef_s=ef_s, mode=mode, rep=rep + 1, index_s=index_s,
                        index_bytes=index_bytes, **data,
                    )
                    rows.append(row)
                    benchmark.emit(block / "逐轮.csv", rows)
                    publish(milvus_recall, milvus_qps)
                    print(row, flush=True)

                for rep in range(REPEATS):
                    offset = rep * len(SEARCH_GRID) // REPEATS
                    for ef_s in SEARCH_GRID[offset:] + SEARCH_GRID[:offset]:
                        save("python-tcp", ef_s, rep, benchmark.python_point(pool, barrier, epoch, "python-tcp", ef_s))

                local = summarize(rows, milvus_recall, milvus_qps)
                picks = threshold_candidates(local, milvus_recall, "python-tcp")
                for ef_s in sorted({r["ef_s"] for r in picks}):
                    cli_block = block / f"cli_es{ef_s}"
                    cli_block.mkdir(exist_ok=True)
                    query_file = cli_block / "查询.sql"
                    query_file.write_text("".join(
                        sql + SETTINGS + "\n" for sql in benchmark.ch_sql(name, "ms", ef_s, queries)
                    ))
                    for rep in range(REPEATS):
                        save("clickhouse benchmark", ef_s, rep, benchmark.cli_point("ms", query_file, cli_block, rep))
                db.c.command(f"ALTER TABLE {name} DROP VECTOR INDEX vec_idx")
                (block / "complete").touch()
                print(f"m={m} ef_c={ef_c}: complete", flush=True)


def main():
    os.environ.update(
        VDB_CPU_MODE="shared", VDB_TRANSPORT_TOP_K="100", NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost", DATASET_LOCAL_DIR="/home/datasets/vectordb_bench",
        RESULTS_LOCAL_DIR=str(benchmark.RESULTS_ROOT),
    )
    OUT.mkdir(exist_ok=True, parents=True)
    with (benchmark.ROOT / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for m, ef_c in BUILD_GRID:
            block = output_block(m, ef_c)
            if not (block / "complete").exists():
                for filename in ("逐轮.csv", "配置与索引.json"):
                    (block / filename).unlink(missing_ok=True)
        publish(*reference())
        if all((output_block(*pair) / "complete").exists() for pair in BUILD_GRID):
            return
        with tempfile.TemporaryDirectory(dir=benchmark.DATA, prefix="ms_top100_") as work:
            tmp = Path(work)
            tmp.chmod(0o755)
            with benchmark.serve_variant("ms", tmp, OUT) as (_, version):
                subprocess.run([benchmark.PIN, "client", sys.executable, "-u", __file__, "--worker", version], check=True)
        print("MS Top100 sweep complete", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] != "--worker" or benchmark.TOP_K != 100:
            raise ValueError("Invalid benchmark worker invocation")
        run_client(sys.argv[2])
    else:
        main()
