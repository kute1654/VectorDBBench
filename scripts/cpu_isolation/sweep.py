"""Paired CPU allocation sweep for the 0-15,32-47 reservation. Run from project root."""

import argparse
import csv
import fcntl
import json
import multiprocessing as mp
import os
import sys
import time
import uuid
from pathlib import Path

from local_instance import BINARIES, instance

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for var in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS"]:
    os.environ[var] = "1"
import clickhouse_connect
import numpy as np
from fair_clients import CH
from fair_data import files, fingerprint, oracle, read

from vectordb_bench import config

ROOT = Path(config.RESULTS_LOCAL_DIR)
WORKERS = 16


def mask(lo, hi):
    return {i + j for i in range(lo, hi) for j in (0, 32)}


def set_all(pid, cpus):
    for _ in range(6):
        tasks = Path(f"/proc/{pid}/task")
        try:
            for t in tasks.iterdir():
                if os.sched_getaffinity(int(t.name)) != cpus:
                    os.sched_setaffinity(int(t.name), cpus)
            if all(os.sched_getaffinity(int(t.name)) == cpus for t in tasks.iterdir()):
                return
        except ProcessLookupError:
            pass
    raise RuntimeError(f"affinity mismatch {pid}")


def check(pid, cpus):
    for t in Path(f"/proc/{pid}/task").iterdir():
        try:
            if not os.sched_getaffinity(int(t.name)) <= cpus:
                raise RuntimeError("CPU spill")
        except ProcessLookupError:
            pass


def elapsed(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().split()
    return (int(fields[13]) + int(fields[14])) / os.sysconf("SC_CLK_TCK")


class Local(CH):
    def __init__(self, engine, port, table, threads):
        self.t = table
        self.ck = engine == "ck"
        self.c = clickhouse_connect.get_client(
            host="127.0.0.1", port=port, settings={"max_threads": threads}, send_receive_timeout=7200
        )


def worker(i, conn, engine, port, name, q, gt):
    db = Local(engine, port, name, 24)
    try:
        # Prepare the query literals once, keeping the same connection for every point.
        search = db.searcher(("none", None), 100, q.tolist())
        search(i)
        conn.send("ready")
        while True:
            job = conn.recv()
            if job is None:
                break
            cpus, threads, rep = job
            set_all(os.getpid(), cpus)
            db.c.set_client_setting("max_threads", threads)
            pos = (i * 997 + 13 + rep * 137) % len(q)
            conn.send("ready")
            warm, secs = conn.recv()
            while time.monotonic() < warm:
                search(pos)
            conn.send("warm")
            t0 = conn.recv()
            time.sleep(max(0, t0 - time.monotonic()))
            cpu = time.process_time()
            lat = []
            result = []
            end = t0 + secs
            while time.monotonic() < end:
                before = time.monotonic()
                ids = search(pos)
                lat.append(1000 * (time.monotonic() - before))
                result.append((pos, ids))
                pos = (pos + 1) % len(q)
            finished = time.monotonic()
            used = time.process_time() - cpu
            if not lat:
                raise RuntimeError("empty worker")
            check(os.getpid(), cpus)
            hits = sum(len(set(ids) & set(gt[j, :10])) for j, ids in result)
            conn.send((lat, hits, used, finished))
    finally:
        db.c.close()


def receive(c):
    if not c.poll(180):
        raise TimeoutError("worker response")
    return c.recv()


def measure(a, engine, folder, x, y, q, gt):
    ctx = mp.get_context("spawn")
    name = "cpu_" + uuid.uuid4().hex[:12]
    with instance(engine, folder / engine, a.port, mask(0, 12)) as pid:
        db = Local(engine, a.port, name, 24)
        print(engine, pid, db.c.command("select version()"), flush=True)
        db.create(16, 100)
        try:
            order = np.random.default_rng(42).permutation(len(x))
            for begin in range(0, len(x), 5000):
                ix = order[begin : begin + 5000]
                db.insert(ix.tolist(), x[ix].tolist(), y[ix].tolist())
            print("built", db.build(16, 100, len(x)), flush=True)
            db.verify(len(x))
            workers = []
            conns = []
            try:
                for i in range(WORKERS):
                    main, child = ctx.Pipe()
                    proc = ctx.Process(target=worker, args=(i, child, engine, a.port, name, q, gt))
                    proc.start()
                    child.close()
                    conns.append(main)
                    workers.append(proc)
                for c in conns:
                    receive(c)
                for rep in range(a.reps):
                    pairs = a.pairs if rep % 2 == 0 else a.pairs[::-1]
                    for pair in pairs:
                        d, b = map(int, pair.split("+"))
                        server = mask(0, d)
                        client = mask(16 - b, 16)
                        set_all(pid, server)
                        set_all(os.getpid(), client)
                        for c in conns:
                            c.send((client, d * 2, rep))
                        for c in conns:
                            receive(c)
                        warm = time.monotonic() + a.warm
                        for c in conns:
                            c.send((warm, a.seconds))
                        for c in conns:
                            receive(c)
                        check(pid, server)
                        start = time.monotonic() + 0.1
                        for c in conns:
                            c.send(start)
                        time.sleep(max(0, start - time.monotonic()))
                        dbcpu = elapsed(pid)
                        time.sleep(a.seconds)
                        dbcpu = elapsed(pid) - dbcpu
                        check(pid, server)
                        results = [receive(c) for c in conns]
                        lat = np.concatenate([r[0] for r in results])
                        wall = max(r[3] for r in results) - start
                        n = len(lat)
                        row = dict(
                            engine=engine,
                            scale=a.scale,
                            rep=rep + 1,
                            db=d,
                            client=b,
                            workers=WORKERS,
                            seconds=a.seconds,
                            elapsed=wall,
                            requests=n,
                            qps=n / wall,
                            avg_ms=lat.mean(),
                            p99_ms=np.percentile(lat, 99),
                            recall=sum(r[1] for r in results) / (10 * n),
                            client_cpu_pct=100 * sum(r[2] for r in results) / (wall * len(client)),
                            db_cpu_pct=100 * dbcpu / (a.seconds * len(server)),
                            outstanding=n / wall * lat.mean() / 1000,
                        )
                        print(
                            engine,
                            rep + 1,
                            pair,
                            "qps %.1f p99 %.2f client %.1f%% db %.1f%%"
                            % (row["qps"], row["p99_ms"], row["client_cpu_pct"], row["db_cpu_pct"]),
                            flush=True,
                        )
                        with (folder / "raw.csv").open("a") as f:
                            out = csv.DictWriter(f, row.keys())
                            if not f.tell():
                                out.writeheader()
                            out.writerow(row)
            finally:
                for c in conns:
                    try:
                        c.send(None)
                    except OSError:
                        pass
                for p in workers:
                    p.join(3)
                    if p.is_alive():
                        p.terminate()
        finally:
            db.drop()
            db.c.close()
            set_all(os.getpid(), mask(12, 16))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engines", nargs="+", choices=BINARIES, default=list(BINARIES))
    parser.add_argument("--pairs", nargs="+", default=["12+2", "12+4", "10+6", "8+8"])
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--warm", type=int, default=2)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--scale", default="100k", choices=["100k", "1m"])
    parser.add_argument("--port", type=int, default=18423)
    a = parser.parse_args()
    if min(a.seconds,a.reps,a.warm)<1 or len(a.engines)!=len(set(a.engines)) or len(a.pairs)!=len(set(a.pairs)):
        parser.error("Choose positive durations and repeats and unique engines/pairs")
    for pair in a.pairs:
        d, b = map(int, pair.split("+"))
        if min(d, b) < 1 or d + b > 16:
            raise ValueError(pair)
    if os.sched_getaffinity(0) != mask(0, 16):
        raise RuntimeError("expected CPU 0-15,32-47")
    for i in range(16):
        if Path(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list").read_text().strip() != f"{i},{i + 32}":
            raise RuntimeError("SMT mismatch")
    set_all(os.getpid(), mask(12, 16))
    folder = ROOT / "cpu_calibration" / time.strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    (ROOT / "fair_runs").mkdir(exist_ok=True)
    with (ROOT / "fair_runs/.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        x, y, q = read(a.scale)
        digest = fingerprint(files(a.scale))
        (folder / "run.json").write_text(
            json.dumps(
                dict(**vars(a), dataset_sha256=digest, seed=42, workers=16, m=16, ef_c=100, ef_search=100), indent=2
            )
        )
        gt = oracle(ROOT / "fair_cache", a.scale, digest, x, y, q)["none"][:, :10]
        for engine in a.engines:
            measure(a, engine, folder, x, y, q, gt)
        (folder / "complete").touch()


if __name__ == "__main__":
    main()
