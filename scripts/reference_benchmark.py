"""Run the vector-benchmark SQL form and PostgreSQL buffer comparisons."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from fair_clients import CH_SQL_FORMS
from fair_summary import summary
from serial_queue import ROOT, emit

HERE = Path(__file__).resolve().parent
REFERENCE = ROOT / "vector-benchmark对照"


def run(engine, scales, buffer_sizes):
    lock_path = ROOT / ".queue.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("当前串行实验正在运行。等当前队列释放锁后再执行对照。") from None
        for process in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                args = process.read_bytes().split(b"\0")
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
            if any(arg.endswith(b"/serial_job.py") for arg in args):
                raise RuntimeError("Wait for the current serial_job.py batch to finish")
        for scale in scales:
            if engine in ("ck", "ms"):
                variants = [(f"{scale}_{engine}", None, ["--ch-sql-forms", *CH_SQL_FORMS])]
            else:
                variants = [(f"{scale}_{engine}_{gib}GiB", gib, ["--pg-cache-probe"]) for gib in buffer_sizes]
            for name, gib, options in variants:
                block = REFERENCE / name
                block.mkdir(parents=True, exist_ok=True)
                env = {**os.environ, "VDB_DB_CORES": "9"}
                if gib is not None:
                    env["VDB_PG_SHARED_BUFFERS_GIB"] = str(gib)
                if not (block / "result").is_file():
                    print(f"{name} · {block / 'client.log'}", flush=True)
                    subprocess.run(
                        [
                            sys.executable,
                            HERE / "serial_job.py",
                            block,
                            engine,
                            scale,
                            "1",
                            "--baseline",
                            "--baseline-ef-c",
                            "200",
                            *options,
                        ],
                        env=env,
                        check=True,
                    )
                result = Path((block / "result").read_text().strip())
                rows = summary([result / "points.jsonl"])
                expected_modes = set(CH_SQL_FORMS) if gib is None else {None}
                if {row["read_mode"] for row in rows} != expected_modes or any(
                    (row["engine"], row["scale"], row["exp"], row["m"], row["ef_c"], row["ef_search"], row["n"])
                    != (engine, scale, 1, 16, 200, 100, 3)
                    for row in rows
                ):
                    raise ValueError(f"Unexpected result parameters in {result}")
                details = [json.loads(line) for line in (result / "reference_details.jsonl").read_text().splitlines()]
                if len(details) != 3:
                    raise ValueError(f"Missing per-build diagnostics in {result}")
                for row in rows:
                    row["pg_shared_buffers_gib"] = gib
                if gib is not None and any(entry["buffer_bytes"] != gib * 2**30 for entry in details):
                    raise ValueError(f"Mismatched shared_buffers in {result}")
                emit(block / "对比.csv", rows)
                print(block / "对比.csv", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, choices=["ck", "ms", "pgvector"])
    parser.add_argument("--scale", nargs="+", choices=["100k", "1m"], default=["100k", "1m"])
    parser.add_argument("--pg-buffers-gib", nargs="+", type=int, choices=[2, 16], default=[16])
    args = parser.parse_args()
    run(args.engine, args.scale, args.pg_buffers_gib)
