"""Run and publish the five-engine 1M milestone comparison serially."""
import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

from vector_plan import MILESTONE_RATES
from serial_queue import ROOT, PLAN_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part-smoke", action="store_true", help="One 1M repetition on CK and MS at 1000 rows/s")
    parser.add_argument("--fast-prefill", action="store_true", help="Load the first 50% without a rate cap")
    parser.add_argument("--resume-ms-diagnostics", type=Path, help="Reuse 2000 rows/s MS records and rerun 5000 only")
    args = parser.parse_args()
    smoke = args.part_smoke
    if smoke and args.fast_prefill:
        parser.error("--fast-prefill is for the formal experiment")
    stage = "03_更新无过滤_单part验证" if smoke else "03_更新无过滤_四阶段_并发8_16_32_写入2000_5000"
    if args.fast_prefill:
        stage += "_快速预装"
    root = PLAN_ROOT / ("冒烟" if smoke else "正式") / "1m" / stage
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, VDB_CPU_MODE="shared", VDB_DB_CORES="9", VDB_PG_SHARED_BUFFERS_MIB="16384")
    phases = ("50%", "80%", "100%", "static")
    repeats = (1,) if smoke else (1, 2, 3)
    rates = (1000,) if smoke else MILESTONE_RATES
    concurrencies = (32,) if smoke else (8, 16, 32)
    expected = {(rep, rate, concurrency, k, phase) for rep in repeats for rate in rates
                for concurrency in concurrencies for k in (10, 100) for phase in phases}
    rows = []
    with (ROOT / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for engine in (("ck", "ms") if smoke else ("ck", "ms", "milvus", "qdrant", "pgvector")):
            diagnostics = engine == "ms" and args.resume_ms_diagnostics
            block = root / ("ms_5000诊断" if diagnostics else engine)
            block.mkdir(exist_ok=True)
            print(time.strftime("%F %T"), engine, flush=True)
            if not (block / "result").is_file():
                with (block / "worker.log").open("a") as log:
                    subprocess.run(
                        [sys.executable, Path(__file__).with_name("serial_job.py"), block, engine, "1m", "4",
                         "--fixed-hnsw", "--insert-milestones",
                         *(["--milestone-part-smoke", "--repeats", "1"] if smoke else []),
                         *(["--milestone-fast-prefill"] if args.fast_prefill else [])],
                        env=dict(env, MS_INSERT_DIAGNOSTICS="1") if diagnostics else env, stdout=log, stderr=subprocess.STDOUT, check=True,
                    )
            run = Path((block / "result").read_text().strip())
            batch = [json.loads(line) for line in (run / "milestones.jsonl").read_text().splitlines()]
            if diagnostics:
                from ms_insert_diagnostics import export_windows
                export_windows(run, root / "MS_5000窗口诊断.csv")
                old = [json.loads(line) for line in args.resume_ms_diagnostics.read_text().splitlines()]
                batch.extend(row for row in old if row["rate"] == 2000)
            if len(batch) != len(expected) or {
                (r["rep"], r["rate"], r.get("concurrency", 32), r["k"], r["phase"]) for r in batch if r["engine"] == engine
            } != expected:
                raise ValueError(f"Incomplete results for {engine}")
            rows.extend(batch)
            publish(root, rows)
        (root / "complete").write_text(time.strftime("%F %T"))


def publish(root, rows):
    fields = ("rows_before", "rows_after", "batch", "actual_rate", "qps", "recall", "avg_ms", "p99_ms", "underfill")
    keys = ("engine", "rate", "concurrency", "k", "phase")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for name, columns, records in (
        ("逐轮.csv", (*keys, "rep", *fields), ([r[k] for k in (*keys, "rep", *fields)] for r in rows)),
        ("对比.csv", (*keys, "repeats", *fields),
         ([*key, len(group), *(median(r[k] for r in group) for k in fields)] for key, group in groups.items())),
    ):
        temporary = root / (name + ".tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(columns)
            writer.writerows(records)
        temporary.replace(root / name)


if __name__ == "__main__":
    main()
