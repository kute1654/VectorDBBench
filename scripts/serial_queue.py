"""Run sequentially and publish each verified stage before starting the next."""

import argparse
import os, sys, time, fcntl, csv, subprocess, statistics, collections, shutil
from pathlib import Path
from fair_summary import summary
from fair_data import SIZES, files
from vector_plan import CONCURRENCIES, ENGINES, M, EF_C, TOP_K, matrix

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/results/VectorDBBench/serial_20261221")
PLAN_ROOT = ROOT / "固定HNSW_EF扫描"
STAGES = [(1, "01_无过滤"), (3, "02_过滤"), (4, "03_更新无过滤"), (5, "04_更新过滤"), (2, "文本")]


def concurrencies(exp, smoke):
    return (16,) if exp == 3 and smoke else CONCURRENCIES


def jobs(exp, scales=None, smoke=False):
    for scale in scales or (("1m",) if not smoke else ("100k",)):
        for engine in (ENGINES[:2] if exp == 2 else ("ck", "ms", "milvus", "pgvector", "qdrant") if exp == 3 else ENGINES):
            yield (
                f"{scale}_{engine}" if exp == 2 else f"{scale}_m{M}_ec{EF_C}_{engine}",
                engine,
                scale,
                [] if exp == 2 else ["--fixed-hnsw"] + (["--quick-smoke"] if smoke else [])
                + (["--concurrency-grid", "16"] if exp == 3 and smoke else []),
                (8 if engine == "ck" else 4) if exp == 2 else (
                    len(concurrencies(exp, smoke)) * len(TOP_K) * sum(1 for _ in matrix(scale, engine, (exp,)))
                ),
            )


def write(path, s):
    t = path.with_suffix(".tmp")
    t.write_text(s)
    t.replace(path)


def emit(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    with tmp.open(encoding="utf-8-sig") as f:
        if len(list(csv.DictReader(f))) != len(rows):
            raise ValueError("incomplete file")
    tmp.replace(path)


def read(block, exp, engine, scale, count, smoke=False, smoke_repeats=1):
    folder = Path((block / "result").read_text())
    if not (folder / "complete").is_file():
        raise ValueError(folder)
    if exp != 2:
        path = folder / "points.jsonl"
        rows = summary([path])
        if len(rows) != count or not all(
            (r["engine"], r["scale"], r["exp"], r["tier"], r["n"])
            == (engine, scale, exp, "smoke" if smoke else "pinned", smoke_repeats if smoke else 3) for r in rows
        ):
            raise ValueError(block)
        expected = {
            (*cell, c, k) for cell in matrix(scale, engine, (exp,)) for c in concurrencies(exp, smoke) for k in TOP_K
        }
        actual = {
            (r["exp"], r["predicate"], r["m"], r["ef_c"], r["ef_search"], r["filter_strategy"], r["concurrency"], r["k"])
            for r in rows
        }
        if actual != expected:
            raise ValueError(f"Unexpected HNSW matrix in {block}")
        return path, rows
    groups = collections.defaultdict(list)
    with (folder / "raw.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if int(r["errors"]) or r["scale"] != scale:
                raise ValueError(r)
            groups[r["text_query_type"], r.get("text_mode") or "BM25"].append(r)
    if len(groups) != count or any(len(g) != 3 for g in groups.values()):
        raise ValueError(block)
    rows = []
    for (qt, mode), g in groups.items():
        rows.append(
            dict(
                engine=engine,
                scale=scale,
                query=qt,
                mode=mode,
                n=3,
                **{
                    k: statistics.median(float(r[k]) for r in g)
                    for k in ("qps", "recall", "latency_avg_ms", "latency_p99_ms", "load_sec", "index_build_sec")
                },
            )
        )
    return folder / "raw.csv", rows


def status(root, s):
    print(time.strftime("%F %T"), s, flush=True)
    write(
        root / "进度.md",
        f"# 串行压测\n\n{time.strftime('%F %T')}　{s}\n\n"
        + "\n".join(
            f"- [{d}](./{d}/对比.csv)"
            if (root / d / "complete").is_file()
            else f"- {d}" + (f" [已完成批次](./{d}/阶段进度.csv)" if (root / d / "阶段进度.csv").is_file() else "")
            for _, d in STAGES
        )
        + "\n",
    )


def main(root, stages, scales, smoke=False, ms_min_vector_index_bytes=None, only_ms=False, diagnose_topk=False):
    os.environ.update(VDB_DB_CORES="9", VDB_CPU_MODE="shared")
    pg_buffers_gib = 16
    os.environ["VDB_PG_SHARED_BUFFERS_MIB"] = str(pg_buffers_gib * 1024)
    if stages[0][0] != 2:
        missing = [path for scale in scales for path in files(scale) if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing dataset files, use --scale to choose prepared scales: {missing}")
    for exp, stage in stages:
        dest = root / stage
        dest.mkdir(exist_ok=True)
        todo = [job for job in jobs(exp, scales, smoke) if not only_ms or job[1] == "ms"]
        if diagnose_topk:
            todo = [job for job in todo if job[1] in ("ck", "ms")]
        paths = []
        rows = []
        for i, (name, engine, scale, opts, count) in enumerate(todo, 1):
            if engine == "pgvector":
                name += f"_buf{pg_buffers_gib}g"
            if engine == "ms" and ms_min_vector_index_bytes is not None:
                opts += ["--ms-min-vector-index-bytes", str(ms_min_vector_index_bytes)]
            if diagnose_topk:
                opts += ["--duration", "12", "--warm", "2", "--repeats", "3", "--topk-diagnostics"]
            block = dest / name
            block.mkdir(exist_ok=True)
            if not (block / "result").exists():
                for attempt in range(2):
                    status(root, f"{stage} 第 {i}/{len(todo)} 批　{name}　[客户端日志]({stage}/{name}/client.log)")
                    if (block / "client.log").exists():
                        shutil.copy(block / "client.log", block / f"previous_{time.time_ns()}.log")
                    with (block / "worker.log").open("a") as log:
                        res = subprocess.run(
                            [sys.executable, HERE / "serial_job.py", block, engine, scale, str(exp), *opts],
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                    if res.returncode == 0:
                        break
                    time.sleep(10)
                else:
                    raise RuntimeError(f"{stage}/{name} 请检查 worker.log 和 client.log")
            path, part = read(block, exp, engine, scale, count, smoke, 3 if diagnose_topk else 1)
            if exp != 2:
                if (
                    engine == "pgvector"
                    and (block / "pg_shared_buffers.txt").read_text().strip() != f"{pg_buffers_gib * 2**30} bytes"
                ):
                    raise ValueError(f"Incorrect shared_buffers recorded in {block}")
                for row in part:
                    row["pg_shared_buffers_gib"] = pg_buffers_gib if engine == "pgvector" else None
            rows.extend(part)
            paths.append(path)
            emit(dest / "阶段进度.csv", rows)
        if exp != 2:
            rows = summary(paths)
            for row in rows:
                row["pg_shared_buffers_gib"] = pg_buffers_gib if row["engine"] == "pgvector" else None
        if len(rows) != sum(j[-1] for j in todo):
            raise ValueError("missing results")
        emit(dest / "对比.csv", rows)
        write(dest / "原始文件.txt", "".join(str(p) + "\n" for p in paths))
        if exp == 1:
            subprocess.run(
                [sys.executable, HERE / "fair_plot.py", dest / "性能召回.html", *paths, "--include-short"], check=True
            )
        write(dest / "complete", time.strftime("%F %T"))
        status(root, stage + " 对比表已校验")
    if len(stages) > 1:
        status(root, "四项向量实验均已完成")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", type=int, choices=range(1, len(STAGES) + 1), help="1–4: vector stages; 5: standalone text"
    )
    parser.add_argument("--scale", nargs="+", choices=[*SIZES, "full"])
    parser.add_argument("--smoke", action="store_true", help="Run a 100k vector rehearsal")
    parser.add_argument("--ms-min-vector-index-bytes", type=int, help="MS per-part FLAT threshold for stage 3 smoke")
    parser.add_argument("--only-ms", action="store_true", help="Run only MS in the threshold smoke comparison")
    parser.add_argument("--diagnose-topk", action="store_true", help="Run the longer CK/MS stage 3 smoke comparison")
    parser.add_argument("--plan", action="store_true", help="Print batch counts without launching services")
    args = parser.parse_args()
    stages = STAGES[:1] if args.stage is None else [STAGES[args.stage - 1]]
    text = args.stage == 5
    if args.smoke and args.stage not in (None, 1, 2, 3):
        parser.error("--smoke supports stages 1–3")
    if args.ms_min_vector_index_bytes is not None and (
        args.ms_min_vector_index_bytes <= 0 or not args.smoke or args.stage != 3
    ):
        parser.error("--ms-min-vector-index-bytes requires a positive threshold with --stage 3 --smoke")
    if args.only_ms and args.ms_min_vector_index_bytes is None:
        parser.error("--only-ms requires --ms-min-vector-index-bytes")
    if args.diagnose_topk and (not args.smoke or args.stage != 3 or args.only_ms):
        parser.error("--diagnose-topk requires --stage 3 --smoke and compares CK with MS")
    valid_scales = ("100k",) if args.smoke else ("1m",)
    if args.scale and set(args.scale) - set(valid_scales):
        parser.error(f"Scales for this suite: {', '.join(valid_scales)}")
    scales = [s for s in valid_scales if not args.scale or s in args.scale]
    if args.plan:
        out = csv.writer(sys.stdout)
        out.writerow(["stage", "scale", "engine", "summary_rows"])
        for exp, stage in stages:
            for _, engine, scale, _, count in jobs(exp, scales, args.smoke):
                if (not args.only_ms or engine == "ms") and (not args.diagnose_topk or engine in ("ck", "ms")):
                    out.writerow([stage, scale, engine, count])
        raise SystemExit(0)
    root = PLAN_ROOT / ("文本" if text else "冒烟" if args.smoke else "正式") / "_".join(scales)
    if args.ms_min_vector_index_bytes is not None:
        root /= f"MS_FLAT阈值_{args.ms_min_vector_index_bytes}" + ("_仅MS" if args.only_ms else "")
    if args.diagnose_topk:
        root /= "CK_MS_TopK三轮复测"
    root.mkdir(exist_ok=True, parents=True)
    with (ROOT / ".queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(root / "queue.pid", str(os.getpid()))
        try:
            main(root, stages, scales, args.smoke, args.ms_min_vector_index_bytes, args.only_ms, args.diagnose_topk)
        except Exception as exc:
            status(root, f"已暂停，未进入后续阶段。{exc}")
            raise
