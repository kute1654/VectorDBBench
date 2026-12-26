"""Check static filtered benchmarks and compare each point with its unfiltered baseline."""

import argparse
import json
import math
from pathlib import Path

from analyze_unfiltered import table
from serial_queue import concurrencies, emit, write
from vector_plan import ENGINES, TOP_K, FILTER_EF_SEARCH, matrix


def strategy_detail(engine, strategy):
    if engine == "ms":
        return {
            "in_traversal": "原生行级先过滤 + HNSW（distance）",
            "pre_flat": "原生行级先过滤 + FLAT（distance）",
            "post": "SQL 候选后过滤",
        }[strategy]
    return strategy


def analyze(folder, smoke):
    if not (folder / "complete").is_file():
        raise ValueError(f"Unfinished benchmark {folder}")
    scale = "100k" if smoke else "1m"
    rows = table(folder / "对比.csv")
    wanted = {
        (engine, predicate, strategy, concurrency, k)
        for engine in ENGINES
        for _, predicate, _, _, _, strategy in matrix(scale, engine, (3,))
        for concurrency in concurrencies(3, smoke)
        for k in TOP_K
    }
    grid = {
        (r["engine"], r["predicate"], r["filter_strategy"], int(r["concurrency"]), int(r["k"])): r
        for r in rows
    }
    if set(grid) != wanted or len(grid) != len(rows):
        raise ValueError("Incomplete or duplicate filter matrix")

    baseline = {
        (r["engine"], int(r["concurrency"]), int(r["k"])): r
        for r in table(folder.parent / "01_无过滤/对比.csv")
        if int(r["ef_search"]) == FILTER_EF_SEARCH
    }
    issues, comparisons = [], []
    for key, row in grid.items():
        engine, _, strategy, concurrency, k = key
        qps, avg, p99, recall, short = (
            float(row[field]) for field in ("qps", "avg_ms", "p99_ms", "recall", "underfill")
        )
        expected_params = ("", "", "") if strategy == "pre_flat" else ("32", "200", "200")
        if (
            row["scale"] != scale or (row["m"], row["ef_c"], row["ef_search"]) != expected_params
            or int(row["n"]) != (1 if smoke else 3)
            or not all(math.isfinite(x) and x > 0 for x in (qps, avg, p99))
            or not 0 <= recall <= 1 or not 0 <= short <= 1 or int(row["min_requests"]) <= 0
        ):
            issues.append(f"{key}: 参数或指标异常")
        if strategy in ("pre_exact", "pre_flat") and (recall < 0.985 or short > 0):
            issues.append(f"{key}: 精确先过滤召回率 {recall:.4f}，不足比例 {short:.4f}")
        previous = baseline[engine, concurrency, k]
        if previous["sha256"] != row["sha256"] or previous["version"] != row["version"]:
            issues.append(f"{key}: 无过滤对照的数据集或数据库版本不匹配")
        base_qps = float(previous["qps"])
        comparisons.append(dict(
            **row, strategy_detail=strategy_detail(engine, strategy),
            unfiltered_qps=base_qps, unfiltered_recall=float(previous["recall"]),
            qps_ratio=qps / base_qps, recall_change_pp=100 * (recall - float(previous["recall"])),
        ))
    emit(folder / "与无过滤对比.csv", comparisons)
    receipts = []
    for engine in ("milvus", "qdrant"):
        pointers = list(folder.glob(f"*_{engine}/result"))
        if len(pointers) != 1:
            issues.append(f"{engine}: 缺少原始结果")
            continue
        path = Path(pointers[0].read_text()) / "points.jsonl"
        with path.open() as file:
            for line in file:
                row = json.loads(line)
                if engine == "milvus":
                    merge = row.get("milvus_merge") or {}
                    if merge.get("mode") != "force_merge" or merge.get("job", 0) <= 0:
                        issues.append("Milvus: 缺少已执行的 Force Merge 证据")
                        break
                else:
                    counters = row.get("qdrant_path_counts") or {}
                    graph = sum(counters.get(k, 0) for k in (
                        "filtered_small_cardinality", "filtered_large_cardinality", "filtered_acorn"
                    ))
                    strategy = row["filter_strategy"]
                    if strategy == "pre_exact":
                        confirmed = counters.get("filtered_exact", 0) > 0
                    elif strategy == "acorn":
                        confirmed = counters.get("filtered_acorn", 0) > 0
                    else:
                        confirmed = graph > 0
                    receipts.append(dict(
                        predicate=row["predicate"], strategy=strategy, concurrency=row["concurrency"],
                        k=row["k"], rep=row["rep"], confirmed=confirmed,
                        filtered_exact=counters.get("filtered_exact", 0),
                        filtered_plain=counters.get("filtered_plain", 0),
                        filtered_small_cardinality=counters.get("filtered_small_cardinality", 0),
                        filtered_large_cardinality=counters.get("filtered_large_cardinality", 0),
                        filtered_acorn=counters.get("filtered_acorn", 0),
                    ))
    if receipts:
        emit(folder / "Qdrant查询路径.csv", receipts)
        if not all(row["confirmed"] for row in receipts):
            issues.append("Qdrant: 部分查询的预期搜索路径未得到 telemetry 确认")

    fastest = []
    combinations = sorted({
        (r["engine"], float(r["retained_fraction"]), int(r["k"])) for r in rows
    })
    for engine, fraction, k in combinations:
        group = [
            r for r in comparisons
            if (r["engine"], float(r["retained_fraction"]), int(r["k"])) == (engine, fraction, k)
        ]
        for threshold in (0, 0.95, 0.99):
            eligible = [r for r in group if float(r["recall"]) >= threshold]
            if eligible:
                fastest.append(dict(recall_threshold=threshold, **max(eligible, key=lambda row: float(row["qps"]))))
    emit(folder / "召回率达标最快配置.csv", fastest)

    lines = [
        "# 过滤实验检查与分析", "",
        f"数据集 {scale}，共 {len(rows)} 个参数点，HNSW 固定 m=32、ef_c=200、ef_s=200；FLAT 为精确检索。",
        "返回不足 Top-K 已纳入召回率，后过滤即使没有返回任何候选也属于有效观测。",
        "无过滤对照使用相同并发、Top-K 和搜索宽度。Qdrant 过滤组额外建立 payload 索引，"
        "搜索路径见 Qdrant查询路径.csv。",
        "MS 的 in_traversal 是历史实验中使用 PREWHERE + distance 的原生行级先过滤与 HNSW 联合检索。"
        "MS 后过滤也使用 distance；每个测试点计时前核对 ReadWithHybridSearch 执行计划。",
        "", "## 策略检查", "",
        "| 数据库 | 策略 | 点数 | 召回率范围 | QPS 范围 |",
        "|---|---|---:|---:|---:|",
    ]
    for engine, strategy in sorted({(r["engine"], r["filter_strategy"]) for r in rows}):
        group = [r for r in rows if (r["engine"], r["filter_strategy"]) == (engine, strategy)]
        recall_values = [float(r["recall"]) for r in group]
        qps_values = [float(r["qps"]) for r in group]
        lines.append(
            f"| {engine} | {strategy_detail(engine, strategy)} | {len(group)} | {min(recall_values):.2%}–{max(recall_values):.2%} | "
            f"{min(qps_values):,.1f}–{max(qps_values):,.1f} |"
        )
    lines += ["", "## 检查结论", ""] + (["- " + issue for issue in issues] if issues else [
        "参数矩阵完整，所有请求通过过滤 ID 校验，精确先过滤与精确真值的召回率检查通过。",
        "详细的九档过滤比例、并发、Top-K、策略及吞吐和召回率对比已写入 CSV。",
    ])
    write(folder / "结果分析.md", "\n".join(lines) + "\n")
    if issues:
        raise ValueError(f"Filtered sanity checks failed: {folder / '结果分析.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    analyze(args.folder, args.smoke)
