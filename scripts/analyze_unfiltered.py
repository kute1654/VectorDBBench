"""Validate the completed unfiltered benchmark and report matched historical points."""

import argparse
import csv
import json
import math
from pathlib import Path

from serial_queue import ROOT, emit, write
from vector_plan import CONCURRENCIES, EF_SEARCH, ENGINES, TOP_K

REFERENCE_MODES = {
    "ck": "python-tcp", "ms": "python-tcp", "milvus": "Bounded",
    "qdrant": "grpc", "pgvector": "pg-bind-16",
}


def table(path):
    with path.open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def historical(smoke):
    if smoke:
        rows = table(ROOT / "01_无过滤/阶段进度.csv")
        return {
            (r["engine"], 10): r for r in rows
            if (r["scale"], r["m"], r["ef_c"], r["ef_search"], r["concurrency"]) == ("100k", "16", "200", "100", "16")
        }
    result = {}
    for k, directory in ((10, "1M协议与配置对照_M32_共享32CPU"), (100, "1M_Top100_共享32CPU")):
        for r in table(ROOT / directory / "汇总.csv"):
            engine = r["engine"]
            if REFERENCE_MODES.get(engine) != r["mode"]:
                continue
            expected_variant = {"milvus": "seal-080", "pgvector": "buffers-16g"}.get(engine)
            if expected_variant and r["variant"] != expected_variant:
                continue
            result[engine, k] = r
    return result


def analyze(folder, smoke):
    if not (folder / "complete").is_file():
        raise ValueError(f"Unfinished benchmark {folder}")
    rows = table(folder / "对比.csv")
    grid = {
        (r["engine"], int(r["concurrency"]), int(r["k"]), int(r["ef_search"])): r
        for r in rows
    }
    wanted = {(e, c, k, ef) for e in ENGINES for c in CONCURRENCIES for k in TOP_K for ef in EF_SEARCH}
    if set(grid) != wanted or len(grid) != len(rows):
        raise ValueError("Incomplete or duplicate unfiltered result matrix")
    issues = []
    for key, row in grid.items():
        fields = [float(row[k]) for k in ("qps", "avg_ms", "p99_ms")]
        recall = float(row["recall"])
        if not all(math.isfinite(x) and x > 0 for x in fields) or not 0 < recall <= 1:
            issues.append(f"{key} QPS、延迟或召回率无效")
        if float(row["underfill"]) or int(row["min_requests"]) <= 0:
            issues.append(f"{key} 未返回完整 Top-K 或没有完成查询")
        if key[-1] == 600:
            low = float(grid[*key[:3], 100]["recall"])
            if recall < 0.90 or recall + 0.015 < low:
                issues.append(f"{key} 高搜索宽度召回率异常")
    for result in folder.glob("*milvus/result"):
        source = Path(result.read_text()) / "points.jsonl"
        with source.open() as file:
            evidence = json.loads(next(file)).get("milvus_merge")
        expected_rows = 100_000 if smoke else 1_000_000
        if (
            not evidence or evidence.get("mode") != "force_merge" or evidence["job"] <= 0
            or sum(s["rows"] for s in evidence.get("segments", [])) != expected_rows
        ):
            issues.append("缺少 Milvus 手动合并证据")
    if len(list(folder.glob("*milvus/result"))) != 1:
        issues.append("缺少 Milvus 批次")

    history = historical(smoke)
    comparisons, fastest = [], []
    for engine in ENGINES:
        for k in TOP_K:
            baseline = grid[engine, 16, k, 100]
            old = history.get((engine, k))
            old_qps = float(old["qps"]) if old else None
            comparisons.append(dict(
                engine=engine, k=k, concurrency=16, ef_s=100,
                new_qps=float(baseline["qps"]), new_recall=float(baseline["recall"]),
                old_qps=old_qps, old_recall=float(old["recall"]) if old else None,
                qps_ratio=float(baseline["qps"]) / old_qps if old_qps else None,
            ))
            group = [r for (e, _, top_k, _), r in grid.items() if e == engine and top_k == k]
            for minimum in (0, 0.95):
                qual = [r for r in group if float(r["recall"]) >= minimum]
                if qual:
                    best = max(qual, key=lambda r: float(r["qps"]))
                    fastest.append(dict(minimum_recall=minimum, **best))
    emit(folder / "历史对照.csv", comparisons)
    emit(folder / "最快配置.csv", fastest)

    lines = [
        "# 无过滤结果检查", "",
        f"检查了 {len(grid)} 个配置点。"
        + ("冒烟点只用于合理性检查，计时为 2 秒，历史 100k 对照也采用了不同的建图与 CPU 配置。" if smoke else
           "历史对照使用 1M、16 并发、ef_s=100 的 Python 模式。Milvus 本轮另行启用了手动合并。"),
        "", "## 历史对照", "",
        "| 数据库 | Top-K | 本轮 QPS | 本轮召回率 | 历史 QPS | 历史召回率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in comparisons:
        before = f"{row['old_qps']:,.0f} | {row['old_recall']:.2%}" if row["old_qps"] else "— | —"
        lines.append(
            f"| {row['engine']} | {row['k']} | {row['new_qps']:,.0f} | {row['new_recall']:.2%} | {before} |"
        )
    lines.extend(["", "## Recall ≥95% 的最快配置", "",
                  "| 数据库 | Top-K | 并发 | ef_s | QPS | 召回率 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for row in fastest:
        if row["minimum_recall"] == 0.95:
            lines.append(
                f"| {row['engine']} | {row['k']} | {row['concurrency']} | {row['ef_search']} | "
                f"{float(row['qps']):,.0f} | {float(row['recall']):.2%} |"
            )
    lines += ["", "## 检查结论", ""] + ([f"- {i}" for i in issues] if issues else
        ["矩阵齐全，所有测试点均返回完整的 Top-K，QPS、延迟和召回率检查通过。"])
    write(folder / "结果分析.md", "\n".join(lines) + "\n")
    if issues:
        raise ValueError(f"Unfiltered sanity checks failed; see {folder / '结果分析.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    analyze(args.folder, args.smoke)
