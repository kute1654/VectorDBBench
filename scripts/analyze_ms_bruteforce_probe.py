"""Compare the two isolated 100k native MS exact-search probes with HNSW."""

import argparse
import csv
from pathlib import Path

from fair_summary import summary
from serial_queue import emit, write


def read_probe(folder, strategy, evidence):
    source = Path((folder / "result").read_text())
    rows = summary([source / "points.jsonl"])
    if not (source / "complete").is_file() or len(rows) != 18:
        raise ValueError(f"Incomplete probe {folder}")
    log = (folder / "client.log").read_text()
    if evidence not in log or log.count("MS vector plan verified:") != 18:
        raise ValueError(f"Missing native plan evidence: {folder}")
    for row in rows:
        if (
            row["engine"] != "ms" or row["scale"] != "100k" or row["concurrency"] != 16
            or row["filter_strategy"] != strategy or row["n"] != 1
            or row["m"] is not None or row["ef_c"] is not None or row["ef_search"] is not None
            or row["recall"] < 0.985 or row["underfill"] != 0
        ):
            raise ValueError(f"Invalid exact probe point: {row}")
    return {(r["predicate"], r["k"]): r for r in rows}


def analyze(root):
    with (root / "冒烟/100k/02_过滤/对比.csv").open(encoding="utf-8-sig") as file:
        baseline = {
            (r["predicate"], int(r["k"])): r
            for r in csv.DictReader(file)
            if r["engine"] == "ms" and r["filter_strategy"] == "in_traversal"
            and r["concurrency"] == "16" and r["ef_search"] == "200"
        }
    flat = read_probe(root / "MS_FLAT_100k验证", "pre_flat", "MS FLAT exact index verified:")
    row_scan = read_probe(
        root / "MS_行级暴力扫描_100k验证", "pre_row_scan", "MS native row scan verified:"
    )
    if set(flat) != set(row_scan) or set(flat) != set(baseline) or len(flat) != 18:
        raise ValueError("Filter or Top-K grids do not match")
    rows = []
    for key in sorted(baseline, key=lambda key: (key[1], float(baseline[key]["retained_fraction"]))):
        hnsw, exact, raw = baseline[key], flat[key], row_scan[key]
        for probe in (exact, raw):
            if probe["sha256"] != hnsw["sha256"] or probe["version"] != hnsw["version"]:
                raise ValueError(f"Dataset or server version mismatch: {key}")
        row = dict(predicate=key[0], k=key[1], retained_pct=100 * float(hnsw["retained_fraction"]))
        for mode, source in (("hnsw", hnsw), ("flat", exact), ("row_scan", raw)):
            for metric in ("qps", "recall", "avg_ms", "p99_ms", "underfill"):
                row[f"{mode}_{metric}"] = float(source[metric])
        row["flat_vs_hnsw"] = row["flat_qps"] / row["hnsw_qps"]
        row["row_scan_vs_hnsw"] = row["row_scan_qps"] / row["hnsw_qps"]
        rows.append(row)
    emit(root / "MS行级暴力扫描100k对比.csv", rows)
    lines = [
        "# MS 原生行级暴力扫描 100k 验证", "",
        "相同 Cohere 100k、16 并发、共享 32 逻辑 CPU、Python 原生 TCP。每点预热 1 秒、计时 5 秒。",
        "HNSW 参照为最近完成的冒烟批次，M=32、ef_c=200、ef_s=200。两个精确验证组各重新建立独立表，"
        "使用相同插入顺序和单 part 数据，均用 PREWHERE + distance。FLAT 使用余弦精确索引；"
        "原生行级扫描使用无向量索引表、float_vector_search_metric_type=Cosine、enable_brute_force_vector_search=1。",
        "两组各 18 个点均需通过 ReadWithHybridSearch 计划核验和精确真值校验。", "",
        "| Top-K | 保留比例 | HNSW QPS | FLAT QPS | 原生行级扫描 QPS | FLAT/HNSW | 行级扫描/HNSW |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['k']} | {r['retained_pct']:g}% | {r['hnsw_qps']:,.1f} | {r['flat_qps']:,.1f} | "
            f"{r['row_scan_qps']:,.1f} | {r['flat_vs_hnsw']:.2f}× | {r['row_scan_vs_hnsw']:.2f}× |"
        )
    for k in (10, 100):
        group = [r for r in rows if r["k"] == k]
        for mode, title in (("flat", "FLAT"), ("row_scan", "原生行级扫描")):
            wins = [f"{r['retained_pct']:g}%" for r in group if r[f"{mode}_vs_hnsw"] > 1]
            lines.extend(["", f"- Top{k} 时，{title} QPS 超过 HNSW 的比例为 {'、'.join(wins) if wins else '无'}。"])
    lines.extend(["", "## 召回率与结果不足率", ""])
    for mode, title in (("hnsw", "HNSW"), ("flat", "FLAT"), ("row_scan", "原生行级扫描")):
        recall = [r[f"{mode}_recall"] for r in rows]
        underfill = max(r[f"{mode}_underfill"] for r in rows)
        lines.append(
            f"- {title} 召回率 {min(recall):.4%}–{max(recall):.4%}，最大返回不足率 {underfill:.2%}。"
        )
    write(root / "MS行级暴力扫描100k验证报告.md", "\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    analyze(parser.parse_args().root)
