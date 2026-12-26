"""Publish five-engine milestone comparisons and measured write rates."""
import csv
import sys
from collections import defaultdict
from pathlib import Path


def main(root):
    with (root / "对比.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    with (root / "逐轮.csv").open(encoding="utf-8-sig", newline="") as source:
        rounds = list(csv.DictReader(source))
    if len(rows) != 240 or len(rounds) != 720 or any(int(r["repeats"]) != 3 for r in rows):
        raise ValueError("Incomplete five-engine comparison")
    groups = defaultdict(list)
    for row in rows:
        groups[row["phase"], int(row["rate"]), int(row["concurrency"]), int(row["k"])].append(row)
    lines = ["# 1M 无过滤插入实验：快速预装", "",
             "每项为三轮中位数。80% 阶段同时写入，其他阶段暂停或已结束写入。",
             "50% 是快速预装基线。跨库比较 80% QPS 时应同时核对实际写入速率。", ""]
    for phase in ("50%", "80%", "100%", "static"):
        lines.extend([f"## {phase}", "",
                      "| 目标写入 | 并发 | TopK | 数据库 | QPS | 召回率 | P99 ms | 实际写入行/秒 |",
                      "|---:|---:|---:|---|---:|---:|---:|---:|"])
        for (stage, rate, concurrency, k), group in sorted(groups.items()):
            if stage != phase:
                continue
            for row in sorted(group, key=lambda x: float(x["qps"]), reverse=True):
                lines.append(
                    f"| {rate} | {concurrency} | {k} | {row['engine']} | {float(row['qps']):,.0f} | "
                    f"{float(row['recall']):.2%} | {float(row['p99_ms']):.2f} | {float(row['actual_rate']):,.0f} |"
                )
        lines.append("")
    lines.extend(["## 80% 阶段写入速率检查", "",
                  "| 数据库 | 目标行/秒 | 实测速率范围 | 达目标 ±5% 的轮次 |",
                  "|---|---:|---:|---:|"])
    for engine in sorted({r["engine"] for r in rounds}):
        for rate in (2000, 5000):
            values = [float(r["actual_rate"]) for r in rounds if
                      r["engine"] == engine and r["phase"] == "80%" and int(r["rate"]) == rate]
            valid = sum(abs(value / rate - 1) <= 0.05 for value in values)
            lines.append(f"| {engine} | {rate} | {min(values):,.0f}–{max(values):,.0f} | {valid}/{len(values)} |")
    (root / "五库结果对比.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
