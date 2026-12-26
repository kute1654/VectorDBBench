"""Pair Top10 and Top100 in the longer insert smoke experiment."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def main(stage):
    pairs = defaultdict(dict)
    for result in sorted(stage.glob("*/result")):
        folder = Path(result.read_text().strip())
        samples = defaultdict(list)
        for line in (folder / "part_merge.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["phase"] == "during":
                samples[row["build"], row["window"]].append(row)
        for line in (folder / "points.jsonl").read_text().splitlines():
            row = json.loads(line)
            key = tuple(row[k] for k in ("engine", "rep", "concurrency", "ef_search", "rows_before"))
            pairs[key][row["k"]] = row, samples[row["build"], row["window"]]
    if len(pairs) != 108 or any(set(pair) != {10, 100} for pair in pairs.values()):
        raise ValueError("Incomplete TopK pairs")

    drops = defaultdict(list)
    with (stage / "TopK逐轮对比.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        fields = ("qps", "recall", "p99_ms", "insert_rate", "median_parts", "merging_snapshots", "uncovered_snapshots", "events_per_query")
        writer.writerow(["engine", "rep", "concurrency", "ef_search", "rows_before", "top100_qps_drop_pct",
                         *[f"top{k}_{name}" for k in (10, 100) for name in fields]])
        for key, pair in sorted(pairs.items()):
            drop = 100 * (1 - pair[100][0]["qps"] / pair[10][0]["qps"])
            drops[key[0]].append(drop)
            values = []
            for k in (10, 100):
                row, shots = pair[k]
                coverage = [s for s in shots if isinstance(s.get("vector_indices"), list)]
                events = {name: round(value / row["requests"], 4)
                          for name, value in row["server_event_deltas"].items()}
                values.extend([row["qps"], row["recall"], row["p99_ms"], row["actual_rate"],
                               median(len(s.get("parts_basic", s["parts"])) for s in shots),
                               sum(bool(s["merges"]) for s in shots if isinstance(s["merges"], list)),
                               sum(any(i["parts_with_vector_index"] < i["total_parts"] for i in s["vector_indices"])
                                   for s in coverage) if coverage else None,
                               json.dumps(events, sort_keys=True)])
            writer.writerow([*key, round(drop, 4), *values])
    lines = ["# CK 与 MS 的 TopK 对比", "",
             "按数据库、轮次、并发、ef_s 和采样前行数配对。降幅为 1 − Top100 QPS / Top10 QPS。", "",
             "| 数据库 | 配对数 | 降幅中位数 | 最小 | 最大 |", "|---|---:|---:|---:|---:|"]
    for engine, values in sorted(drops.items()):
        lines.append(f"| {engine} | {len(values)} | {median(values):.1f}% | {min(values):.1f}% | {max(values):.1f}% |")
    lines += ["", "逐轮 CSV 记录插入速率、part、merge、索引覆盖及服务端事件。服务端事件是实例级增量，"
               "包含预热和并发写入。按采样请求数归一化的值仅供定位，不是单条查询的精确计数。"]
    (stage / "TopK对比.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
