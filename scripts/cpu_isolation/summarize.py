"""Summarize paired blocks and rank full-budget CPU splits across engines."""

import csv
import json
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median


def aggregate(paths):
    rows = []
    matches = set()
    for path in paths:
        if not (path / "complete").is_file():
            raise ValueError(f"not complete: {path}")
        meta = json.loads((path / "run.json").read_text())
        matches.add(tuple(meta[k] for k in ("scale", "dataset_sha256", "workers", "seed", "m", "ef_c", "ef_search")))
        with (path / "raw.csv").open() as f:
            run = list(csv.DictReader(f))
        keys = {(r["engine"], str(r["db"]) + "+" + str(r["client"]), int(r["rep"])) for r in run}
        expected = {(e, p, i + 1) for e in meta["engines"] for p in meta["pairs"] for i in range(meta["reps"])}
        if keys != expected or len(keys) != len(run):
            raise ValueError("missing or duplicate data")
        for r in run:
            if int(r["workers"]) != 16 or int(r["requests"]) < 10000:
                raise ValueError("worker count or sample count below target")
            rows.append(dict(run=path.name, **r))
    if len(matches) != 1:
        raise ValueError("mixed datasets or settings")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["engine"], int(r["db"]), int(r["client"]))].append(r)
    stats = []
    for (engine, db, client), items in sorted(groups.items(), key=lambda x: (x[0][0], x[0][2])):
        qs = [float(x["qps"]) for x in items]
        stat = dict(
            engine=engine,
            scale=items[0]["scale"],
            db=db,
            client=client,
            runs=len(qs),
            qps_low=min(qs),
            qps_high=max(qs),
        )
        for k in ("qps", "recall", "avg_ms", "p99_ms", "client_cpu_pct", "db_cpu_pct", "outstanding"):
            stat[k] = median(float(x[k]) for x in items)
        stats.append(stat)
    return rows, stats


def rank(stats):
    engines = sorted({r["engine"] for r in stats})
    full = defaultdict(dict)
    for r in stats:
        if r["db"] + r["client"] == 16:
            full[r["db"]][r["engine"]] = r
    if not full or any(sorted(v) != engines for v in full.values()):
        raise ValueError("incomplete CPU grid")
    ranking = []
    for d, grid in full.items():
        relative = [grid[e]["qps"] / full[12][e]["qps"] for e in engines]
        ranking.append(dict(db=d, client=16 - d, qps_ratio=geometric_mean(relative), min_ratio=min(relative)))
    return sorted(ranking, key=lambda x: -x["qps_ratio"])


def save(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def main():
    parser = ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    raw, stats = aggregate(a.paths)
    ranking = rank(stats)
    a.out.mkdir(exist_ok=True, parents=True)
    save(a.out / "trials.csv", raw)
    save(a.out / "medians.csv", stats)
    save(a.out / "ranking.csv", ranking)
    engines = sorted({r["engine"] for r in stats})
    chosen = ranking[0]["db"]
    print("full budget best:", ranking)
    lines = [
        "|数据库|数据库核 + 客户端核|轮数|QPS 中位数|QPS 范围|召回率|平均 ms|P99 ms|客户端 CPU|数据库 CPU|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in engines:
        records = [r for r in stats if r["engine"] == e]
        best = max(records, key=lambda r: r["qps"])
        for r in records:
            lines.append(
                "|{engine}|{db}+{client}|{runs}|{qps:,.1f}|{qps_low:,.0f}–{qps_high:,.0f}|{recall:.4f}|{avg_ms:.3f}|{p99_ms:.3f}|{client_cpu_pct:.1f}%|{db_cpu_pct:.1f}%|".format(
                    **r
                )
            )
        by_c = {r["client"]: r for r in records}
        print(
            e,
            "2->4",
            by_c[4]["qps"] / by_c[2]["qps"] - 1,
            "4->chosen",
            by_c[16 - chosen]["qps"] / by_c[4]["qps"] - 1,
            "best",
            best,
        )
    (a.out / "table.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
