"""Aggregate completed vector runs. Refuse mixed protocols and flag saturated points."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def trace_name(row):
    suffix = "".join(f"_{row[key]}" for key in ("read_mode", "filter_strategy") if row.get(key))
    if row.get("filter_strategy"):
        suffix += f"_c{row['concurrency']}_k{row['k']}"
    return f"{row['build']}_{row['exp']}_{row['predicate']}_{row['ef_search']}{suffix}.npy"


def summary(paths):
    groups = defaultdict(list)
    protocols = set()
    digests = {}
    versions = {}
    rates = {}
    dims = (
        "engine",
        "read_mode",
        "scale",
        "exp",
        "predicate",
        "filter_strategy",
        "filter_level",
        "retained_fraction",
        "ef_search_applicable",
        "m",
        "ef_c",
        "ef_search",
        "k",
        "concurrency",
        "duration",
        "warm",
        "rate",
        "batch",
    )
    for path in paths:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            r.setdefault("read_mode", {"milvus": "Strong", "pinecone_local": "close"}.get(r["engine"]))
            for field in ("filter_strategy", "filter_level", "retained_fraction", "ef_search_applicable"):
                r.setdefault(field, None)
            tier = r["env"]["tier"]
            if tier != "smoke" and not (path.parent / "complete").is_file():
                raise ValueError(f"unfinished run {path}")
            protocol = ["env", "duration", "warm"]
            if not r["filter_strategy"]:
                protocol += ["k", "concurrency"]
            protocols.add(json.dumps([r[k] for k in protocol], sort_keys=True))
            if digests.setdefault(r["scale"], r["sha256"]) != r["sha256"]:
                raise ValueError("dataset mismatch")
            if versions.setdefault(r["engine"], r.get("version")) != r.get("version"):
                raise ValueError("version mismatch")
            if r["exp"] in (4, 5):
                if rates.setdefault(r["scale"], (r["rate"], r["batch"])) != (r["rate"], r["batch"]):
                    raise ValueError("different insert protocols")
            groups[tuple(r[k] for k in dims)].append(r)
    if len(protocols) != 1:
        raise ValueError("empty or mixed environments")
    rows = []
    for key, rs in groups.items():
        reps = {r["rep"] for r in rs}
        if len(reps) != len(rs):
            raise ValueError("duplicate repeats")
        if tier != "smoke" and (len(rs) < 3 or reps != set(range(len(rs)))):
            raise ValueError("incomplete repeats")
        row = dict(zip(dims, key))
        row.update(
            n=len(rs),
            tier=tier,
            version=versions[row["engine"]],
            sha256=digests[row["scale"]],
            rate_ok=all(r["rate_ok"] for r in rs),
            min_requests=min(r["requests"] for r in rs),
        )
        for metric in (
            "qps",
            "recall",
            "avg_ms",
            "p99_ms",
            "underfill",
            "load_s",
            "index_s",
            "ready_s",
            "index_bytes",
            "actual_rate",
        ):
            vals = [r[metric] for r in rs if r[metric] is not None]
            row[metric] = median(vals) if len(vals) == len(rs) else None
        row.update(qps_min=min(r["qps"] for r in rs), qps_max=max(r["qps"] for r in rs))
        if rs[0].get("window") is not None:
            row.update(
                stream_windows=",".join(str(r["window"]) for r in rs),
                min_rows_before=min(r["rows_before"] for r in rs),
                max_rows_before=max(r["rows_before"] for r in rs),
            )
        row["eligible"] = tier != "smoke" and row["rate_ok"] and row["min_requests"] >= 10000
        rows.append(row)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    a = p.parse_args()
    rows = summary(a.paths)
    with a.out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
