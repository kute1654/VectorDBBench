"""Audit per-request traces for the paired, static local read-mode diagnostic."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fair_summary import summary, trace_name

MODES = {"milvus": {"Strong", "Session", "Bounded"}, "pinecone_local": {"close", "keep-alive-reconnect"}}


def audit(paths, cache, cpu=None):
    rows = summary(paths)
    times = []
    builds = {}
    evidence = {}
    cpu_rows = []
    if cpu:
        with cpu.open() as f:
            cpu_rows = list(csv.DictReader(f))
    for path in paths:
        if not (path.parent / "complete").is_file():
            raise ValueError(f"unfinished {path}")
        for line in path.read_text().splitlines():
            r = json.loads(line)
            engine, key, mode = r["engine"], r["predicate"], r["read_mode"]
            if r["scale"] != "100k" or r["exp"] not in (1, 3) or r["k"] != 10 or mode not in MODES[engine]:
                raise ValueError("unexpected diagnostic case")
            build = (r["build"], r["m"], r["ef_c"], r["ef_search"])
            if builds.setdefault(engine, build) != build:
                raise ValueError("changed index")
            if (engine, key, mode) in evidence:
                raise ValueError("repeated cell")
            a = np.load(path.parent / trace_name(r))
            start, end = a[:, 0].min(), a[:, 1].max()
            times.append((start, end))
            q = a[:, 2].astype(int)
            with np.load(cache / f"cosine_v1_100k_{r['sha256']}.npz") as data:
                ref = data[key][q, :10]
            hits = (ref[:, :, None] == a[:, None, 3:]).any(axis=2).mean(axis=1)
            lat = (a[:, 1] - a[:, 0]) * 1000
            ids, counts = np.unique(q, return_counts=True)
            np.testing.assert_allclose(
                [len(a), len(ids), len(a) / r["elapsed"], lat.mean(), np.percentile(lat, 99), hits.mean()],
                [r[k] for k in ("requests", "distinct_queries", "qps", "avg_ms", "p99_ms", "recall")],
            )
            scores = dict(zip(ids, np.bincount(q, weights=hits)[ids] / counts))
            observed = [
                s
                for s in cpu_rows
                if start <= float(s["monotonic"]) <= end
                and s["server"] == ("engine" if engine == "pinecone_local" else "milvus")
            ]
            values = dict(
                run=path.parent.name,
                build=r["build"],
                distinct_queries=len(ids),
                reconnects_including_warmup=r.get("reconnects_including_warmup", 0),
            )
            if cpu:
                if len(observed) < 2 or len({s["pid"] for s in observed}) != 1:
                    raise ValueError("missing CPU samples or PID changed")
                left, right = observed[0], observed[-1]
                period = float(right["monotonic"]) - float(left["monotonic"])
                if period < r["duration"] * 0.7:
                    raise ValueError("insufficient CPU sample coverage")
                values["cpu_sample_s"] = period
                for field in ("cpu_s", "client_cpu_s"):
                    values[field + "_per_s"] = (float(right[field]) - float(left[field])) / period
            evidence[engine, key, mode] = (scores, values)
    if set(evidence) != {(e, p, m) for e in builds for p in ("none", "label_0.5p") for m in MODES[e]}:
        raise ValueError("missing read modes")
    times.sort()
    if any(b > c for (_, b), (c, _) in zip(times, times[1:])):
        raise ValueError("overlapping measurement windows")
    for row in rows:
        engine, key, mode = row["engine"], row["predicate"], row["read_mode"]
        scores, values = evidence[engine, key, mode]
        common = set.intersection(*(set(evidence[engine, key, m][0]) for m in MODES[engine]))
        if not common:
            raise ValueError("no query IDs in common")
        row.update(
            **values, common_queries=len(common), common_recall=float(np.mean([scores[i] for i in sorted(common)]))
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--cpu", type=Path)
    p.add_argument("--cache", type=Path, default=Path("/home/results/VectorDBBench/fair_cache"))
    args = p.parse_args()
    rows = audit(args.paths, args.cache, args.cpu)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
