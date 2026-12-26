"""Recheck timed local 100k queries, including recall on common query IDs."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fair_summary import summary, trace_name


def audit(paths, cache):
    samples = {}
    for path in paths:
        if not (path.parent / "complete").is_file():
            raise ValueError(f"unfinished {path}")
        for line in path.read_text().splitlines():
            r = json.loads(line)
            engine, key = r["engine"], r["predicate"]
            if r["scale"] != "100k" or r["exp"] not in (1, 3) or r["k"] != 10:
                raise ValueError("expected static 100k Top 10")
            if (engine, key) in samples:
                raise ValueError("supply one run per service")
            trace = path.parent / trace_name(r)
            a = np.load(trace)
            qid = a[:, 2].astype(int)
            with np.load(cache / f"cosine_v1_100k_{r['sha256']}.npz") as data:
                ref = data[key][qid, :10]
            hits = (ref[:, :, None] == a[:, None, 3:]).any(axis=2).mean(axis=1)
            lat = (a[:, 1] - a[:, 0]) * 1000
            np.testing.assert_allclose(
                [len(a), len(a) / r["elapsed"], lat.mean(), np.percentile(lat, 99), hits.mean()],
                [r[k] for k in ("requests", "qps", "avg_ms", "p99_ms", "recall")],
            )
            samples[engine, key] = (
                a[:, 0].min(),
                a[:, 1].max(),
                {int(i): hits[qid == i].mean() for i in np.unique(qid)},
                path.parent.name,
            )
    if set(samples) != {(e, p) for e in ("milvus", "pinecone_local") for p in ("none", "label_0.5p")}:
        raise ValueError("missing or unexpected cells")
    intervals = sorted((s, e) for s, e, _, _ in samples.values())
    if any(b > c for (_, b), (c, _) in zip(intervals, intervals[1:])):
        raise ValueError("overlapping measurement windows")
    rows = summary(paths)
    for row in rows:
        key = row["predicate"]
        _, _, by_id, run = samples[row["engine"], key]
        common = samples["milvus", key][2].keys() & samples["pinecone_local", key][2].keys()
        if not common:
            raise ValueError("no query IDs in common")
        row.update(
            run=run,
            distinct_queries=len(by_id),
            common_queries=len(common),
            common_recall=float(np.mean([by_id[i] for i in sorted(common)])),
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("paths", type=Path, nargs=2)
    p.add_argument("--cache", type=Path, default=Path("/home/results/VectorDBBench/fair_cache"))
    args = p.parse_args()
    rows = audit(args.paths, args.cache)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
