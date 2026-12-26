"""Fixed work, same queries and index, no timed loop or cached ground truth."""

import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import uuid
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fair_clients import Milvus
from fair_data import read, files, fingerprint

LABEL = "labels == 'label_0.5p'"
CASES = ["", LABEL, "id >= 500", "labels == 'label_50p'", "labels == 'label_5p'", "id >= 99500", LABEL, "", "", LABEL]
N = 16


def init(name, queries, barrier):
    global db, Q, sync
    db = Milvus(name)
    Q = queries.tolist()
    sync = barrier


def worker(job):
    idx, expr = job

    def search(i):
        return [
            v["id"]
            for v in db.c.search(
                collection_name=db.t,
                data=[Q[i]],
                anns_field="embedding",
                limit=10,
                filter=expr,
                consistency_level="Session",
                search_params={"metric_type": "COSINE", "params": {"ef": 100}},
                timeout=20,
            )[0]
        ]

    try:
        order = np.random.default_rng(2026 + idx).permutation(len(Q)).tolist()
        for i in order[:100]:
            search(i)
        sync.wait(timeout=120)
        out = []
        for i in order:
            start = time.perf_counter()
            ids = search(i)
            out.append((start, time.perf_counter(), i, *ids))
        return np.asarray(out)
    except BaseException:
        sync.abort()
        raise


def main():
    os.environ["MILVUS_URI"] = "http://127.0.0.1:19530"
    os.environ.pop("MILVUS_TOKEN", None)
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    name = "filterprobe_" + uuid.uuid4().hex[:12]
    dst = Path("/home/results/VectorDBBench/fair_runs") / name
    dst.mkdir()
    print(dst, flush=True)
    x, y, q = read("100k")
    rng = np.random.default_rng(42)
    db = Milvus(name)
    db.create(16, 100)
    try:
        for ix in rng.permutation(len(x)).reshape(-1, 1000):
            db.insert(ix.tolist(), x[ix].tolist(), y[ix].tolist())
        db.build(16, 100, len(x))
        db.verify(len(x))
        meta = dict(
            sha256=fingerprint(files("100k")),
            client=sorted(os.sched_getaffinity(0)),
            index=db.c.describe_index(name, "vec_idx"),
            version=db.c.get_server_version(),
        )
        (dst / "meta.json").write_text(json.dumps(meta, default=str))
        refs = {}
        for expr in dict.fromkeys(CASES):
            mask = np.ones(len(x), bool)
            if expr.startswith("id"):
                mask = np.arange(len(x)) >= int(expr.split()[-1])
            if expr.startswith("labels"):
                mask = y == expr.split("'")[1]
            count = db.c.query(name, filter=expr, output_fields=["count(*)"])[0]["count(*)"]
            if count != mask.sum():
                raise ValueError((expr, count))
            ix = np.flatnonzero(mask)
            # Independent exhaustive cosine scan in double precision.
            v = x[ix].astype("f8")
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            truth = []
            for b in np.array_split(q, 16):
                scores = b.astype("f8") @ v.T
                truth.append(ix[np.argpartition(-scores, 9, axis=1)[:, :10]])
            refs[expr] = (mask, count, np.concatenate(truth))
            print(expr, count, flush=True)
        ctx = mp.get_context("spawn")
        with ctx.Pool(N, init, (name, q, ctx.Barrier(N))) as pool, (dst / "summary.csv").open("w", newline="") as f:
            for j, expr in enumerate(CASES):
                traces = pool.map(worker, [(i, expr) for i in range(N)], chunksize=1)
                a = np.concatenate(traces)
                np.save(dst / f"{j}.npy", a)
                mask, count, gt = refs[expr]
                query = a[:, 2].astype(int)
                ids = a[:, 3:].astype(int)
                assert a.shape == (16000, 13) and np.all(np.bincount(query) == 16)
                assert (ids >= 0).all() and mask[ids].all() and (np.diff(np.sort(ids), axis=1) > 0).all()
                recall = (ids[:, :, None] == gt[query, None, :]).any(axis=2).mean()
                elapsed = a[:, 1].max() - a[:, 0].min()
                lat = (a[:, 1] - a[:, 0]) * 1000
                row = dict(
                    seq=j,
                    expr=expr or "none",
                    matches=count,
                    requests=len(a),
                    seconds=elapsed,
                    qps=len(a) / elapsed,
                    avg_ms=lat.mean(),
                    p99_ms=np.percentile(lat, 99),
                    recall=recall,
                )
                if j == 0:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(j, expr, round(row["qps"], 2), recall, flush=True)
        (dst / "complete").touch()
    finally:
        db.drop()
        db.c.close()


if __name__ == "__main__":
    main()
