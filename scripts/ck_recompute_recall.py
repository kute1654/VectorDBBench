#!/usr/bin/env python3
"""Recompute unfiltered recall@k values with corrected GT truncation.

The initial suite run had recall_on_chunk comparing top-k against the full
100-neighbor GT slice, inflating recall. This script rebuilds the vector table
and index per (scale, M, ef_c) and updates only the recall column for
experiments 1 and 4 in raw.csv; filtered recall is exact under prefilter.
"""

import csv
import pathlib
import sys
import threading
import time
from collections import defaultdict

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

import ck_experiment_suite as suite  # noqa: E402
import polars as pl  # noqa: E402


def main() -> None:
    rows = list(csv.DictReader(suite.RAW_CSV.open()))
    fieldnames = list(rows[0].keys())
    index = {}
    for r in rows:
        index[(r["experiment"], r["scale"], r["M"], r["ef_c"], r["run"])] = r

    conn = suite.connect()
    dim = 768
    metric = "cosineDistance"
    k = 10
    concurrency = 16
    ef_search = 100
    filter_label = "label_0.5p"
    params = [(16, 100), (16, 200), (32, 100), (32, 200)]
    repeats = 10
    duration = 2.0
    update_interval = 1.0

    for scale in ("100k", "1m"):
        table = f"vdb_ck_vec_{scale}"
        meta = suite.load_cohere_table(conn, table, scale, batch_size=10000)
        load_sec, nrows, labels, _ = meta
        ds_dir = suite.cohere_dir(scale)
        test_df = pl.read_parquet(ds_dir / "test.parquet")
        test_ids = [int(x) for x in test_df["id"].to_list()]
        test_vecs = test_df["emb"].to_list()
        gt_unfiltered = suite.read_gt_arrays(ds_dir / "neighbors.parquet", test_ids, 100)
        sqls_unfiltered = [
            f"SELECT id FROM default.{table} ORDER BY cosineDistance(embedding,{suite.cast_vector_literal(v)}) LIMIT {k}"
            for v in test_vecs
        ]
        settings_unfiltered = {
            "hnsw_candidate_list_size_for_search": ef_search,
            "vector_search_with_rescoring": 0,
        }
        protected = set()
        for g in gt_unfiltered:
            protected.update(g[:k])
        update_batch = 2000 if scale == "100k" else 5000
        target_pool = max(update_batch * 2, 4000 if scale == "100k" else 8000)
        update_ids = []
        for rid in range(nrows - 1, -1, -1):
            if rid not in protected:
                update_ids.append(rid)
                if len(update_ids) >= target_pool:
                    break
        update_pool = suite.gather_update_rows(ds_dir, labels, update_ids)
        n_q = len(sqls_unfiltered)
        chunk_size = max(1, n_q // repeats)

        for M, ef_c in params:
            suite.log(f"recompute recall scale={scale} M={M} ef_c={ef_c}")
            suite.drop_vector_index(conn, table, "vec_idx")
            idx_sec = suite.add_vector_index(conn, table, "vec_idx", dim, metric, M, ef_c)
            for qi in range(min(5, len(sqls_unfiltered))):
                conn.query(sqls_unfiltered[qi], settings=settings_unfiltered)

            # exp1 static recall chunks
            for run in range(1, repeats + 1):
                start = (run - 1) * chunk_size
                end = n_q if run == repeats else min(n_q, start + chunk_size)
                rec = suite.recall_on_chunk(
                    conn, sqls_unfiltered, gt_unfiltered, list(range(start, end)),
                    settings_unfiltered, k=k,
                )
                r = index[("1_unfiltered_vector", scale, str(M), str(ef_c), str(run))]
                r["recall"] = f"{rec:.6f}"
                suite.log(f"exp1 recall scale={scale} M={M} ef_c={ef_c} run={run}: {rec:.4f}")

            # exp4 update-load recall chunks with concurrent churn writer
            for run in range(1, repeats + 1):
                start = (run - 1) * chunk_size
                end = n_q if run == repeats else min(n_q, start + chunk_size)
                stop = {"value": False}

                def writer():
                    wconn = suite.connect()
                    try:
                        suite.run_update_writer(
                            wconn, table, update_pool, update_batch, update_interval, duration
                        )
                    finally:
                        wconn.close()

                t = threading.Thread(target=writer)
                t.start()
                time.sleep(0.05)
                rec = suite.recall_on_chunk(
                    conn, sqls_unfiltered, gt_unfiltered, list(range(start, end)),
                    settings_unfiltered, k=k,
                )
                t.join()
                r = index[("4_update_vector", scale, str(M), str(ef_c), str(run))]
                r["recall"] = f"{rec:.6f}"
                suite.log(f"exp4 recall scale={scale} M={M} ef_c={ef_c} run={run}: {rec:.4f}")

            suite.drop_vector_index(conn, table, "vec_idx")
            conn.command(f"OPTIMIZE TABLE default.{table} FINAL")
        suite.drop_table(conn, table)

    with suite.RAW_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    suite.build_summary()
    suite.log("recall recompute done")
    conn.close()


if __name__ == "__main__":
    main()
