"""MS part coverage, completed merges and sampled native scan counters."""
import json
import logging
import re
import time
from collections import Counter


def snapshot(db):
    raw = db.merge_snapshot()
    parts = {p["name"]: p["rows"] for p in raw["parts"]}
    segments = raw["vector_segments"]
    counts = Counter(s["status"] for s in segments)
    loaded = {}
    for s in segments:
        if s["part"] in parts and s["status"] == "LOADED":
            loaded[s["part"], s["owner_part"], s["owner_part_id"]] = s
    direct = {part for part, owner, _ in loaded if part == owner}
    covered = Counter()
    types = Counter()
    inherited = 0
    for (part, owner, _), segment in loaded.items():
        if part in direct and part != owner:
            continue
        rows = min(parts[part] - covered[part], segment["total_vectors"])
        covered[part] += rows
        types[segment["type"]] += rows
        if part != owner:
            inherited += rows
    return dict(
        layout=raw, loaded_rows_by_type=dict(types), inherited_loaded_rows=inherited,
        rows_without_direct_loaded_segment=sum(v for k, v in parts.items() if k not in direct),
        rows_without_loaded_segment=sum(parts.values()) - sum(covered.values()),
        building=counts["BUILDING"], pending=counts["PENDING"],
        covered_parts=sum(i["parts_with_vector_index"] for i in raw["vector_indices"]),
        active_parts=len(parts), active_merges=len(raw["merges"]), part_rows=sorted(parts.values()),
        coverage=[[i["status"], i["total_parts"], i["parts_with_vector_index"]] for i in raw["vector_indices"]],
    )


def save_merges(db, folder):
    db.c.command("SYSTEM FLUSH LOGS")
    results = db.c.query("""
        SELECT toUnixTimestamp64Micro(event_time_microseconds) AS finished_us,
               part_name, duration_ms, read_rows, read_bytes, size_in_bytes AS output_part_bytes,
               ProfileEvents['UserTimeMicroseconds'] + ProfileEvents['SystemTimeMicroseconds'] AS cpu_us,
               ProfileEvents['WriteBufferFromFileDescriptorWriteBytes'] AS write_bytes,
               error
        FROM system.part_log
        WHERE database='default' AND table={table:String} AND event_type='MergeParts'
        ORDER BY event_time_microseconds
    """, parameters={"table": db.t})
    with (folder / "merge_events.jsonl").open("a") as out:
        for row in results.result_rows:
            print(json.dumps(dict(table=db.t, **dict(zip(results.column_names, row)))), file=out)


class ScanSample(logging.Handler):
    def __init__(self):
        super().__init__()
        self.matches = []
        self.received = 0

    def emit(self, record):
        self.received += 1
        match = re.search(r"Part: ([^,]+), total num rows read: (\d+)", record.getMessage())
        if match:
            self.matches.append((match[1], int(match[2])))


def sample_search(native, sql, settings, path, table, top_k):
    logger = logging.getLogger("clickhouse_driver.log")
    handler = ScanSample()
    old_level, old_propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    start = time.monotonic()
    try:
        result = native.execute(sql, settings=dict(settings, send_logs_level="debug"))
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logger.propagate = old_propagate
    with open(path, "a") as out:
        print(json.dumps(dict(table=table, k=top_k, start=start, end=time.monotonic(),
                              log_messages=handler.received, scans=handler.matches,
                              scan_rows=sum(n for _, n in handler.matches) if handler.received else None)), file=out)
    return [r[0] for r in result]


def export_windows(folder, destination):
    import csv
    from statistics import median

    def records(filename):
        with (folder / filename).open() as source:
            return [json.loads(line) for line in source]

    timeline = records("part_timeline.jsonl")
    probes = records("scan_samples.jsonl")
    merges = records("merge_events.jsonl")
    with destination.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        measures = ("active_parts", "covered_parts", "rows_without_direct_loaded_segment",
                    "inherited_loaded_rows", "rows_without_loaded_segment", "building", "pending")
        writer.writerow(["rep", "concurrency", "k", "phase", "actual_rate", "qps", "recall",
                         "snapshots", *[key + "_median" for key in measures],
                         "flat_loaded_rows_median", "hnsw_loaded_rows_median", "logged_queries",
                         "queries_with_scan", "sampled_scan_rows", "merges_finished",
                         "merge_cpu_us", "merge_read_bytes", "merge_write_bytes"])
        for r in records("milestones.jsonl"):
            start, end = r["window_start"], r["window_end"]
            shots = [x for x in timeline if start <= x["monotonic"] < end]
            scans = [x for x in probes if start <= x["start"] < end and x["log_messages"]]
            offset = median(x["wall_time"] - x["monotonic"] for x in shots) if shots else None
            events = [x for x in merges if offset is not None and
                      start <= x["finished_us"] / 1e6 - offset < end]

            def middle(values):
                return median(values) if shots else None

            def index_rows(prefix):
                return middle(sum(v for key, v in x["loaded_rows_by_type"].items()
                                  if key.upper().startswith(prefix)) for x in shots)

            writer.writerow([r["rep"], r["concurrency"], r["k"], r["phase"], r["actual_rate"],
                             r["qps"], r["recall"], len(shots),
                             *[middle(x[key] for x in shots) for key in measures],
                             index_rows("FLAT"), index_rows("HNSW"), len(scans),
                             sum(bool(x["scans"]) for x in scans) if scans else None,
                             sum(x["scan_rows"] for x in scans) if scans else None, len(events),
                             *[sum(x[key] for x in events) for key in ("cpu_us", "read_bytes", "write_bytes")]])
