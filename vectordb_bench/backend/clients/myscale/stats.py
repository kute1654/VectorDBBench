"""Collect MyScale query-plan-cache statistics around a native VectorDBBench run."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import clickhouse_connect

log = logging.getLogger(__name__)

_EVENT_FIELDS = (
    ("plan_hits", "QueryPlanCacheHits"),
    ("plan_misses", "QueryPlanCacheMisses"),
    ("data_refresh", "QueryPlanCacheDataRefresh"),
    ("data_refresh_failures", "QueryPlanCacheDataRefreshFailures"),
    ("version_invalidations", "QueryPlanCacheVersionInvalidations"),
    ("version_advance_total", "QueryPlanCacheDataVersionAdvanceTotal"),
    ("version_advance_insert", "QueryPlanCacheDataVersionAdvanceInsert"),
    ("version_advance_mutation", "QueryPlanCacheDataVersionAdvanceMutation"),
    ("version_advance_merge", "QueryPlanCacheDataVersionAdvanceMerge"),
    ("version_advance_ddl", "QueryPlanCacheDataVersionAdvanceDDL"),
    ("version_advance_background", "QueryPlanCacheDataVersionAdvanceBackground"),
    ("tree_hits", "VectorQueryTreeCacheHits"),
    ("tree_misses", "VectorQueryTreeCacheMisses"),
)


def _client(db_config: dict[str, Any]):
    return clickhouse_connect.get_client(
        host=db_config["host"],
        port=int(db_config["port"]),
        username=db_config.get("user", "default"),
        password=db_config.get("password", "") or "",
        database=db_config.get("database", "default"),
        secure=bool(db_config.get("secure", False)),
    )


_GLOBAL_EVENT_FIELDS = (
    ("global_version_advance_total", "QueryPlanCacheDataVersionAdvanceTotal"),
    ("global_version_advance_insert", "QueryPlanCacheDataVersionAdvanceInsert"),
    ("global_version_advance_mutation", "QueryPlanCacheDataVersionAdvanceMutation"),
    ("global_version_advance_merge", "QueryPlanCacheDataVersionAdvanceMerge"),
    ("global_version_advance_ddl", "QueryPlanCacheDataVersionAdvanceDDL"),
    ("global_version_advance_background", "QueryPlanCacheDataVersionAdvanceBackground"),
)


def snapshot_global_events(db_config: dict[str, Any]) -> dict[str, int]:
    conn = _client(db_config)
    try:
        names = ",".join("'%s'" % event for _, event in _GLOBAL_EVENT_FIELDS)
        rows = conn.query(f"SELECT event, value FROM system.events WHERE event IN ({names})").result_rows
        return {str(k): int(v) for k, v in rows}
    finally:
        conn.close()


def attach_global_advance_delta(stats: dict[str, Any], before: dict[str, int], after: dict[str, int]) -> None:
    for alias, event in _GLOBAL_EVENT_FIELDS:
        stats[alias] = int(after.get(event, 0)) - int(before.get(event, 0))


def server_time_us(db_config: dict[str, Any]) -> int:
    conn = _client(db_config)
    try:
        return int(conn.query("SELECT toUnixTimestamp64Micro(now64(6))").result_rows[0][0])
    finally:
        conn.close()


def collect_plan_cache_stats(
    db_config: dict[str, Any],
    start_time_us: int,
    end_time_us: int | None = None,
    table: str | None = None,
) -> dict[str, Any]:
    """Sum MyScale cache ProfileEvents for SELECT distance() queries in a time window."""
    conn = _client(db_config)
    try:
        if end_time_us is None:
            end_time_us = int(conn.query("SELECT toUnixTimestamp64Micro(now64(6))").result_rows[0][0])
        conn.command("SYSTEM FLUSH LOGS")
        params: dict[str, Any] = {
            "database": db_config.get("database", "default"),
            "t0": int(start_time_us),
            "t1": int(end_time_us),
        }
        select_filter = """
          AND type = 'QueryFinish'
          AND query_kind = 'Select'
          AND current_database = %(database)s
          AND event_time_microseconds >= fromUnixTimestamp64Micro(%(t0)s)
          AND event_time_microseconds <= fromUnixTimestamp64Micro(%(t1)s)
          AND (
              positionCaseInsensitive(query, 'distance(') > 0
              OR positionCaseInsensitive(query, 'TextSearch(') > 0
              OR positionCaseInsensitive(query, 'HybridSearch(') > 0
          )
        """
        # Narrow the event-sum window to the actual search queries so bulk load /
        # optimize DML before search does not pollute version-advance counters.
        search_window = conn.query(
            "SELECT min(event_time_microseconds), max(event_time_microseconds) "
            "FROM system.query_log WHERE 1=1" + select_filter,
            parameters=params,
        ).result_rows[0]
        def _to_us(value: Any) -> int:
            if hasattr(value, "timestamp"):
                return int(round(value.timestamp() * 1_000_000))
            return int(value)

        if search_window and search_window[0] is not None:
            params["search_t0"] = _to_us(search_window[0])
            params["search_t1"] = _to_us(search_window[1])
        else:
            params["search_t0"] = params["t0"]
            params["search_t1"] = params["t1"]

        sums = ", ".join(
            "sum(ProfileEvents['%s']) AS %s" % (event, alias)
            for alias, event in _EVENT_FIELDS
        )
        sql = f"""
        SELECT count() AS queries, {sums}
        FROM system.query_log
        WHERE 1=1 {select_filter}
        """
        row = conn.query(sql, parameters=params).result_rows[0]
        stats: dict[str, Any] = {"queries": int(row[0] or 0)}
        for idx, (alias, _event) in enumerate(_EVENT_FIELDS, start=1):
            stats[alias] = int(row[idx] or 0)
        # Version-advance counters are emitted on DML/DDL queries, not on SELECTs.
        advance_fields = [
            ("version_advance_total", "QueryPlanCacheDataVersionAdvanceTotal"),
            ("version_advance_insert", "QueryPlanCacheDataVersionAdvanceInsert"),
            ("version_advance_mutation", "QueryPlanCacheDataVersionAdvanceMutation"),
            ("version_advance_merge", "QueryPlanCacheDataVersionAdvanceMerge"),
            ("version_advance_ddl", "QueryPlanCacheDataVersionAdvanceDDL"),
            ("version_advance_background", "QueryPlanCacheDataVersionAdvanceBackground"),
        ]
        adv_sums = ", ".join(
            "sum(ProfileEvents['%s']) AS %s" % (event, alias)
            for alias, event in advance_fields
        )
        adv_sql = f"""
        SELECT {adv_sums}
        FROM system.query_log
        WHERE type = 'QueryFinish'
          AND event_time_microseconds >= fromUnixTimestamp64Micro(%(search_t0)s)
          AND event_time_microseconds <= fromUnixTimestamp64Micro(%(search_t1)s)
        """
        adv_row = conn.query(adv_sql, parameters=params).result_rows[0]
        for idx, (alias, _event) in enumerate(advance_fields):
            stats[alias] = int(adv_row[idx] or 0)
        stats["window_t0_us"] = int(start_time_us)
        stats["window_t1_us"] = int(end_time_us)
        if table:
            stats["table"] = table
        plan_total = stats["plan_hits"] + stats["plan_misses"]
        tree_total = stats["tree_hits"] + stats["tree_misses"]
        stats["plan_hit_rate"] = (
            round(stats["plan_hits"] / plan_total, 6) if plan_total else None
        )
        stats["tree_hit_rate"] = (
            round(stats["tree_hits"] / tree_total, 6) if tree_total else None
        )
        return stats
    finally:
        conn.close()


def write_stats_json(stats: dict[str, Any], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
