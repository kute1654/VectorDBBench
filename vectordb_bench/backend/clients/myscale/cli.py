import json
import logging
from typing import Annotated, Any, TypedDict, Unpack

import click
from pydantic import SecretStr

from ....cli.cli import (
    CommonTypedDict,
    HNSWFlavor2,
    cli,
    click_parameter_decorators_from_typed_dict,
    run,
)
from .. import DB
from .config import MyScaleFtsConfig, MyScaleHNSWConfig


class MyScaleTypedDict(TypedDict):
    password: Annotated[str, click.option("--password", type=str, default="", help="DB password")]
    host: Annotated[str, click.option("--host", type=str, default="localhost", help="DB host")]
    port: Annotated[int, click.option("--port", type=int, default=8223, help="MyScale HTTP port")]
    user: Annotated[str, click.option("--user", type=str, default="default", help="DB user")]
    database: Annotated[
        str, click.option("--database", type=str, default="default", help="Database of the benchmark table")
    ]
    ssl: Annotated[
        bool,
        click.option(
            "--ssl/--no-ssl",
            is_flag=True,
            show_default=True,
            default=False,
            help="Enable or disable TLS for MyScale",
        ),
    ]
    index_type: Annotated[
        str,
        click.option(
            "--index-type",
            type=click.Choice(["HNSWFLAT", "MSTG", "SCANN"], case_sensitive=False),
            default="HNSWFLAT",
            show_default=True,
            help="MyScale vector index type",
        ),
    ]
    create_index_before_load: Annotated[
        bool,
        click.option(
            "--create-index-before-load",
            is_flag=True,
            default=False,
            help="Create the vector index before data loading (default: after load in optimize)",
        ),
    ]
    enable_query_plan_cache: Annotated[
        bool,
        click.option(
            "--enable-query-plan-cache/--no-enable-query-plan-cache",
            type=bool,
            default=False,
            show_default=True,
            help="SET enable_query_plan_cache for search queries",
        ),
    ]
    enable_vector_rewrite: Annotated[
        bool,
        click.option(
            "--enable-vector-rewrite/--no-enable-vector-rewrite",
            type=bool,
            default=False,
            show_default=True,
            help="SET enable_vector_rewrite for search queries",
        ),
    ]
    only_cache_query_tree: Annotated[
        bool,
        click.option(
            "--only-cache-query-tree/--no-only-cache-query-tree",
            type=bool,
            default=False,
            show_default=True,
            help="SET only_cache_query_tree (only cache QueryTree, not full plan)",
        ),
    ]
    query_plan_cache_only_vector: Annotated[
        bool,
        click.option(
            "--query-plan-cache-only-vector/--no-query-plan-cache-only-vector",
            type=bool,
            default=False,
            show_default=True,
            help="SET query_plan_cache_only_vector",
        ),
    ]
    query_plan_cache_data_version_check: Annotated[
        bool,
        click.option(
            "--query-plan-cache-data-version-check/--no-query-plan-cache-data-version-check",
            type=bool,
            default=True,
            show_default=True,
            help="SET query_plan_cache_data_version_check (1=validate/refresh, 0=off)",
        ),
    ]
    query_plan_cache_single_flight_refresh: Annotated[
        bool,
        click.option(
            "--query-plan-cache-single-flight-refresh/--no-query-plan-cache-single-flight-refresh",
            type=bool,
            default=True,
            show_default=True,
            help="SET query_plan_cache_single_flight_refresh",
        ),
    ]
    use_query_cache: Annotated[
        bool,
        click.option(
            "--use-query-cache/--no-use-query-cache",
            type=bool,
            default=False,
            show_default=True,
            help="SET use_query_cache (keep 0 for plan-cache tests)",
        ),
    ]
    collect_plan_cache_stats: Annotated[
        bool,
        click.option(
            "--collect-plan-cache-stats/--no-collect-plan-cache-stats",
            type=bool,
            default=True,
            show_default=True,
            help="Query system.query_log after the run and print MyScale plan-cache statistics",
        ),
    ]
    plan_cache_stats_out: Annotated[
        str,
        click.option(
            "--plan-cache-stats-out",
            type=str,
            default="",
            help="Optional JSON path for the collected plan-cache statistics",
        ),
    ]
    fts_params: Annotated[
        str,
        click.option(
            "--fts-params",
            type=str,
            default="{}",
            show_default=True,
            help="JSON MyScale FTS index parameters, e.g. '{\"text\":{\"tokenizer\":{\"type\":\"default\"}}}'",
        ),
    ]


def _parse_fts_params(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise click.BadParameter(f"--fts-params must be valid JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise click.BadParameter("--fts-params must be a JSON object keyed by column name")
    return parsed


def _cache_kwargs(parameters: dict[str, Any]) -> dict[str, bool]:
    return {
        "enable_query_plan_cache": parameters.get("enable_query_plan_cache", False),
        "enable_vector_rewrite": parameters.get("enable_vector_rewrite", False),
        "only_cache_query_tree": parameters.get("only_cache_query_tree", False),
        "query_plan_cache_only_vector": parameters.get("query_plan_cache_only_vector", False),
        "query_plan_cache_data_version_check": parameters.get(
            "query_plan_cache_data_version_check", True
        ),
        "query_plan_cache_single_flight_refresh": parameters.get(
            "query_plan_cache_single_flight_refresh", True
        ),
        "use_query_cache": parameters.get("use_query_cache", False),
    }


def _build_case_config(parameters: dict[str, Any]):
    if parameters.get("case_type") == "FTSBm25Performance":
        return MyScaleFtsConfig(
            fts_params=_parse_fts_params(parameters.get("fts_params")),
            create_index_before_load=parameters.get("create_index_before_load", False),
            create_index_after_load=not parameters.get("create_index_before_load", False),
            **_cache_kwargs(parameters),
        )
    return MyScaleHNSWConfig(
        M=parameters.get("m"),
        efConstruction=parameters.get("ef_construction"),
        ef=parameters.get("ef_runtime"),
        index_type=str(parameters.get("index_type", "HNSWFLAT")).upper(),
        create_index_before_load=parameters.get("create_index_before_load", False),
        create_index_after_load=not parameters.get("create_index_before_load", False),
        **_cache_kwargs(parameters),
    )


def _run_my_scale_command(parameters: dict[str, Any]):
    from .config import MyScaleConfig
    from .stats import (
        attach_global_advance_delta,
        collect_plan_cache_stats,
        server_time_us,
        snapshot_global_events,
        write_stats_json,
    )

    db_config = MyScaleConfig(
        db_label=parameters["db_label"],
        user=parameters["user"],
        password=SecretStr(parameters["password"] or ""),
        host=parameters["host"],
        port=parameters["port"],
        db_name=parameters["database"],
        secure=parameters["ssl"],
    )
    start_us = None
    events_before = None
    if parameters.get("collect_plan_cache_stats", True) and not parameters.get("dry_run", False):
        try:
            start_us = server_time_us(db_config.to_dict())
            events_before = snapshot_global_events(db_config.to_dict())
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).warning("Failed to capture plan-cache stats start state: %s", exc)

    run(
        db=DB.MyScale,
        db_config=db_config,
        db_case_config=_build_case_config(parameters),
        **parameters,
    )

    if start_us is not None:
        try:
            stats = collect_plan_cache_stats(db_config.to_dict(), start_us)
            if events_before is not None:
                attach_global_advance_delta(
                    stats, events_before, snapshot_global_events(db_config.to_dict())
                )
            stats["settings"] = {
                k: parameters.get(k)
                for k in (
                    "enable_query_plan_cache",
                    "enable_vector_rewrite",
                    "only_cache_query_tree",
                    "query_plan_cache_only_vector",
                    "query_plan_cache_data_version_check",
                    "query_plan_cache_single_flight_refresh",
                    "use_query_cache",
                )
            }
            line = "[MyScale PlanCache Stats] " + json.dumps(stats, ensure_ascii=False)
            print(line, flush=True)
            logging.getLogger(__name__).info(line)
            if parameters.get("plan_cache_stats_out"):
                write_stats_json(stats, parameters["plan_cache_stats_out"])
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).warning("Failed to collect plan-cache stats: %s", exc)


class MyScaleHNSWTypedDict(CommonTypedDict, MyScaleTypedDict, HNSWFlavor2): ...


@cli.command()
@click_parameter_decorators_from_typed_dict(MyScaleHNSWTypedDict)
def MyScale(**parameters: Unpack[MyScaleHNSWTypedDict]):
    _run_my_scale_command(parameters)


class MyScaleFTSTypedDict(CommonTypedDict, MyScaleTypedDict):
    """TypedDict for MyScale full-text search command parameters."""


@cli.command()
@click_parameter_decorators_from_typed_dict(MyScaleFTSTypedDict)
def MyScaleFTS(**parameters: Unpack[MyScaleFTSTypedDict]):
    """Run full-text search (Tantivy BM25) benchmark on MyScale."""
    if parameters.get("case_type") == "Performance1536D50K":
        parameters["case_type"] = "FTSBm25Performance"
    _run_my_scale_command(parameters)
