"""Wrapper around the MyScaleDB vector database over VectorDB."""

import logging
import time
from contextlib import contextmanager
from copy import copy
from typing import Any

import clickhouse_connect
from clickhouse_connect.driver import Client

from vectordb_bench.backend.filter import Filter, FilterOp
from vectordb_bench.backend.payload import PayloadProfile

from ..api import VectorDB
from .config import MyScaleConfigDict, MyScaleIndexConfig

log = logging.getLogger(__name__)


class MyScale(VectorDB):
    """MyScale vector client (HNSWFLAT vector index + optional scalar label filter)."""

    name = "MyScale"
    thread_safe = False
    supported_filter_types: list[FilterOp] = [
        FilterOp.NonFilter,
        FilterOp.NumGE,
        FilterOp.StrEqual,
    ]

    def __init__(
        self,
        dim: int,
        db_config: MyScaleConfigDict,
        db_case_config: MyScaleIndexConfig,
        collection_name: str = "MyScaleVectorCollection",
        drop_old: bool = False,
        with_scalar_labels: bool = False,
        **kwargs: Any,
    ):
        self.db_config = db_config
        self.case_config = db_case_config
        self.table_name = collection_name
        self.dim = dim
        self.with_scalar_labels = with_scalar_labels

        self.index_param = self.case_config.index_param()
        self.search_param = self.case_config.search_param()

        self._index_name = "myscale_index"
        self._primary_field = "id"
        self._vector_field = "embedding"
        self._label_field = "labels"
        self._where_clause = ""
        self._index_created = False

        self.conn = self._create_connection()
        if drop_old:
            log.info(f"MyScale client drop table : {self.table_name}")
            self._drop_table()
            self._create_table(dim)
            if getattr(self.case_config, "create_index_before_load", False):
                self._create_index()
        self.conn.close()
        self.conn = None

    @contextmanager
    def init(self) -> None:
        self.conn = self._create_connection()
        try:
            yield
        finally:
            self.conn.close()
            self.conn = None

    def copy_for_thread(self) -> "VectorDB":
        db_copy = copy(self)
        db_copy.conn = None
        return db_copy

    def _create_connection(self, **kwargs: Any) -> Client:
        return clickhouse_connect.get_client(**self.db_config)

    def _fq_table(self) -> str:
        return f'{self.db_config["database"]}.{self.table_name}'

    def _drop_table(self):
        assert self.conn is not None, "Connection is not initialized"
        try:
            self.conn.command(f"DROP TABLE IF EXISTS {self._fq_table()} SYNC")
        except Exception as e:
            log.warning(f"Failed to drop MyScale table {self._fq_table()}: {e}")
            raise e from None

    def _create_table(self, dim: int):
        assert self.conn is not None, "Connection is not initialized"
        try:
            columns = [
                f"{self._primary_field} UInt32",
                f'{self._vector_field} Array({self.index_param["vector_data_type"]}) CODEC(NONE)',
            ]
            if self.with_scalar_labels:
                columns.append(f"{self._label_field} String")
            columns.append(f"CONSTRAINT same_length CHECK length({self._vector_field}) = {dim}")
            query = (
                f"CREATE TABLE IF NOT EXISTS {self._fq_table()} "
                f"({', '.join(columns)}) "
                "ENGINE = MergeTree() "
                f"ORDER BY {self._primary_field}"
            )
            self.conn.command(query)
        except Exception as e:
            log.warning(f"Failed to create MyScale table {self.table_name}: {e}")
            raise e from None

    def _create_index(self):
        assert self.conn is not None, "Connection is not initialized"
        if self._index_created:
            return
        try:
            existing = self.conn.query(
                "SELECT count() FROM system.vector_indices "
                f"WHERE database = '{self.db_config['database']}' "
                f"AND table = '{self.table_name}' AND name = '{self._index_name}'"
            ).result_rows
            if existing and int(existing[0][0] or 0) > 0:
                self._index_created = True
                return
            index_param = self.case_config.index_param()
            metric = index_param["metric_type"]
            index_type = index_param.get("index_type") or "HNSWFLAT"
            params = [f"'metric_type={metric}'"]
            index_params = index_param.get("params", {})
            if index_params.get("m") is not None:
                params.append(f"'m={int(index_params['m'])}'")
            if index_params.get("ef_c") is not None:
                params.append(f"'ef_c={int(index_params['ef_c'])}'")
            query = (
                f"ALTER TABLE {self._fq_table()} "
                f"ADD VECTOR INDEX {self._index_name} {self._vector_field} "
                f"TYPE {index_type}({', '.join(params)})"
            )
            log.info(f"MyScale create vector index: {query}")
            self.conn.command(query)
            self._index_created = True
        except Exception as e:
            log.warning(f"Failed to create MyScale vector index on table {self.table_name}: {e}")
            raise e from None

    def _wait_index_built(self, timeout: int = 24 * 3600):
        assert self.conn is not None, "Connection is not initialized"
        start = time.time()
        while True:
            try:
                self.conn.command(f"SYSTEM WAIT BUILDING VECTOR INDICES {self.table_name}")
                return
            except Exception as e:
                rows = []
                try:
                    rows = self.conn.query(
                        f"SELECT status, latest_fail_reason FROM system.vector_indices "
                        f"WHERE database = '{self.db_config['database']}' "
                        f"AND table = '{self.table_name}' AND name = '{self._index_name}'"
                    ).result_rows
                except Exception:
                    pass
                if rows:
                    status = str(rows[0][0])
                    reason = rows[0][1] if len(rows[0]) > 1 else ""
                    if status.lower() == "error":
                        raise RuntimeError(f"MyScale vector index build failed: {reason or status}") from e
                    if status.lower() == "built":
                        return
                if time.time() - start > timeout:
                    raise TimeoutError(
                        f"Timeout waiting for MyScale vector index {self._index_name} on {self.table_name}: {e}"
                    ) from e
                time.sleep(min(2 ** min(int(time.time() - start), 5), 10))

    def optimize(self, data_size: int | None = None):
        """Prepare the table for search after loading.

        Follows the VectorDBBench convention used by Milvus/Elasticsearch clients:
        finish pending writes, create the vector index when it was configured
        after load, and wait until the index is ready.  It does not require a
        forced merge down to one part unless the engine's own optimize does so;
        when the index was created before load, we only wait for index readiness.
        """
        assert self.conn is not None, "Connection is not initialized"
        if not self._index_created:
            try:
                self.conn.command(f"OPTIMIZE TABLE {self._fq_table()} FINAL")
            except Exception as e:
                log.warning(f"MyScale optimize table warning for {self.table_name}: {e}")
            self._create_index()
        self._wait_index_built()

    def prepare_filter(self, filters: Filter):
        if filters.type == FilterOp.NonFilter:
            self._where_clause = ""
        elif filters.type == FilterOp.NumGE:
            column = getattr(filters, "int_field", self._primary_field) or self._primary_field
            self._where_clause = f"PREWHERE {column} >= {int(filters.int_value)}"
        elif filters.type == FilterOp.StrEqual:
            column = getattr(filters, "label_field", self._label_field) or self._label_field
            value = str(filters.label_value).replace("\\", "\\\\").replace("'", "\\'")
            self._where_clause = f"PREWHERE {column} = '{value}'"
        else:
            raise ValueError(f"Not support Filter for MyScale - {filters}")

    def insert_embeddings(
        self,
        embeddings: list[list[float]],
        metadata: list[int],
        labels_data: list[str] | None = None,
        tenant_labels_data: list[str] | None = None,
        **kwargs: Any,
    ) -> tuple[int, Exception | None]:
        assert self.conn is not None, "Connection is not initialized"
        try:
            vector_type = f'Array({self.index_param["vector_data_type"]})'
            if self.with_scalar_labels:
                labels = labels_data if labels_data is not None else [""] * len(metadata)
                items = [metadata, embeddings, list(labels)]
                column_names = [self._primary_field, self._vector_field, self._label_field]
                column_type_names = ["UInt32", vector_type, "String"]
            else:
                items = [metadata, embeddings]
                column_names = [self._primary_field, self._vector_field]
                column_type_names = ["UInt32", vector_type]
            self.conn.insert(
                table=self.table_name,
                data=items,
                column_names=column_names,
                column_type_names=column_type_names,
                column_oriented=True,
            )
            return len(metadata), None
        except Exception as e:
            log.warning(f"Failed to insert data into MyScale table ({self.table_name}), error: {e}")
            return 0, e

    def search_embedding(
        self,
        query: list[float],
        k: int = 100,
        payload_profile: PayloadProfile = PayloadProfile.IDS_ONLY,
        tenant: str | None = None,
        **kwargs: Any,
    ) -> list[int]:
        assert self.conn is not None, "Connection is not initialized"
        metric = self.case_config.parse_metric_str()
        ef_s = self.search_param.get("params", {}).get("ef_s")
        dist_args = []
        if ef_s is not None:
            dist_args.append(f"'ef_s={int(ef_s)}'")
        if dist_args:
            dist_expr = (
                f"distance({', '.join(dist_args)})"
                f"({self._vector_field}, {{query:Array(Float32)}}) AS dis"
            )
        else:
            dist_expr = f"distance({self._vector_field}, {{query:Array(Float32)}}) AS dis"
        direction = "DESC" if metric == "IP" else "ASC"
        where = f"{self._where_clause} " if self._where_clause else ""
        sql = (
            f"SELECT {self._primary_field}, {dist_expr} "
            f"FROM {self._fq_table()} "
            f"{where}"
            f"ORDER BY dis {direction} "
            "LIMIT {k:UInt32}"
        )
        result = self.conn.query(
            sql,
            parameters={"query": query, "k": int(k)},
            settings=self.case_config.session_param(),
        ).result_rows
        return [int(row[0]) for row in result]
