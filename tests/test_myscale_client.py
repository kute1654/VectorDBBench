"""Offline unit tests for the MyScale search/filter/index SQL (no live MyScale)."""

import sys
import types

try:
    import clickhouse_connect  # noqa: F401
except ImportError:
    _cc = types.ModuleType("clickhouse_connect")
    _driver = types.ModuleType("clickhouse_connect.driver")
    _driver.Client = object
    _cc.driver = _driver
    _cc.get_client = None
    sys.modules["clickhouse_connect"] = _cc
    sys.modules["clickhouse_connect.driver"] = _driver

import pytest

from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import IndexType, MetricType
from vectordb_bench.backend.clients.myscale.config import (
    MyScaleFtsConfig,
    MyScaleHNSWConfig,
    MyScaleHybridConfig,
)
from vectordb_bench.backend.clients.myscale.myscale import MyScale
from vectordb_bench.backend.filter import LabelFilter, NewIntFilter

DB_CONFIG = {
    "host": "127.0.0.1",
    "port": 8223,
    "user": "default",
    "password": "",
    "database": "default",
    "secure": False,
}


class FakeConn:
    def __init__(self):
        self.queries = []
        self.commands = []
        self.items = []

    def close(self):
        pass

    def query(self, sql, parameters=None, settings=None):
        self.queries.append((sql, parameters))
        if "FROM system.vector_indices" in sql and "count()" in sql:
            return types.SimpleNamespace(result_rows=[(0,)])
        if "FROM system.vector_indices" in sql:
            return types.SimpleNamespace(result_rows=[("Built", "")])
        if "TextSearch(" in sql or "HybridSearch(" in sql or "distance(" in sql:
            return types.SimpleNamespace(result_rows=[(3, 0.1), (1, 0.2)])
        return types.SimpleNamespace(result_rows=[])

    def command(self, sql, settings=None):
        self.commands.append(sql)

    def insert(self, **kwargs):
        self.inserted = kwargs
        self.items.append(kwargs)
        return 0


@pytest.fixture(autouse=True)
def _no_server(monkeypatch):
    monkeypatch.setattr(MyScale, "_create_connection", lambda self, **kwargs: FakeConn())


def _client(metric_type=MetricType.L2, ef=64, with_scalar_labels=False):
    config = MyScaleHNSWConfig(
        M=16,
        efConstruction=128,
        ef=ef,
        metric_type=metric_type,
    )
    client = MyScale(
        dim=4,
        db_config=DB_CONFIG,
        db_case_config=config,
        with_scalar_labels=with_scalar_labels,
    )
    client.conn = FakeConn()
    return client


def _fts_client(fts_params=None):
    config = MyScaleFtsConfig(fts_params=fts_params or {})
    client = MyScale(dim=0, db_config=DB_CONFIG, db_case_config=config)
    client.conn = FakeConn()
    return client


def _hybrid_client(**kwargs):
    config = MyScaleHybridConfig(
        M=16,
        efConstruction=128,
        ef=kwargs.pop("ef", 64),
        metric_type=kwargs.pop("metric_type", MetricType.COSINE),
        **kwargs,
    )
    client = MyScale(dim=4, db_config=DB_CONFIG, db_case_config=config)
    client.conn = FakeConn()
    return client


def test_search_l2_sql():
    client = _client(metric_type=MetricType.L2, ef=64)
    assert client.search_embedding([0.1, 0.2, 0.3, 0.4], k=10) == [3, 1]
    sql, params = client.conn.queries[0]
    assert "distance('ef_s=64')(embedding, {query:Array(Float32)}) AS dis" in sql
    assert "ORDER BY dis ASC" in sql
    assert "LIMIT {k:UInt32}" in sql
    assert params == {"query": [0.1, 0.2, 0.3, 0.4], "k": 10}


def test_search_ip_sql_desc():
    client = _client(metric_type=MetricType.IP, ef=None)
    client.search_embedding([0.1, 0.2, 0.3, 0.4], k=5)
    sql, _ = client.conn.queries[0]
    assert "metric_type=" not in sql
    assert "'ef_s=100'" in sql
    assert "ORDER BY dis DESC" in sql


def test_prepare_filter_label_and_int():
    client = _client(with_scalar_labels=True)
    client.prepare_filter(LabelFilter(label_percentage=0.05))
    client.search_embedding([0.1, 0.2, 0.3, 0.4], k=10)
    sql, _ = client.conn.queries[0]
    assert "PREWHERE labels = 'label_5p'" in sql

    client.prepare_filter(NewIntFilter(filter_rate=0.01, int_value=500))
    client.search_embedding([0.1, 0.2, 0.3, 0.4], k=10)
    sql, _ = client.conn.queries[1]
    assert "PREWHERE id >= 500" in sql


def test_optimize_creates_index_and_waits():
    client = _client(metric_type=MetricType.COSINE, ef=128)
    client.conn.commands.clear()
    client.optimize()
    joined = "\n".join(client.conn.commands)
    assert "OPTIMIZE TABLE default.MyScaleVectorCollection FINAL" in joined
    assert (
        "ADD VECTOR INDEX myscale_index embedding TYPE HNSWFLAT('metric_type=Cosine', 'm=16', 'ef_c=128')"
        in joined
    )
    assert "SYSTEM WAIT BUILDING VECTOR INDICES MyScaleVectorCollection" in joined


def test_insert_without_and_with_labels():
    client = _client(with_scalar_labels=False)
    n, err = client.insert_embeddings([[0.1, 0.2, 0.3, 0.4]], [7])
    assert (n, err) == (1, None)
    assert client.conn.inserted["column_names"] == ["id", "embedding"]

    client = _client(with_scalar_labels=True)
    n, err = client.insert_embeddings([[0.1, 0.2, 0.3, 0.4]], [7], labels_data=["label_5p"])
    assert (n, err) == (1, None)
    assert client.conn.inserted["column_names"] == ["id", "embedding", "labels"]
    assert client.conn.inserted["data"][2] == ["label_5p"]


def test_fts_case_config_registration():
    assert DB.MyScale.case_config_cls(IndexType.FTS) is MyScaleFtsConfig


def test_fts_table_ddl():
    client = _fts_client()
    client.conn.commands.clear()
    client._create_table(0)
    ddl = client.conn.commands[0]
    assert "CREATE TABLE IF NOT EXISTS default.MyScaleVectorCollection" in ddl
    assert "doc_id String" in ddl
    assert "text String" in ddl
    assert "filter_id UInt64 DEFAULT 0" in ddl
    assert "ORDER BY doc_id" in ddl


def test_fts_insert_and_search_sql():
    client = _fts_client()
    n, err = client.insert_documents(["hello world", "foo bar"], ["doc1", "doc2"], filter_ids=[10, None])
    assert (n, err) == (2, None)
    inserted = client.conn.inserted
    assert inserted["column_names"] == ["doc_id", "text", "filter_id"]
    assert inserted["data"] == [["doc1", "doc2"], ["hello world", "foo bar"], [10, 0]]
    assert inserted["column_oriented"] is True

    client.prepare_filter(NewIntFilter(filter_rate=0.01, int_field="filter_id", int_value=5))
    assert client.search_documents("hello, world!", k=3) == ["3", "1"]
    sql, params = client.conn.queries[0]
    assert "TextSearch(text, {query:String}) AS dis" in sql
    assert "PREWHERE filter_id >= 5" in sql
    assert "ORDER BY dis DESC" in sql
    assert "LIMIT {k:UInt32}" in sql
    assert params == {"query": "hello world", "k": 3}


def test_fts_optimize_creates_materializes_and_waits():
    client = _fts_client(fts_params={"text": {"tokenizer": {"type": "default"}}})
    client.conn.commands.clear()
    client.conn.queries.clear()
    client.optimize()
    joined = "\n".join(client.conn.commands)
    assert (
        "ADD INDEX IF NOT EXISTS myscale_fts_index (text) "
        "TYPE fts('{\"text\":{\"tokenizer\":{\"type\":\"default\"}}}') GRANULARITY 1"
    ) in joined
    assert "MATERIALIZE INDEX myscale_fts_index" in joined
    assert any("TextSearch(text, {query:String}) AS dis" in sql for sql, _ in client.conn.queries)


def test_hybrid_table_ddl_and_optimize():
    client = _hybrid_client()
    client.conn.commands.clear()
    client._create_table(4)
    ddl = client.conn.commands[0]
    assert "doc_id String" in ddl
    assert "embedding Array(Float32) CODEC(NONE)" in ddl
    assert "text String" in ddl
    assert "CONSTRAINT same_length CHECK length(embedding) = 4" in ddl
    assert "ORDER BY doc_id" in ddl

    client.conn.commands.clear()
    client.optimize()
    joined = "\n".join(client.conn.commands)
    assert "ADD VECTOR INDEX myscale_index embedding TYPE HNSWFLAT" in joined
    assert "SYSTEM WAIT BUILDING VECTOR INDICES MyScaleVectorCollection" in joined
    assert "ADD INDEX IF NOT EXISTS myscale_fts_index (text) TYPE fts('{}') GRANULARITY 1" in joined
    assert "MATERIALIZE INDEX myscale_fts_index" in joined


def test_hybrid_insert_and_search_sql():
    client = _hybrid_client(ef=96)
    n, err = client.insert_hybrid_documents(
        embeddings=[[0.1, 0.2, 0.3, 0.4]],
        texts=["hello world"],
        doc_ids=["doc1"],
        filter_ids=[7],
    )
    assert (n, err) == (1, None)
    inserted = client.conn.inserted
    assert inserted["column_names"] == ["doc_id", "embedding", "text", "filter_id"]
    assert inserted["column_type_names"] == ["String", "Array(Float32)", "String", "UInt64"]
    assert inserted["data"][0] == ["doc1"]

    assert client.search_hybrid([0.1, 0.2, 0.3, 0.4], "hello, world!", k=2) == ["3", "1"]
    sql, params = client.conn.queries[0]
    assert (
        "HybridSearch('dense_ef_s=96', 'fusion_type=RRF', 'fusion_k=60')"
        "(embedding, text, {query:Array(Float32)}, {query_text:String}) AS dis"
    ) in sql
    assert params == {
        "query": [0.1, 0.2, 0.3, 0.4],
        "query_text": "hello world",
        "k": 2,
    }


def test_hybrid_search_scann_uses_dense_alpha():
    client = _hybrid_client(index_type="SCANN", dense_alpha=1.5, fusion_type="RSF", fusion_weight=0.25)
    client.search_hybrid([0.1, 0.2, 0.3, 0.4], "hello", k=2)
    sql, _ = client.conn.queries[0]
    assert "HybridSearch('dense_alpha=1.5', 'fusion_type=RSF', 'fusion_weight=0.25')" in sql
