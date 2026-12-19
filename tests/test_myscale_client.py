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

from vectordb_bench.backend.clients.api import MetricType
from vectordb_bench.backend.clients.myscale.config import MyScaleHNSWConfig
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

    def close(self):
        pass

    def query(self, sql, parameters=None, settings=None):
        self.queries.append((sql, parameters))
        return types.SimpleNamespace(result_rows=[(3, 0.1), (1, 0.2)])

    def command(self, sql, settings=None):
        self.commands.append(sql)

    def insert(self, **kwargs):
        self.inserted = kwargs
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
