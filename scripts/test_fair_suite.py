import json
from contextlib import contextmanager
import queue
import numpy as np
import pytest
import fair_suite as suite
from fair_clients import condition
from fair_data import exact, filters, targets, files
from fair_plot import points


@pytest.mark.parametrize("scale,n", suite.SIZES.items())
def test_matrix(scale, n):
    expected = set(filters(n)) - {"none"}
    assert len(expected) == 30
    assert len(files(scale)) == (12 if scale == "10m" else 3)
    for engine in suite.CLIENTS:
        cells = list(suite.plan(scale, engine, [1, 3, 4, 5]))
        for exp in [3, 5]:
            assert {c[1] for c in cells if c[0] == exp} == expected
        assert len(cells) == (62 if engine == "pinecone" else 146)
        assert len([b for b in suite.groups(cells) if b[2] is not None]) == 31
    assert condition(filters(n)["id_ge_99.9p"]) == f"id >= {int(n * 0.999)}"
    assert condition(filters(n)["label_0.2p"]) == "labels = 'label_0.2p'"


def test_oracles():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(17000, 6))
    q = rng.normal(size=(5, 6))
    y = np.where(np.arange(len(x)) % 2, "A", "B")
    gt = exact(x, y, q, dict(none=("none", None), a=("labels", "A"), b=("id", 423)), 20)
    for name, mask in [("none", np.ones(len(x), bool)), ("a", y == "A"), ("b", np.arange(len(x)) >= 423)]:
        sim = q @ x.T / np.linalg.norm(x, axis=1)
        sim[:, ~mask] = -np.inf
        np.testing.assert_array_equal(gt[name], (-sim).argsort()[:, :20])
    ref = np.arange(20)[None, :]
    ack = np.arange(20) % 2
    assert targets(ref, ack, [0], np.array([0])).tolist() == [list(range(0, 20, 2))]
    with pytest.raises(ValueError):
        targets(ref, ack, [0], np.array([-1]))


def test_native_insert_only(monkeypatch):
    collected = []

    class Client:
        def insert(self, ids, x, y):
            assert y == [f"L{i}" for i in ids]
            collected.extend(ids)

    @contextmanager
    def connect(*args):
        yield Client()

    monkeypatch.setattr(suite, "connect", connect)
    ack = np.full(8, np.inf)
    writer = suite.Writer("mock", "t", np.array([f"L{i}" for i in range(8)]), ack)
    stream = suite.batches(np.ones((8, 2)), np.array([5, 2, 7, 1]), 2)
    suite.RatedMultiThreadingInsertRunner(4, writer, stream, batch_size=2).run_with_rate(queue.Queue())
    assert sorted(collected) == [1, 2, 5, 7]
    assert np.isfinite(ack).sum() == 4


def test_chart_refuses_mixed_tiers(tmp_path):
    (tmp_path / "complete").touch()
    p = tmp_path / "points.jsonl"
    row = dict(
        engine="ck",
        scale="100k",
        exp=1,
        k=10,
        concurrency=2,
        duration=1,
        warm=1,
        m=16,
        ef_c=128,
        ef_search=100,
        sha256="x",
    )
    p.write_text(
        "\n".join(
            json.dumps(dict(row, env={"tier": tier}, predicate="none", rate=None, batch=None))
            for tier in ["controlled", "smoke"]
        )
    )
    with pytest.raises(ValueError, match="mixed"):
        points([p])


def test_overlap_rejected(tmp_path):
    profile = tmp_path / "p.json"
    profile.write_text(
        json.dumps(
            dict(
                storage="ssd", version="v", exclusive=True, local=True, server_cpus=list(suite.os.sched_getaffinity(0))
            )
        )
    )
    with pytest.raises(ValueError, match="overlap"):
        suite.policy(suite.argparse.Namespace(engine="ck", tier="controlled", profile=profile))


def test_no_legacy_append(tmp_path, monkeypatch):
    import ck_experiment_suite as ck

    monkeypatch.setattr(ck, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(ck, "RAW_CSV", tmp_path / "raw.csv")
    ck.RAW_CSV.write_text("run,recall\n1,0.5\n")
    with pytest.raises(ValueError, match="schema mismatch"):
        ck.append_raw({})
    assert ck.RAW_CSV.read_text() == "run,recall\n1,0.5\n"


def test_local_emulator_is_opt_in(monkeypatch):
    assert "pinecone_local" not in suite.CLIENTS
    assert list(suite.plan("1m", "pinecone_local", [1, 3])) == []
    cells = list(suite.plan("100k", "pinecone_local", [1, 3, 4, 5]))
    assert len(cells) == 62
    assert all(c[2:] == (None, None, None) for c in cells)
    monkeypatch.setenv("PINECONE_INDEX_URL", "https://example.invalid")
    monkeypatch.setenv("PINECONE_API_KEY", "hosted-placeholder")
    with suite.connect("pinecone_local", "test") as local:
        assert local.url == "http://127.0.0.1:5081"
        assert not local.c.trust_env
        assert local.c.headers["Api-Key"] == "pclocal"
        assert local.c.headers["Connection"] == "close"
    with suite.connect("pinecone", "test") as cloud:
        assert cloud.url == "https://example.invalid"
        assert cloud.c.headers["Api-Key"] == "hosted-placeholder"


@pytest.mark.parametrize(
    "engine,tier", [("pinecone_local", "controlled"), ("pinecone_local", "online"), ("pinecone", "smoke")]
)
def test_local_and_hosted_tiers_cannot_mix(monkeypatch, engine, tier, capsys):
    monkeypatch.setattr(
        suite.sys, "argv", ["fair_suite.py", "run", "--engine", engine, "--scale", "100k", "--tier", tier]
    )
    with pytest.raises(SystemExit) as exc:
        suite.main()
    assert exc.value.code == 2
    assert ("emulator" if engine == "pinecone_local" else "online only") in capsys.readouterr().err


def test_read_mode_policy():
    args = suite.argparse.Namespace(
        engine="milvus", milvus_consistency=None, pinecone_local_connection=None, experiments=[1, 3]
    )
    assert suite.read_modes(args) == ["Strong"]
    args.milvus_consistency = ["Strong", "Session", "Bounded"]
    assert suite.read_modes(args) == args.milvus_consistency
    args.experiments = [4, 5]
    with pytest.raises(ValueError, match="streaming"):
        suite.read_modes(args)
    args.milvus_consistency = ["Session"]
    with pytest.raises(ValueError, match="streaming"):
        suite.read_modes(args)
    args.engine = "pinecone_local"
    with pytest.raises(ValueError, match="requires milvus"):
        suite.read_modes(args)


def test_modes_separate_traces_and_plots(tmp_path):
    from fair_summary import trace_name

    row = dict(
        engine="milvus",
        build="demo",
        scale="100k",
        exp=1,
        predicate="none",
        m=16,
        ef_c=100,
        ef_search=100,
        k=10,
        concurrency=16,
        duration=15,
        warm=5,
        rate=None,
        batch=None,
        rep=0,
        env={"tier": "smoke"},
        sha256="test",
        requests=100,
        rate_ok=True,
        qps=10,
        recall=0.9,
        avg_ms=3,
        p99_ms=7,
        underfill=0,
        load_s=5,
        index_s=6,
        ready_s=11,
        index_bytes=None,
        actual_rate=None,
    )
    other = dict(row, read_mode="Session", qps=2000)
    assert trace_name(row) == "demo_1_none_100.npy"
    assert trace_name(other) == "demo_1_none_100_Session.npy"
    p = tmp_path / "points.jsonl"
    p.write_text(json.dumps(row) + "\n" + json.dumps(other))
    result, tier = points([p])
    assert tier == "smoke"
    assert {r["db"]: r["qps"] for r in result} == {"milvus (Strong)": 10, "milvus (Session)": 2000}


def test_local_pool_rotation(monkeypatch):
    from unittest.mock import Mock

    with suite.connect("pinecone_local", "t") as c:
        post = Mock(return_value={"matches": [{"id": "7"}]})
        monkeypatch.setattr(c, "post", post)
        close = Mock()
        monkeypatch.setattr(c.c.get_adapter(c.url), "close", close)
        query = c.searcher(("none", None), None, [[0.0]], connection="keep-alive")
        assert c.c.headers["Connection"] == "keep-alive"
        for _ in range(32):
            assert query(0) == [7]
        close.assert_not_called()
        assert query(0) == [7]
        close.assert_called_once()
        assert post.call_count == 33


def test_local_reconnect_is_opt_in_and_bounded(monkeypatch):
    from unittest.mock import Mock
    from requests.exceptions import ConnectionError

    with suite.connect("pinecone_local", "t") as c:
        post = Mock(
            side_effect=[
                ConnectionError(),
                ConnectionError(),
                {"matches": [{"id": "7"}]},
                ConnectionError(),
                ConnectionError(),
            ]
        )
        monkeypatch.setattr(c, "post", post)
        direct = c.searcher(("none", None), None, [[0.0]], connection="keep-alive")
        with pytest.raises(ConnectionError):
            direct(0)
        assert c.reconnects == 0 and post.call_count == 1
        query = c.searcher(("none", None), None, [[0.0]], connection="keep-alive-reconnect")
        assert query(0) == [7]
        assert c.reconnects == 1 and post.call_count == 3
        with pytest.raises(ConnectionError):
            query(0)
        assert c.reconnects == 2 and post.call_count == 5


def test_serial_fixed_hnsw_grid():
    from serial_queue import jobs, ENGINES
    from vector_plan import CONCURRENCIES, EF_SEARCH, TOP_K, build_groups, matrix, metadata, stream_order

    assert "msdb" not in ENGINES
    assert len(list(jobs(1))) == 5
    for _, engine, scale, opts, count in jobs(1):
        assert scale == "1m" and opts == ["--fixed-hnsw"]
        cells = list(matrix(scale, engine, (1,)))
        assert count == len(cells) * len(CONCURRENCIES) * len(TOP_K) == 36
        assert {(r[2], r[3]) for r in cells} == {(32, 200)}
        assert {r[4] for r in cells} == set(EF_SEARCH)
        assert len(build_groups(cells)) == 1

    assert len(list(jobs(1, smoke=True))) == 5
    assert {job[2] for job in jobs(1, smoke=True)} == {"100k"}
    filtered = list(matrix("1m", "ms", (5,)))
    assert {metadata("1m", r[1])[0] for r in filtered} == {"极低", "低", "中", "高"}
    assert len(build_groups(filtered)) == 30 * 2
    assert all(len(trials) == 6 for trials in build_groups(filtered).values())
    from serial_queue import concurrencies

    static_filtered = list(matrix("1m", "ms", (3,)))
    assert len(static_filtered) == 27
    assert {r[4] for r in static_filtered} == {200, None}
    assert {metadata("1m", r[1])[1] for r in static_filtered} == {
        .001, .002, .005, .01, .02, .05, .1, .2, .5
    }
    assert all(r[1].startswith("label_") for r in static_filtered)
    assert {r[5] for r in static_filtered} == {"in_traversal", "post", "pre_flat"}
    assert sum(job[-1] for job in jobs(3, smoke=True)) == 234
    assert sum(job[-1] for job in jobs(3)) == 702
    assert concurrencies(3, True) == (16,)
    rounds = [stream_order(list(EF_SEARCH), r, 3) for r in range(3)]
    totals = [sum(order.index(ef) for order in rounds) for ef in EF_SEARCH]
    assert max(totals) - min(totals) == 1


def test_top100_filtered_recall_respects_available_count():
    # The predicate matches only 80 documents, of which 50 are acknowledged.
    gt = np.array([list(range(80)) + [-1] * 20])
    ack = np.array([0.] * 50 + [100.] * 30)
    samples = np.array([[1., 1.5, 0, *range(50), *([-1] * 50)]])
    result = suite.metrics(samples, gt, ack, 0., slice(None))
    assert result["recall"] == 1
    assert result["underfill"] == 0


def test_clickhouse_literal_has_one_array_dimension():
    from fair_clients import ch_vector_literal

    assert ch_vector_literal([1.25, -2.0], "cast") == "cast('[1.25,-2]','Array(Float32)')"
    assert ch_vector_literal([1.25, -2.0], "cast_array") == "CAST([1.25,-2] AS Array(Float32))"
    assert ch_vector_literal([1.25, -2.0], "normal") == "[1.25,-2]"


@pytest.mark.parametrize("strategy", ["in_traversal", "post", "unfiltered"])
def test_ms_native_filter_sql(strategy):
    from unittest.mock import Mock
    from fair_clients import CH

    db = CH.__new__(CH)
    db.ck, db.t = False, "vectors"
    native = Mock()
    native.execute.side_effect = lambda sql, **kwargs: (
        [("ReadWithHybridSearch",)] if sql.startswith("EXPLAIN ") else [(1,)]
    )
    pred = ("none", None) if strategy == "unfiltered" else ("labels", "label_5p")
    search = db.searcher(pred, 200, [[1.0, 0.0]], filter_strategy=strategy, native=native, check_plan=True)
    assert search(0) == [1]
    for call in native.execute.call_args_list:
        sql = call.args[0]
        assert "distance('ef_s=200')" in sql and "cosineDistance" not in sql
    with pytest.raises(ValueError, match="native distance"):
        db.searcher(pred, 200, [[1.0, 0.0]], filter_strategy="pre_exact")
