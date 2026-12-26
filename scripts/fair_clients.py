"""One private resource per build. Endpoints are never taken from legacy scripts."""

import json
import os
import struct
import time
from contextlib import contextmanager


def wait(check, timeout=7200):
    end = time.monotonic() + timeout
    while not check():
        if time.monotonic() >= end:
            raise TimeoutError("index/count not ready")
        time.sleep(1)


def condition(pred):
    col, val = pred
    if col == "id":
        return f"id >= {int(val)}"
    if col == "labels":
        return f"labels = '{val}'"
    return ""


def literal(v):
    return "[" + ",".join(format(x, ".9g") for x in v) + "]"


CH_SQL_FORMS = ("normal", "cast", "cast_array", "raw_bytes", "raw_bytes_x")


def ch_vector_literal(values, form):
    if form in ("raw_bytes", "raw_bytes_x"):
        encoded = struct.pack(f"<{len(values)}f", *values).hex()
        binary = f"unhex('{encoded}')" if form == "raw_bytes" else f"x'{encoded}'"
        return f"reinterpret({binary}, 'Array(Float32)')"
    array = literal(values)
    if form == "normal":
        return array
    if form == "cast_array":
        return f"CAST({array} AS Array(Float32))"
    if form == "cast":
        return f"cast('{array}','Array(Float32)')"
    raise ValueError(f"Unknown ClickHouse SQL form: {form}")


class CH:
    def __init__(self, engine, name, **kw):
        import clickhouse_connect

        self.t = name
        self.ck = engine == "ck"
        self.c = clickhouse_connect.get_client(
            host="127.0.0.1",
            port=dict(ck=8123, ms=8223, msdb=int(os.getenv("FAIR_MSDB_PORT", "8224")))[engine],
            settings={"max_threads": int(os.environ["FAIR_CH_MAX_THREADS"])}
            if "FAIR_CH_MAX_THREADS" in os.environ
            else {},
            username=os.getenv("FAIR_CH_USER", "default"),
            password=os.getenv("FAIR_CH_PASSWORD", ""),
            database="default",
            send_receive_timeout=7200,
        )

    def create(self, m, ec, *, native_row_scan=False, min_bytes_to_build_vector_index=None):
        options = []
        if native_row_scan:
            options.append("float_vector_search_metric_type='Cosine'")
        if min_bytes_to_build_vector_index is not None:
            options.append(f"min_bytes_to_build_vector_index={int(min_bytes_to_build_vector_index)}")
        settings = " SETTINGS " + ", ".join(options) if options else ""
        self.c.command(
            f"CREATE TABLE {self.t} (id UInt32, embedding Array(Float32) CODEC(NONE), labels LowCardinality(String), "
            f"CONSTRAINT same_length CHECK length(embedding)=768) ENGINE=MergeTree ORDER BY id{settings}"
        )

    def insert(self, ids, x, y):
        self.c.insert(table=self.t, data=[ids, x, y], column_names=["id", "embedding", "labels"], column_oriented=True)

    def verify(self, n):
        if self.c.query(f"SELECT count(),uniqExact(id) FROM {self.t}").result_rows[0][:2] != (n, n):
            raise ValueError("row count or ID mismatch")

    def build(self, m, ec, n, *, flat=False):
        self.c.command(f"OPTIMIZE TABLE {self.t} FINAL")
        start = time.monotonic()
        where = f"database='default' AND table='{self.t}' AND name='vec_idx'"
        if self.ck:
            self.c.command(
                f"ALTER TABLE {self.t} ADD INDEX vec_idx embedding TYPE vector_similarity('hnsw','cosineDistance',768,'f32',{m},{ec}) GRANULARITY 100000000"
            )
            self.c.command(f"ALTER TABLE {self.t} MATERIALIZE INDEX vec_idx SETTINGS mutations_sync=2")
            size = self.c.command(f"SELECT sum(data_compressed_bytes) FROM system.data_skipping_indices WHERE {where}")
            if not size:
                raise ValueError("empty CK vector index")
        else:
            index_definition = "FLAT('metric_type=Cosine')" if flat else f"HNSWFLAT('metric_type=Cosine','m={m}','ef_c={ec}')"
            self.c.command(f"ALTER TABLE {self.t} ADD VECTOR INDEX vec_idx embedding TYPE {index_definition}")

            def ready():
                rows = self.c.query(
                    f"SELECT status,total_parts,parts_with_vector_index FROM system.vector_indices WHERE {where}"
                ).result_rows
                if rows and rows[0][0] == "Error":
                    raise RuntimeError("index build failed")
                return rows and rows[0][0] == "Built" and rows[0][1] == rows[0][2] > 0

            wait(ready)
            if flat:
                metadata = self.c.query(f"SELECT type FROM system.vector_indices WHERE {where}").result_rows
                if len(metadata) != 1 or metadata[0][0].upper() != "FLAT":
                    raise RuntimeError(f"Expected a built FLAT vector index: {metadata}")
                print(f"MS FLAT exact index verified: {self.t}", flush=True)
            size = self.c.command(f"SELECT sum(disk_usage_bytes) FROM system.vector_index_segments WHERE {where}")
        return time.monotonic() - start, size or None

    def prepare_row_scan(self):
        self.c.command(f"OPTIMIZE TABLE {self.t} FINAL")
        count = self.c.command(
            f"SELECT count() FROM system.vector_indices WHERE database='default' AND table='{self.t}'"
        )
        ddl = self.c.query(f"SHOW CREATE TABLE {self.t}").result_rows[0][0]
        if int(count) != 0 or "float_vector_search_metric_type" not in ddl or "'Cosine'" not in ddl:
            raise RuntimeError(f"Expected an index-free native cosine scan: {ddl}")
        print(f"MS native row scan verified: {self.t}, cosine metric, no vector index", flush=True)
        return None, None

    def index_layout(self):
        parts = self.c.query(
            "SELECT name, rows, marks FROM system.parts WHERE database='default' AND table={table:String} AND active ORDER BY name",
            parameters={"table": self.t},
        ).result_rows
        return [dict(name=name, rows=rows, marks=marks) for name, rows, marks in parts]

    def merge_snapshot(self):
        params = {"table": self.t}
        where = " WHERE database='default' AND table={table:String}"
        sources = {
            "parts": ("system.parts", "name, rows, marks, level, secondary_indices_compressed_bytes", " AND active"),
            "merges": ("system.merges", "result_part_name, source_part_names, progress, elapsed", ""),
        }
        if not self.ck:
            sources.update(
                vector_indices=("system.vector_indices", "name, status, total_parts, parts_with_vector_index", ""),
                vector_segments=("system.vector_index_segments", "*", ""),
            )
        snapshot = {}
        for key, (table, columns, suffix) in sources.items():
            try:
                result = self.c.query(f"SELECT {columns} FROM {table}{where}{suffix}", parameters=params)
                snapshot[key] = [dict(zip(result.column_names, row)) for row in result.result_rows]
            except Exception as exc:
                snapshot[key] = {"error": str(exc)}
                if key == "parts":
                    snapshot["parts_basic"] = self.index_layout()
        return snapshot

    def vector_profile_events(self):
        rows = self.c.query(
            "SELECT event, value FROM system.events "
            "WHERE match(event, '(?i)vector|hnsw|selectedrows|selectedmarks|selectedparts')"
        ).result_rows
        return dict(rows)

    def searcher(self, pred, ef, q, *, sql_form=None, filter_strategy=None, native=None, fetch=100, top_k=10,
                 check_plan=False):
        expr = condition(pred)
        where = ((" WHERE " if self.ck else " PREWHERE ") + expr) if expr else ""
        settings = {"hnsw_candidate_list_size_for_search": ef, "vector_search_with_rescoring": 0} if self.ck else {}
        dist = "cosineDistance" if self.ck else f"distance('ef_s={ef}')"
        if filter_strategy is not None:
            settings.update(max_threads=9, use_query_cache=0)
            if self.ck and expr:
                settings["vector_search_filter_strategy"] = "prefilter" if filter_strategy == "pre_exact" else "postfilter"
                if filter_strategy == "post":
                    settings["vector_search_index_fetch_multiplier"] = fetch / top_k
            elif not self.ck and filter_strategy == "pre_exact":
                raise ValueError("MS filtered searches must use the native distance function")
            elif not self.ck and filter_strategy in ("pre_flat", "pre_row_scan"):
                dist = "distance"
                if filter_strategy == "pre_row_scan":
                    settings["enable_brute_force_vector_search"] = 1
        form = sql_form or "cast"
        if sql_form:
            settings["use_query_cache"] = 0
            supported = {
                row[0]
                for row in self.c.query(
                    "SELECT name FROM system.settings WHERE name IN ('vector_query_plan_cache','enable_query_plan_cache')"
                ).result_rows
            }
            settings.update({name: 0 for name in supported})
        sqls = []
        for v in q:
            distance = f"{dist}(embedding,{ch_vector_literal(v, form)})"
            if not self.ck and filter_strategy == "post":
                sqls.append(
                    f"SELECT id FROM (SELECT id, labels, {distance} AS dis FROM {self.t} "
                    f"ORDER BY dis LIMIT {fetch}) WHERE {expr} ORDER BY dis LIMIT {top_k}"
                )
            elif sql_form:
                sqls.append(f"SELECT id, {distance} AS dis FROM {self.t}{where} ORDER BY dis LIMIT {top_k}")
            else:
                sqls.append(f"SELECT id FROM {self.t}{where} ORDER BY {distance} LIMIT {top_k}")
        if check_plan:
            if native is None:
                raise ValueError("MS plan verification requires native TCP")
            plan = "\n".join(row[0] for row in native.execute("EXPLAIN " + sqls[0], settings=settings))
            if "ReadWithHybridSearch" not in plan:
                raise RuntimeError(f"MS query did not use the vector search plan: {plan}")
            print(f"MS vector plan verified: {pred}, {filter_strategy}, ef_s={ef}, top_k={top_k}", flush=True)
        if native is not None and check_plan and not self.ck and os.getenv("MS_SCAN_SAMPLES"):
            from ms_insert_diagnostics import sample_search
            import time
            last = 0.0

            def sampled(i):
                nonlocal last
                if time.monotonic() - last >= 5:
                    last = time.monotonic()
                    return sample_search(native, sqls[i], settings, os.environ["MS_SCAN_SAMPLES"], self.t, top_k)
                return [r[0] for r in native.execute(sqls[i], settings=settings)]
            return sampled
        if native is not None:
            return lambda i: [r[0] for r in native.execute(sqls[i], settings=settings)]
        return lambda i: [r[0] for r in self.c.query(sqls[i], settings=settings).result_rows]

    def drop(self):
        self.c.command(f"DROP TABLE {self.t} SYNC")


class PG:
    def __init__(self, engine, name, **kw):
        import psycopg

        self.t = name
        self.rs = engine == "pgvecto_rs"
        self.c = psycopg.connect(os.environ[engine.upper() + "_DSN"], autocommit=True, connect_timeout=15)
        self.c.execute("SET statement_timeout = '2h'")

    def create(self, m, ec):
        self.c.execute(f"CREATE TABLE {self.t}(id bigint PRIMARY KEY,embedding vector(768),labels text)")

    def insert(self, ids, x, y):
        with self.c.cursor().copy(f"COPY {self.t} (id,embedding,labels) FROM STDIN") as cp:
            for i, v, l in zip(ids, x, y):
                cp.write_row((i, literal(v), l))

    def verify(self, n):
        if self.c.execute(f"SELECT count(*) FROM {self.t}").fetchone()[0] != n:
            raise ValueError("count")

    def build(self, m, ec, n):
        start = time.monotonic()
        if self.rs:
            from pgvecto_rs.types import Hnsw, IndexOption
            from psycopg import sql

            options = IndexOption(index=Hnsw(m=m, ef_construction=ec), threads=4)
            self.c.execute(
                sql.SQL(
                    f"CREATE INDEX {self.t}_idx ON {self.t} USING vectors (embedding vector_cos_ops) WITH (options={{}})"
                ).format(sql.Literal(options.dumps()))
            )
        else:
            self.c.execute(
                f"CREATE INDEX {self.t}_idx ON {self.t} USING hnsw (embedding vector_cosine_ops) WITH (m={m},ef_construction={ec})"
            )
        took = time.monotonic() - start
        self.c.execute(f"ANALYZE {self.t}")
        return took, self.c.execute(f"SELECT pg_relation_size('{self.t}_idx')").fetchone()[0]

    def cache_evidence(self, vector, ef, *, top_k=10):
        self.c.execute("CHECKPOINT")
        settings = self.c.execute(
            "SELECT current_setting('shared_buffers'), pg_size_bytes(current_setting('shared_buffers')), "
            "pg_relation_size(%s), pg_table_size(%s)",
            (f"{self.t}_idx", self.t),
        ).fetchone()
        self.c.execute(f"SET hnsw.ef_search={ef}")
        plans = self.c.execute(
            f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) SELECT id FROM {self.t} "
            f"ORDER BY embedding <=> %s::vector LIMIT {top_k}",
            (literal(vector),),
        ).fetchone()[0]
        return dict(
            shared_buffers=settings[0],
            buffer_bytes=settings[1],
            index_bytes=settings[2],
            table_bytes=settings[3],
            plan=plans,
        )

    def searcher(self, pred, ef, q, *, top_k=10, filter_strategy=None, check_plan=False):
        param = "vectors.hnsw_ef_search" if self.rs else "hnsw.ef_search"
        self.c.execute(f"SET {param}={ef}")
        expr = condition(pred)
        where = " WHERE " + expr if expr else ""
        vectors = [literal(v) for v in q]
        sql = f"SELECT id FROM {self.t}{where} ORDER BY embedding <=> %s::vector LIMIT {top_k}"
        if filter_strategy == "pre_exact":
            sql = (
                f"SELECT id FROM {self.t}{where} ORDER BY (embedding <=> %s::vector) + 0 LIMIT {top_k}"
            )
        elif filter_strategy in ("unfiltered", "post", "iterative"):
            self.c.execute("SET enable_seqscan=off")
            self.c.execute("SET enable_bitmapscan=off")
            scan = "strict_order" if filter_strategy == "iterative" else "off"
            self.c.execute(f"SET hnsw.iterative_scan={scan}")
            if pred[0] == "id":
                sql = sql.replace("id >=", "(id + 0) >=")
        if check_plan and filter_strategy in ("unfiltered", "post", "iterative", "pre_exact"):
            plan = self.c.execute("EXPLAIN (FORMAT JSON) " + sql, (vectors[0],)).fetchone()[0][0]["Plan"]
            uses_hnsw = f'"Index Name": "{self.t}_idx"' in json.dumps(plan)
            if uses_hnsw != (filter_strategy != "pre_exact"):
                raise RuntimeError(f"Unexpected pgvector plan for {filter_strategy}: {plan}")
        return lambda i: [
            r[0]
            for r in self.c.execute(sql, (vectors[i],))
        ]

    def drop(self):
        self.c.execute(f"DROP TABLE {self.t}")


class Qdrant:
    def __init__(self, name, *, prefer_grpc=False, **kw):
        from qdrant_client import QdrantClient, models

        self.t = name
        self.mod = models
        self.c = QdrantClient(
            url=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"), api_key=os.getenv("QDRANT_API_KEY"),
            prefer_grpc=prefer_grpc, grpc_port=int(os.getenv("QDRANT_GRPC_PORT", "6334")), timeout=120,
        )

    def create(self, m, ec, *, force_graph=False):
        a = self.mod
        hnsw = dict(m=m, ef_construct=ec)
        if force_graph:
            # Qdrant 1.20.4 requires at least 10 KiB (about three 768d vectors).
            hnsw["full_scan_threshold"] = 10
        self.c.create_collection(
            self.t,
            vectors_config=a.VectorParams(size=768, distance=a.Distance.COSINE),
            hnsw_config=a.HnswConfigDiff(**hnsw),
            optimizers_config=a.OptimizersConfigDiff(indexing_threshold=0, default_segment_number=1),
        )

    def insert(self, ids, x, y):
        self.c.upsert(
            self.t,
            self.mod.Batch(ids=ids, vectors=x, payloads=[dict(id=i, labels=l) for i, l in zip(ids, y)]),
            wait=True,
        )

    def create_filter_indexes(self, *, include_id=True):
        a = self.mod
        if include_id:
            self.c.create_payload_index(self.t, "id", a.PayloadSchemaType.INTEGER, wait=True)
        self.c.create_payload_index(self.t, "labels", a.PayloadSchemaType.KEYWORD, wait=True)

    def filter_telemetry(self):
        """Return cumulative query-path counters from the isolated server."""
        from urllib.request import urlopen

        with urlopen(os.environ["QDRANT_URL"] + "/telemetry?details_level=4&per_collection=true", timeout=15) as response:
            data = json.load(response)["result"]
        counts = {}

        def visit(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    if key.startswith("filtered_") and isinstance(child, dict) and "count" in child:
                        counts[key] = counts.get(key, 0) + child["count"]
                    else:
                        visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)

        visit(data)
        return counts

    def verify(self, n):
        if self.c.count(self.t, exact=True).count != n:
            raise ValueError("count")

    def build(self, m, ec, n):
        start = time.monotonic()
        self.c.update_collection(self.t, optimizers_config=self.mod.OptimizersConfigDiff(indexing_threshold=100))

        def ready():
            info = self.c.get_collection(self.t)
            return info.status == self.mod.CollectionStatus.GREEN and (info.indexed_vectors_count or 0) >= n

        wait(ready)
        return time.monotonic() - start, None

    def searcher(self, pred, ef, q, *, filter_strategy=None, top_k=10):
        a = self.mod
        col, val = pred
        flt = None
        if col != "none":
            cond = (
                a.FieldCondition(key=col, range=a.Range(gte=val))
                if col == "id"
                else a.FieldCondition(key=col, match=a.MatchValue(value=val))
            )
            flt = a.Filter(must=[cond])
        params = dict(hnsw_ef=ef)
        if filter_strategy == "pre_exact":
            params["exact"] = True
        if filter_strategy == "acorn":
            params["acorn"] = a.AcornSearchParams(enable=True, max_selectivity=1.0)
        search_params = a.SearchParams(**params)
        return lambda i: [
            p.id
            for p in self.c.query_points(
                self.t,
                query=q[i],
                query_filter=flt,
                limit=top_k,
                with_payload=False,
                with_vectors=False,
                search_params=search_params,
            ).points
        ]

    def drop(self):
        self.c.delete_collection(self.t)


class Milvus:
    def __init__(self, name, **kw):
        from pymilvus import MilvusClient

        self.t = name
        self.c = MilvusClient(
            uri=os.getenv("MILVUS_URI", "http://127.0.0.1:19530"), token=os.getenv("MILVUS_TOKEN", "")
        )

    def create(self, m, ec):
        from pymilvus import DataType as D

        s = self.c.create_schema(auto_id=False, enable_dynamic_field=False)
        s.add_field("id", D.INT64, is_primary=True)
        s.add_field("embedding", D.FLOAT_VECTOR, dim=768)
        s.add_field("labels", D.VARCHAR, max_length=64)
        self.c.create_collection(self.t, schema=s, consistency_level="Strong")

    def insert(self, ids, x, y):
        result = self.c.insert(self.t, [dict(id=i, embedding=v, labels=l) for i, v, l in zip(ids, x, y)])
        if result["insert_count"] != len(ids):
            raise ValueError("partial Milvus insert")

    def build(self, m, ec, n, *, force_merge=False):
        self.c.flush(self.t)
        start = time.monotonic()
        idx = self.c.prepare_index_params()
        idx.add_index(
            field_name="embedding",
            index_name="vec_idx",
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": m, "efConstruction": ec},
        )
        self.c.create_index(self.t, idx, timeout=7200)

        def ready():
            info = self.c.describe_index(self.t, "vec_idx")
            return str(info["state"]) == "Finished" and int(info["indexed_rows"]) >= n

        wait(ready)
        if force_merge:
            merge_start = time.monotonic()
            result = self.c.optimize(self.t, target_size="4GB", timeout=7200)
            if result.status != "success" or result.compaction_id <= 0:
                raise RuntimeError(f"Milvus Force Merge did not submit a compaction task: {result}")
            self.merge_evidence = dict(
                mode="force_merge", job=result.compaction_id, target_size=result.target_size,
                seconds=time.monotonic() - merge_start, progress=[str(s) for s in result.progress],
            )
        self.c.load_collection(self.t)
        if force_merge:
            self.merge_evidence["segments"] = [
                {"id": str(s.segment_id), "rows": s.num_rows} for s in self.c.list_loaded_segments(self.t)
            ]
            if sum(s["rows"] for s in self.merge_evidence["segments"]) != n:
                raise RuntimeError(f"Unexpected Milvus segment layout: {self.merge_evidence}")
        return time.monotonic() - start, None

    def verify(self, n):
        if self.c.query(self.t, filter="", output_fields=["count(*)"])[0]["count(*)"] != n:
            raise ValueError("count")

    def searcher(self, pred, ef, q, *, consistency="Strong", top_k=10, filter_strategy=None):
        expr = condition(pred).replace(" = ", " == ")
        params = {"metric_type": "COSINE", "params": {"ef": ef}}
        if filter_strategy == "iterative":
            params["hints"] = "iterative_filter"
        return lambda i: [
            hit["id"]
            for hit in self.c.search(
                self.t,
                data=[q[i]],
                limit=top_k,
                filter=expr,
                consistency_level=consistency,
                search_params=params,
            )[0]
        ]

    def drop(self):
        self.c.drop_collection(self.t)


class Pinecone:
    """Preprovisioned cosine index. Unique namespace, new IDs only."""

    def __init__(self, name, **kw):
        import requests

        self.t = name
        self.c = requests.Session()
        self.url = os.environ["PINECONE_INDEX_URL"].rstrip("/")
        if not self.url.startswith("https://"):
            raise ValueError("HTTPS required")
        self.c.headers.update({"Api-Key": os.environ["PINECONE_API_KEY"]})

    def post(self, path, **body):
        r = self.c.post(self.url + "/" + path, json=body, timeout=120, allow_redirects=False)
        r.raise_for_status()
        return r.json()

    def create(self, m, ec):
        info = self.post("describe_index_stats")
        if info["dimension"] != 768 or self.t in info.get("namespaces", {}):
            raise ValueError("unexpected index")

    def insert(self, ids, x, y):
        for start in range(0, len(ids), 80):
            rows = [
                dict(id=str(i), values=v, metadata=dict(id=i, labels=l))
                for i, v, l in zip(ids[start : start + 80], x[start : start + 80], y[start : start + 80])
            ]
            if self.post("vectors/upsert", namespace=self.t, vectors=rows)["upsertedCount"] != len(rows):
                raise ValueError("partial insert")

    def verify(self, n):
        wait(
            lambda: self.post("describe_index_stats").get("namespaces", {}).get(self.t, {}).get("vectorCount") == n, 600
        )

    def build(self, m, ec, n):
        return None, None

    def searcher(self, pred, ef, q):
        col, val = pred
        opts = {} if col == "none" else {"filter": {col: {"$gte" if col == "id" else "$eq": val}}}
        return lambda i: [
            int(p["id"])
            for p in self.post(
                "query", namespace=self.t, vector=q[i], topK=10, includeValues=False, includeMetadata=False, **opts
            )["matches"]
        ]

    def drop(self):
        self.post("vectors/delete", namespace=self.t, deleteAll=True)


class PineconeLocal(Pinecone):
    """EOL local index emulator. Never use hosted API keys or a remote URL."""

    def __init__(self, name, **kw):
        import requests

        self.t = name
        self.c = requests.Session()
        self.c.trust_env = False
        self.url = "http://127.0.0.1:5081"
        self.c.headers.update({"Api-Key": "pclocal", "Connection": "close"})

    def searcher(self, pred, ef, q, *, connection="close"):
        # The local emulator can reset a pooled socket during long runs.
        # Retry only in the explicitly labelled read-only diagnostic.
        import requests

        self.reconnects = 0
        search = super().searcher(pred, ef, q)
        if connection == "close":
            return search
        if connection not in ("keep-alive", "keep-alive-reconnect"):
            raise ValueError("unexpected local connection mode")
        self.c.headers["Connection"] = "keep-alive"
        opened = time.monotonic()
        calls = 0

        def pooled(i):
            nonlocal calls, opened
            now = time.monotonic()
            if calls >= 32 or now - opened >= 8:
                self.c.get_adapter(self.url).close()
                calls, opened = 0, now
            calls += 1
            try:
                return search(i)
            except requests.exceptions.ConnectionError:
                if connection != "keep-alive-reconnect":
                    raise
                self.reconnects += 1
                self.c.get_adapter(self.url).close()
                calls, opened = 1, time.monotonic()
                return search(i)

        return pooled


CLIENTS = dict(ck=CH, ms=CH, msdb=CH, pgvector=PG, pgvecto_rs=PG, qdrant=Qdrant, milvus=Milvus, pinecone=Pinecone)


@contextmanager
def connect(engine, name, **options):
    adapter = PineconeLocal if engine == "pinecone_local" else CLIENTS[engine]
    client = adapter(engine=engine, name=name, **options)
    try:
        yield client
    finally:
        client.c.close()
