from abc import abstractmethod
from typing import ClassVar, TypedDict

from pydantic import BaseModel, SecretStr

from ..api import DBCaseConfig, DBConfig, IndexType, MetricType


class MyScaleConfigDict(TypedDict):
    user: str
    password: str
    host: str
    port: int
    database: str
    secure: bool


class MyScaleConfig(DBConfig):
    _extra_empty_skip: ClassVar[frozenset[str]] = frozenset({"password"})

    user: str = "default"
    password: SecretStr | None = None
    host: str = "localhost"
    port: int = 8223
    db_name: str = "default"
    secure: bool = False

    def to_dict(self) -> MyScaleConfigDict:
        return {
            "host": self.host,
            "port": self.port,
            "database": self.db_name,
            "user": self.user,
            "password": self.password.get_secret_value() if self.password is not None else "",
            "secure": self.secure,
        }


class MyScaleIndexConfig(BaseModel, DBCaseConfig):
    metric_type: MetricType | None = None
    vector_data_type: str | None = "Float32"
    create_index_before_load: bool = False
    create_index_after_load: bool = True

    def parse_metric_str(self) -> str:
        if self.metric_type == MetricType.L2:
            return "L2"
        if self.metric_type == MetricType.COSINE:
            return "Cosine"
        if self.metric_type in (MetricType.IP, MetricType.DP):
            return "IP"
        return "L2"

    @abstractmethod
    def session_param(self):
        pass


class MyScaleHNSWConfig(MyScaleIndexConfig):
    M: int | None = 32
    efConstruction: int | None = 200
    ef: int | None = 100
    index: IndexType = IndexType.HNSW
    index_type: str = "HNSWFLAT"
    # Query plan cache / result cache session settings for MyScale.
    enable_query_plan_cache: bool = False
    enable_vector_rewrite: bool = False
    only_cache_query_tree: bool = False
    query_plan_cache_only_vector: bool = False
    query_plan_cache_data_version_check: bool = True
    query_plan_cache_single_flight_refresh: bool = True
    use_query_cache: bool = False

    def index_param(self) -> dict:
        return {
            "vector_data_type": self.vector_data_type,
            "metric_type": self.parse_metric_str(),
            "index_type": (self.index_type or "HNSWFLAT").upper(),
            "params": {
                "m": self.M if self.M is not None else 32,
                "ef_c": self.efConstruction if self.efConstruction is not None else 200,
            },
        }

    def search_param(self) -> dict:
        return {
            "metric_type": self.parse_metric_str(),
            "params": {"ef_s": self.ef if self.ef is not None else 100},
        }

    def session_param(self) -> dict:
        return {
            "allow_experimental_analyzer": 1,
            "enable_query_plan_cache": int(self.enable_query_plan_cache),
            "enable_vector_rewrite": int(self.enable_vector_rewrite),
            "only_cache_query_tree": int(self.only_cache_query_tree),
            "query_plan_cache_only_vector": int(self.query_plan_cache_only_vector),
            "query_plan_cache_data_version_check": int(self.query_plan_cache_data_version_check),
            "query_plan_cache_single_flight_refresh": int(self.query_plan_cache_single_flight_refresh),
            "use_query_cache": int(self.use_query_cache),
        }
