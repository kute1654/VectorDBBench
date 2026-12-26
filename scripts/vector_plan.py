"""Common settings and filter cases for the fixed-HNSW comparison."""

from fair_data import filter_fractions, filters, SIZES

ENGINES = ("ck", "ms", "milvus", "qdrant", "pgvector")
M, EF_C = 32, 200
EF_SEARCH = (100, 200, 300, 400, 500, 600)
FILTER_EF_SEARCH = 200
MILESTONE_RATES = (2000, 5000)
CONCURRENCIES = (16, 32, 64)
TOP_K = (10, 100)
POSTFILTER_MULTIPLIER = 10
FILTER_STRATEGIES = {
    "ck": ("pre_exact", "post"),
    "ms": ("in_traversal", "post"),
    "milvus": ("pre", "iterative"),
    "qdrant": ("pre_exact", "auto", "acorn"),
    "pgvector": ("pre_exact", "post", "iterative"),
}


def filter_level(fraction):
    if fraction <= 0.005:
        return "极低"
    if fraction <= 0.05:
        return "低"
    if fraction <= 0.20:
        return "中"
    return "高"


def matrix(scale, engine, experiments):
    if engine not in ENGINES:
        return
    for exp in experiments:
        if exp in (1, 4):
            predicates, strategies = ("none",), ("unfiltered",)
        elif exp == 3:
            predicates = tuple(key for key, (col, _) in filters(SIZES[scale]).items() if col == "labels")
            strategies = ("pre_flat", *FILTER_STRATEGIES[engine]) if engine == "ms" else FILTER_STRATEGIES[engine]
        elif exp == 5:
            predicates, strategies = tuple(filters(SIZES[scale]))[1:], FILTER_STRATEGIES[engine]
        else:
            raise ValueError(f"Fixed HNSW is a vector-only plan, got {exp}")
        for key in predicates:
            for strategy in strategies:
                if strategy == "pre_flat":
                    yield exp, key, None, None, None, strategy
                    continue
                for ef in (FILTER_EF_SEARCH,) if exp == 3 else EF_SEARCH:
                    yield exp, key, M, EF_C, ef, strategy


def build_groups(cells):
    result = {}
    for exp, key, m, ec, ef, strategy in cells:
        # Each streaming build is dedicated to one predicate and one strategy.
        stream = (key, strategy) if exp in (4, 5) else None
        result.setdefault((m, ec, stream), []).append((exp, key, ef, strategy))
    return result


def stream_order(trials, rep, repeats):
    if len(trials) == 6 and repeats == 3:
        # Across three rounds each width occupies three distinct positions,
        # with position sums differing by at most one.
        orders = ((0, 1, 2, 3, 4, 5), (4, 5, 0, 1, 2, 3), (3, 2, 5, 4, 1, 0))
        return [trials[i] for i in orders[rep]]
    offset = rep * len(trials) // repeats
    return trials[offset:] + trials[:offset]


def metadata(scale, key):
    fraction = filter_fractions(SIZES[scale]).get(key)
    return (filter_level(fraction), fraction) if fraction is not None else (None, None)
