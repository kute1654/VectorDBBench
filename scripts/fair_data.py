"""Cohere input and exact cosine oracles for the controlled suite."""

import hashlib
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vectordb_bench import config
from vectordb_bench.backend.dataset import Dataset
from vectordb_bench.backend.filter import LabelFilter, NewIntFilter

SIZES = {"100k": 100_000, "1m": 1_000_000, "10m": 10_000_000}


def filters(n):
    spec = Dataset.COHERE.manager(n).data
    out = {"none": ("none", None)}
    for p in spec.scalar_label_percentages:
        label = LabelFilter(label_percentage=p).label_value
        out[label] = ("labels", label)
    for p in spec.scalar_int_rates:
        f = NewIntFilter(filter_rate=p, int_value=int(n * p))
        # NewIntFilter.int_rate truncates e.g. 99.5 and 99.8 on some versions.
        out[f"id_ge_{100 * p:g}p"] = ("id", f.int_value)
    return out


def filter_fractions(n):
    """Nominal fraction retained, including the inversion for ID lower bounds."""
    spec = Dataset.COHERE.manager(n).data
    result = {
        LabelFilter(label_percentage=p).label_value: p for p in spec.scalar_label_percentages
    }
    for p in spec.scalar_int_rates:
        # Integer arithmetic avoids floating-point drift at bucket boundaries.
        result[f"id_ge_{100 * p:g}p"] = (n - int(n * p)) / n
    return result


def files(scale):
    spec = Dataset.COHERE.manager(SIZES[scale]).data
    root = Path(config.DATASET_LOCAL_DIR) / "cohere" / spec.dir_name
    return [root / f for f in [spec.test_file, spec.scalar_labels_file, *spec.train_files]]


def fingerprint(paths):
    h = hashlib.sha256()
    for path in paths:
        h.update(path.name.encode())
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def read(scale):
    n = SIZES[scale]
    test, scalar, *train = files(scale)
    y = pq.read_table(scalar).sort_by("id")
    if not np.array_equal(y["id"].to_numpy(), np.arange(n)):
        raise ValueError("labels must cover every ID exactly once")
    labels = np.array(y["labels"].to_pylist())
    for col, val in filters(n).values():
        if col == "labels" and not np.any(labels == val):
            raise ValueError(f"missing label {val}")
    q = np.stack(pq.read_table(test)["emb"].to_numpy()).astype("f4")
    x = np.empty((n, 768), "f4")
    seen = np.zeros(n, bool)
    for f in train:
        for b in pq.ParquetFile(f).iter_batches(8192, columns=["id", "emb"]):
            ids = b.column(0).to_numpy()
            if ids.min() < 0 or ids.max() >= n or seen[ids].any() or len(np.unique(ids)) != len(ids):
                raise ValueError(f"ID mismatch in {f}")
            seen[ids] = True
            x[ids] = np.stack(b.column(1).to_numpy(zero_copy_only=False))
    if not seen.all() or q.shape != (1000, 768):
        raise ValueError("Cohere size mismatch")
    return x, labels, q


def unit(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("invalid embedding")
    return x / norm


def exact(x, labels, q, predicates, width=100):
    """Scan IDs backwards; snapshot cumulative top-K at integer boundaries."""
    q = unit(q)

    def empty():
        return np.full((len(q), width), -np.inf, "f4"), np.full((len(q), width), -1, "i4")

    def merge(prev, score, local, start):
        if not len(local):
            return prev
        s = score[:, local].copy(order="C")
        keep = min(width, len(local))
        pick = np.argpartition(s, -keep, axis=1)[:, -keep:]
        v = np.concatenate([prev[0], np.take_along_axis(s, pick, axis=1)], axis=1)
        ix = np.concatenate([prev[1], (start + local[pick]).astype("i4")], axis=1)
        order = np.lexsort((ix, -v), axis=1)[:, :width]
        return np.take_along_axis(v, order, axis=1), np.take_along_axis(ix, order, axis=1)

    by_label = {key: empty() for key, (col, _) in predicates.items() if col == "labels"}
    overall = empty()
    result = {}
    end = len(x)
    for lower in sorted({0, *[v for c, v in predicates.values() if c == "id"]}, reverse=True):
        while end > lower:
            start = max(lower, end - 16384)
            score = q @ unit(x[start:end]).T
            overall = merge(overall, score, np.arange(end - start), start)
            for key, prev in by_label.items():
                by_label[key] = merge(prev, score, np.flatnonzero(labels[start:end] == predicates[key][1]), start)
            end = start
        for key, (col, val) in predicates.items():
            if (col == "none" and lower == 0) or (col == "id" and val == lower):
                result[key] = overall[1]
    result.update({k: v[1] for k, v in by_label.items()})
    return result


def oracle(cache, scale, digest, x, labels, q, *, width=100):
    cache.mkdir(parents=True, exist_ok=True)
    suffix = "" if width == 100 else f"_k{width}"
    path = cache / f"cosine_v1_{scale}_{digest}{suffix}.npz"
    if not path.exists():
        gt = exact(x, labels, q, filters(len(x)), width=width)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, **gt)
        tmp.replace(path)
    with np.load(path) as a:
        return {key: a[key] for key in filters(len(x))}


def targets(gt, ack, indices, starts, k=10):
    """Top k among acknowledged batches. Never silently score truncated GT."""
    candidates = gt[indices]
    mask = (candidates >= 0) & (ack[candidates] <= starts[:, None])
    if (mask.sum(axis=1) < k).any():
        raise ValueError("insufficient committed GT candidates; increase oracle width")
    rows, cols = np.where(mask & (mask.cumsum(axis=1) <= k))
    return candidates[rows, cols].reshape(-1, k)
