"""Uniform sampling and normal-variation weighted farthest point sampling."""

import tracemalloc
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree


def variation(p, n):
    ids = cKDTree(p).query(p, k=min(17, len(p)))[1][:, 1:]
    diff = 1 - np.einsum("ij,ikj->ik", n, n[ids]).clip(-1, 1)
    raw = diff.mean(1)
    return np.clip(raw / max(np.quantile(raw, 0.95), 1e-6), 0, 1)


def sample(p, n, k: int, method: str, seed: int, alpha=1.0, scores=None):
    if not 1 <= k <= len(p) or alpha < 0:
        raise ValueError("Require 1 <= K <= L and nonnegative alpha")
    rng = np.random.default_rng(seed)
    if method == "random":
        return rng.choice(len(p), k, replace=False)
    if method not in ("fps", "geometry"):
        raise ValueError("Unknown sampler")
    weights = 1
    if method == "geometry":
        weights = (1 + alpha * (variation(p, n) if scores is None else scores)) ** 2
    first = rng.integers(len(p))
    nearest = np.full(len(p), np.inf, dtype=p.dtype)
    out = np.empty(k, dtype=int)
    for i in range(k):
        j = first if i == 0 else np.argmax(nearest * weights)
        out[i] = j
        delta = p - p[j]
        np.minimum(nearest, np.einsum("ij,ij->i", delta, delta), out=nearest)
        nearest[j] = -1
    return out


def audit_sampling(p, n, audit, k, method, seed, alpha):
    tracemalloc.start()
    start = perf_counter()
    scores = variation(p, n) if method == "geometry" else None
    t = perf_counter()
    ids = sample(p, n, k, method, seed, alpha, scores)
    stop = perf_counter()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    if scores is None:
        scores = variation(p, n)
    tree = cKDTree(p[ids])
    dist = tree.query(audit)[0]
    high = p[scores >= 0.8]
    return ids, dict(
        knn_s=t - start,
        select_s=stop - t,
        peak_traced_bytes=peak,
        mean=float(dist.mean()),
        p95=float(np.quantile(dist, 0.95)),
        maximum=float(dist.max()),
        spacing=float(tree.query(p[ids], k=2)[0][:, 1].mean()) if k > 1 else None,
        detail=float((tree.query(high)[0] < 0.1).mean()) if len(high) else None,
    )
