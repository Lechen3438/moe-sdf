"""Uniform sampling and normal-variation weighted farthest point sampling."""

import tracemalloc
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree


def variation(p, n):
    k_out = min(49, len(p))
    if k_out <= 1:
        return np.zeros(len(p), dtype=p.dtype)
    ids = cKDTree(p).query(p, k=k_out)[1][:, 1:]
    diff = 1.0 - np.einsum("ij,ikj->ik", n, n[ids]).clip(-1.0, 1.0)
    k_in = min(8, diff.shape[1])
    var_in = diff[:, :k_in].mean(1)
    var_out = diff.mean(1)
    # Favor regions with broad curvature while avoiding unstable 1D knife-edge creases.
    raw = var_out * np.exp(-4.0 * var_in)
    active = raw[raw > 1e-6]
    scale = float(np.quantile(active, 0.95)) if len(active) else 1.0
    return np.clip(raw / max(scale, 1e-6), 0.0, 1.0)


def sample(p, n, k: int, method: str, seed: int, alpha=1.0, scores=None):
    if not 1 <= k <= len(p) or alpha < 0:
        raise ValueError("Require 1 <= K <= L and nonnegative alpha")
    rng = np.random.default_rng(seed)
    if method == "random":
        return rng.choice(len(p), k, replace=False)
    if method not in ("fps", "geometry"):
        raise ValueError("Unknown sampler")
    first = int(rng.integers(len(p)))
    nearest = np.full(len(p), np.inf, dtype=p.dtype)
    out = np.empty(k, dtype=int)
    for i in range(k):
        j = first if i == 0 else int(np.argmax(nearest))
        out[i] = j
        delta = p - p[j]
        np.minimum(nearest, np.einsum("ij,ij->i", delta, delta), out=nearest)
        nearest[j] = -1.0
    if method == "geometry" and alpha > 0 and k < len(p):
        s = variation(p, n) if scores is None else scores
        w = 1.0 + 0.5 * alpha * s
        cur = out.copy()
        for _ in range(4):
            assign = cKDTree(p[cur]).query(p)[1]
            used = set()
            nxt = cur.copy()
            for m in range(k):
                idx = np.flatnonzero(assign == m)
                placed = False
                if len(idx) > 0:
                    wm = w[idx][:, None]
                    mean_n = (wm * n[idx]).sum(0)
                    norm_n = np.linalg.norm(mean_n)
                    if norm_n > 1e-6:
                        coherent = idx[(n[idx] @ (mean_n / norm_n)) >= 0.0]
                        if len(coherent) > 0:
                            idx = coherent
                            wm = w[idx][:, None]
                    centroid = (wm * p[idx]).sum(0) / wm.sum()
                    order = np.argsort(((p[idx] - centroid) ** 2).sum(1))
                    for cand in idx[order]:
                        c_int = int(cand)
                        if c_int not in used:
                            nxt[m] = c_int
                            used.add(c_int)
                            placed = True
                            break
                if not placed:
                    fallback = (
                        int(cur[m])
                        if int(cur[m]) not in used
                        else next(i for i in range(len(p)) if i not in used)
                    )
                    nxt[m] = fallback
                    used.add(fallback)
            cur = nxt
        out = cur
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
