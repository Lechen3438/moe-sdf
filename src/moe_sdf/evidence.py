"""Aggregate per-design results and matched contrasts without pooling protocols."""

from collections import defaultdict

import numpy as np

# Test effects of the model, spatial gate, sampler, projection and adaptive gate.
CONTRASTS = (
    ("BM", "B0"),
    ("S1", "B0"),
    ("S1", "BM"),
    ("S2", "B0"),
    ("S2", "BM"),
    ("S1", "S0"),
    ("S2", "S1"),
    ("SF", "SR"),
    ("S1", "SF"),
    ("S1", "SR"),
    ("L1O", "L1"),
    ("L2", "L2I"),
    ("L2I", "L1"),
    ("L2", "L1O"),
    ("L3", "L1"),
    ("L3", "L1O"),
    ("L3", "L2"),
    ("L3", "S1"),
    ("L3", "S2"),
    ("L3", "B0"),
    ("L3", "BM"),
)
SUBSET_CONTRASTS = (
    ("B1", "B0"),
    ("D0", "B1"),
    ("P0", "D0"),
    ("P1", "D0"),
    ("P1", "P0"),
    ("S1", "P1"),
    ("L0", "S0"),
    ("L1", "L0"),
    ("L3", "P1"),
)


def group(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return dict(groups)


def avg(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(values)) if values else None


def as_bounded(row):
    """Keep fit metadata, but never copy surface scores from the raw field."""
    if row["status"] != "complete":
        return row
    if "bounded" not in row:
        raise ValueError("Projection scores missing for " + row["key"])
    cols = (
        "key",
        "dataset",
        "category",
        "id",
        "seed",
        "model",
        "status",
        "parameters",
        "state_bytes",
        "train_s",
        "steps",
        "threshold_s",
        "best_step",
        "export_bytes",
        "packed_bytes",
        "split",
    )
    return {**{k: row[k] for k in cols if k in row}, **row["bounded"]}


def surface_success(row):
    return int("mesh_failure" not in row and row.get("closed", False))


def sample_stats(rows, key):
    data = [avg(v, key) for v in group(rows, "id").values()]
    valid = [v for v in data if v is not None]
    return (
        float(np.mean(valid)) if valid else None,
        float(np.std(valid, ddof=1)) if len(valid) > 1 else None,
    )


def summary(rows, category=False, extended=False):
    output = []
    fields = [
        "mae",
        "rmse",
        "near_mae",
        "far_mae",
        "sign",
        "iou",
        "chamfer",
        "f005",
        "f01",
        "oriented",
        "absolute",
        "parameters",
        "train_s",
        "steps",
        "latency_us",
        "state_bytes",
        "mesh_s",
        "export_bytes",
    ]
    if extended:
        fields.extend(
            [
                "near_rmse",
                "far_rmse",
                "positive_mae",
                "negative_mae",
                "positive_rmse",
                "negative_rmse",
                "closed_rate",
                "best_step",
                "threshold_s",
                "packed_bytes",
                "geometry_bytes",
            ]
        )
    for dataset, data in group(rows, "dataset").items():
        for label, items in (
            group(data, "category") if category else {"all": data}
        ).items():
            for mid, runs in group(items, "model").items():
                valid = [
                    dict(r, closed_rate=surface_success(r))
                    for r in runs
                    if r["status"] == "complete"
                ]
                row = dict(
                    dataset=dataset,
                    category=label,
                    model=mid,
                    shapes=len(group(valid, "id")),
                    runs=len(valid),
                    failed=sum(r["status"] == "failed" for r in runs),
                    pending=sum(r["status"] == "pending" for r in runs),
                    mesh_failed=sum("mesh_failure" in r for r in valid),
                )
                if extended:
                    row.update(
                        closed=sum(r["closed_rate"] for r in valid),
                        reached=sum(r.get("threshold_s") is not None for r in valid),
                    )
                for key in fields:
                    row[key], row[key + "_sd"] = sample_stats(valid, key)
                output.append(row)
    return output


def matched_deltas(rows, left, right, metric, variant="raw"):
    """Match both sides on (source, file, training seed) before averaging seeds."""
    models = {left: {}, right: {}}
    for r in rows:
        if r["status"] != "complete" or r["model"] not in models:
            continue
        key = (r["dataset"], r["id"], r["seed"])
        if key in models[r["model"]]:
            raise ValueError(
                f"Non-unique model and seed for {key}. Split the protocols first."
            )
        models[r["model"]][key] = r
    first, second = models[left], models[right]
    paired = defaultdict(list)
    for key in sorted(first.keys() & second.keys()):
        a, b = first[key], second[key]
        for field in ("category", "split", "manifest_sha256", "source_sha256"):
            if a.get(field) != b.get(field):
                raise ValueError(f"Incompatible {field} for {key}")
        if variant in ("bounded", "effect"):
            a = as_bounded(a)
        if variant == "bounded":
            b = as_bounded(b)
        if metric == "closed_rate":
            va, vb = surface_success(a), surface_success(b)
        else:
            va, vb = a.get(metric), b.get(metric)
        if va is not None and vb is not None:
            paired[(key[0], key[1], a["category"])].append(float(va) - float(vb))
    return paired


def contrast(rows, left, right, metric="mae", variant="raw", resamples=5000):
    if variant not in ("raw", "bounded", "effect") or (
        (left == right) != (variant == "effect")
    ):
        raise ValueError(
            "Select distinct models, or use effect for a within-model projection"
        )
    deltas = matched_deltas(rows, left, right, metric, variant)
    if not deltas:
        return None
    values = defaultdict(list)
    for (dataset, _, category), diffs in deltas.items():
        values[(dataset, category)].append(np.mean(diffs))
    rng = np.random.default_rng(41)
    # Retain the number of matched designs in every triangle-count band.
    boot = np.zeros(resamples)
    for band in values.values():
        boot += rng.choice(band, (resamples, len(band))).sum(axis=1)
    lo, hi = np.quantile(boot / len(deltas), [0.025, 0.975])
    x = np.array([v for band in values.values() for v in band])
    leave_one_out = (x.sum() - x) / (len(x) - 1) if len(x) > 1 else None
    gain = (
        x
        if metric in ("iou", "closed_rate", "f01", "sign", "oriented", "absolute")
        else -x
    )
    return dict(
        variant=variant,
        model=left,
        reference=right,
        metric=metric,
        shapes=len(deltas),
        pairs=sum(len(v) for v in deltas.values()),
        delta=float(x.mean()),
        low=float(lo),
        high=float(hi),
        median_delta=float(np.median(x)),
        leave_one_out_min=float(leave_one_out.min())
        if leave_one_out is not None
        else None,
        leave_one_out_max=float(leave_one_out.max())
        if leave_one_out is not None
        else None,
        wins=int((gain > 0).sum()),
        ties=int((gain == 0).sum()),
        losses=int((gain < 0).sum()),
    )


def comparisons(rows, pairs=CONTRASTS, projected=True):
    plans = [(a, b, "raw") for a, b in pairs]
    if projected:
        plans += [(a, b, "bounded") for a, b in pairs]
        plans += [(m, m, "effect") for m in group(rows, "model")]
    return [
        result
        for left, right, kind in plans
        for metric in ("mae", "iou", "chamfer", "f01", "closed_rate")
        if (result := contrast(rows, left, right, metric, kind)) is not None
    ]


def subset_rows(main, extra):
    """Use the same units on both sides of the conditional-model comparison."""
    chosen = {(r["dataset"], r["id"], r["seed"]) for r in extra}
    return [r for r in main if (r["dataset"], r["id"], r["seed"]) in chosen] + extra


def routing_summary(rows):
    out = []
    for mid, items in group(rows, "model").items():
        valid = [
            dict(id=r["id"], **r["routing"])
            for r in items
            if "routing" in r and r["status"] == "complete"
        ]
        if not valid:
            continue
        row = dict(model=mid, shapes=len(group(valid, "id")), runs=len(valid))
        for key in (
            "ell",
            "ell_min",
            "ell_max",
            "entropy",
            "effective",
            "near_mass",
            "mid_mass",
            "far_mass",
            "near_mae",
            "mid_mae",
            "far_mae",
            "kernel_mae",
            "cache_max",
            "invalid",
            "clamped",
        ):
            row[key] = sample_stats(valid, key)[0]
        out.append(row)
    return out


def sampler_summary(rows):
    out = []
    for mid in ("SR", "SF", "S1"):
        data = [
            dict(id=r["id"], **r["sampling"])
            for r in rows
            if r["model"] == mid and r["status"] == "complete"
        ]
        if not data:
            continue
        for r in data:
            r["seconds"] = r["knn_s"] + r["select_s"]
        stats = dict(
            model=mid,
            method=data[0]["method"],
            runs=len(data),
            shapes=len(group(data, "id")),
        )
        for key in (
            "mean",
            "p95",
            "maximum",
            "spacing",
            "detail",
            "knn_s",
            "select_s",
            "seconds",
            "peak_traced_bytes",
        ):
            stats[key] = sample_stats(data, key)[0]
        stats["detail_runs"] = sum(r.get("detail") is not None for r in data)
        out.append(stats)
    return out


def sweep_summary(rows):
    out = []
    for kind, items in group(rows, "feature").items():
        for rank, cell in group(items, "rank").items():
            row = dict(feature=kind, rank=rank, draws=len(cell))
            for metric in ("mae", "grad_l2", "tv"):
                row[metric], row[metric + "_sd"] = sample_stats(cell, metric)
            for metric in (
                "cache_max",
                "cache_grad_max",
                "fp64_value_max",
                "fp64_grad_max",
            ):
                row[metric] = max(r[metric] for r in cell)
            row["min_den"] = min(r["den_min"] for r in cell)
            row["grad_misses"] = sum(r["grad_misses"] for r in cell)
            out.append(row)
    return out


def scale_summary(dev, sweep):
    base = [r for r in dev if r["model"] in ("S1", "L3") and r["seed"] == 0]
    valid = [
        dict(r, k=r["config"]["k"]) for r in base + sweep if r["status"] == "complete"
    ]
    out = []
    for k, items in sorted(group(valid, "k").items()):
        for row in summary(items):
            out.append(dict(k=k, **row))
    return out


def grid_summary(rows):
    out = []
    for variant, sets in group(rows, "variant").items():
        for resolution, items in group(sets, "resolution").items():
            for mid, cell in group(items, "model").items():
                row = dict(
                    model=mid,
                    variant=variant,
                    resolution=resolution,
                    samples=cell[0]["samples"],
                    runs=len(cell),
                    failed=sum("mesh_failure" in r for r in cell),
                    closed=sum(surface_success(r) for r in cell),
                )
                for metric in (
                    "chamfer",
                    "f005",
                    "f01",
                    "oriented",
                    "absolute",
                    "mesh_s",
                ):
                    row[metric], row[metric + "_sd"] = sample_stats(cell, metric)
                out.append(row)
    return out
