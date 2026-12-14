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
CONTROL_CONTRASTS = (
    ("SFix", "S0"),
    ("S1", "SFix"),
    ("S1", "SNoPlane"),
    ("S3", "S2"),
    ("S3", "S1"),
    ("S3", "B0"),
)
REPLICATION_CONTRASTS = (
    ("S3", "S2"),
    ("S3", "S1"),
    ("S2", "S1"),
    ("S1", "B0"),
    ("S3", "B0"),
    ("L3", "B0"),
    ("L3", "L2"),
    ("L3", "S1"),
)
TIME_CONTRASTS = (
    ("BM", "B0"),
    ("SF", "B0"),
    ("S1", "B0"),
    ("S2", "B0"),
    ("S3", "B0"),
    ("S3", "S1"),
    ("S3", "S2"),
    ("S1", "SF"),
    ("L3", "L2"),
    ("L3", "B0"),
    ("L3", "S1"),
    ("L3", "S3"),
)

CENTER_CLOCK_CONTRASTS = (
    ("L4", "L3"),
    ("L4", "S3"),
    ("L3", "S3"),
    ("S3", "B0"),
    ("L3", "B0"),
    ("L4", "B0"),
)
CENTER_CONTRASTS = tuple(
    (f"{model}@{k}", f"{ref}@{k}" if ref != "B0" else ref)
    for k in (512, 64)
    for model, ref in CENTER_CLOCK_CONTRASTS
) + tuple((f"{model}@512", f"{model}@64") for model in ("S3", "L3", "L4"))


def group(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return dict(groups)


def check_curve(row: dict, curve: list[dict]) -> None:
    """Reconstruct validation-only checkpoint selection and threshold time."""
    if not curve or any(
        a["step"] >= b["step"] or a["seconds"] >= b["seconds"]
        for a, b in zip(curve, curve[1:])
    ):
        raise ValueError(f"Missing or out-of-order history for {row['key']}")
    if any(
        r["step"] <= 0
        or r["seconds"] <= 0
        or r["mae"] < 0
        or not np.isfinite([r["seconds"], r["mae"], r["loss"]]).all()
        for r in curve
    ):
        raise ValueError(f"Invalid history for {row['key']}")
    best = min(curve, key=lambda r: r["mae"])
    crossed = next(
        (r["seconds"] for r in curve if r["mae"] <= row["config"]["threshold"]), None
    )
    if (
        best["step"] != row["best_step"]
        or best["mae"] != row["val_mae"]
        or curve[-1]["step"] != row["steps"]
        or curve[-1]["seconds"] != row["train_s"]
        or crossed != row["threshold_s"]
    ):
        raise ValueError(
            f"Validation record differs from the fitted result for {row['key']}"
        )


def learning_summary(primary, elapsed, history, controls=()):
    """Restrict both training curves to the very same seed-0 objects and models."""
    keys = {r["key"] for r in elapsed if r["status"] == "complete"}
    output = []
    for name, source in (("main", primary + list(controls)), ("matched_time", elapsed)):
        data = [r for r in source if r["key"] in keys and r["status"] == "complete"]
        if {r["key"] for r in data} != keys or len(data) != len(keys):
            raise ValueError(f"Unmatched training schedules for {name}")
        for model, runs in group(data, "model").items():
            visits = defaultdict(list)
            for run in runs:
                study = "controls" if name == "main" and model == "S3" else name
                curve = history[study]["runs"][run["key"]]["curve"]
                check_curve(run, curve)
                for i, r in enumerate(curve, 1):
                    visits[i].append(r)
            for i, items in visits.items():
                output.append(
                    dict(
                        study=name,
                        model=model,
                        visit=i,
                        fits=len(items),
                        mean_step=avg(items, "step"),
                        mean_seconds=avg(items, "seconds"),
                        val_mae=avg(items, "mae"),
                        ell=avg(items, "ell"),
                    )
                )
    return output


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
    return int("mesh_failure" not in row and bool(row.get("closed")))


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


def matched_fits(rows, left, right):
    """Pair successful fits on source, file and training seed."""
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
    for key in sorted(first.keys() & second.keys()):
        a, b = first[key], second[key]
        for field in ("category", "split", "manifest_sha256", "source_sha256"):
            if a.get(field) != b.get(field):
                raise ValueError(f"Incompatible {field} for {key}")
        yield a, b


def matched_deltas(rows, left, right, metric, variant="raw"):
    """Intersect available scores within each seed before averaging seeds."""
    paired = defaultdict(list)
    for a, b in matched_fits(rows, left, right):
        if variant in ("bounded", "effect"):
            a = as_bounded(a)
        if variant == "bounded":
            b = as_bounded(b)
        if metric == "closed_rate":
            va, vb = surface_success(a), surface_success(b)
        else:
            va, vb = a.get(metric), b.get(metric)
        if va is not None and vb is not None:
            paired[(a["dataset"], a["id"], a["category"])].append(float(va) - float(vb))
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


def validation_selection(rows):
    """Retain one exact model per seed, charging both fits. Ties go to S1."""
    selected = []
    for shared, local in matched_fits(rows, "S1", "S2"):
        a, b = shared.get("val_mae"), local.get("val_mae")
        if a is None or b is None or not np.isfinite([a, b]).all():
            raise ValueError(f"Missing or invalid validation metric for {shared['id']}")
        winner = shared if a <= b else local
        record = {
            field: winner.get(field)
            for field in (
                "dataset",
                "id",
                "category",
                "seed",
                "split",
                "manifest_sha256",
                "source_sha256",
                "mae",
                "iou",
                "chamfer",
                "f01",
                "closed",
                "packed_bytes",
            )
        }
        record.update(
            model="Select",
            status="complete",
            chosen_model=winner["model"],
            chosen_fit=winner["key"],
            validation_s1=a,
            validation_s2=b,
            train_s=shared["train_s"] + local["train_s"],
            steps=shared["steps"] + local["steps"],
        )
        selected.append(record)
    return selected


def selection_tables(rows):
    """Keep primary and replication estimates separate, even for the same policy."""
    selected, estimates, paired = [], [], []
    for dataset, cohort in group(rows, "dataset").items():
        choices = validation_selection(cohort)
        if not choices:
            continue
        selected.extend(choices)
        mean = dict(
            dataset=dataset,
            designs=len(group(choices, "id")),
            decisions=len(choices),
            selected_s1=sum(r["chosen_model"] == "S1" for r in choices),
            selected_s2=sum(r["chosen_model"] == "S2" for r in choices),
            mesh_failed=sum(r["chamfer"] is None for r in choices),
            closed=sum(surface_success(r) for r in choices),
        )
        for key in ("mae", "iou", "chamfer", "f01", "train_s", "steps", "packed_bytes"):
            mean[key], mean[key + "_sd"] = sample_stats(choices, key)
        estimates.append(mean)
        results = comparisons(
            cohort + choices, [("Select", "S1"), ("Select", "S2")], projected=False
        )
        paired.extend(dict(dataset=dataset, **r) for r in results)
    return dict(
        validation_selection=selected,
        selection_summary=estimates,
        selection_paired=paired,
    )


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
            for metric in ("direct_misses_vs_fp64", "cache_misses_vs_fp64"):
                if all(metric in r for r in cell):
                    row[metric] = sum(r[metric] for r in cell)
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


def anchor_tables(primary, extra):
    """Compare the same ten primary designs at three expert counts."""
    runs = subset_rows(primary, extra)
    labeled = [
        dict(r, model=f"{r['model']}@{r['config']['k']}")
        for r in runs
        if r["model"] in ("S1", "L3")
    ]
    by_k = [(f"L3@{k}", f"S1@{k}") for k in (64, 128, 512)]
    across_k = [(f"{m}@{k}", f"{m}@64") for m in ("S1", "L3") for k in (128, 512)]
    return dict(
        higher_k_summary=summary(labeled, extended=True),
        higher_k_paired=comparisons(labeled, by_k + across_k, projected=False),
    )


def rank_tables(higher, extra):
    """Compare capacity at K=512, keeping the original S1 and L3@128 controls."""
    labeled = [
        dict(r, model="S1" if r["model"] == "S1" else f"L3-R{r['config']['rank']}")
        for r in higher + extra
        if r["config"]["k"] == 512
    ]
    pairs = [(f"L3-R{rank}", "S1") for rank in (128, 256, 512)]
    pairs += [(f"L3-R{rank}", "L3-R128") for rank in (256, 512)]
    return dict(
        rank_budget_summary=summary(labeled, extended=True),
        rank_budget_paired=comparisons(labeled, pairs, projected=False),
    )


def center_labels(rows):
    """Label sweeps before averaging. B0 has no anchors and appears only once."""
    return [
        dict(r, model=f"{r['model']}@{r['config']['k']}") if r["model"] != "B0" else r
        for r in rows
    ]


def center_export_tables(rows):
    """Preserve both the size and the fitted identity of each landmark cache."""
    totals, errors = [], []
    for k, group_k in group(rows, "k").items():
        for model, fits in group(group_k, "model").items():
            ranks = {r["rank"] for r in fits}
            sizes = {r["hot_bytes"] for r in fits}
            if len(sizes) != 1 or len(ranks) != 1:
                raise ValueError(f"Inconsistent export dimensions for {model} at {k}")
            movement, movement_sd = sample_stats(fits, "mean_displacement")
            totals.append(
                dict(
                    model=model,
                    k=k,
                    rank=next(iter(ranks)),
                    designs=len(group(fits, "id")),
                    fits=len(fits),
                    hot_bytes=next(iter(sizes)),
                    packed_mae=sample_stats(fits, "mae")[0],
                    mean_displacement=movement,
                    displacement_sd=movement_sd,
                    max_displacement=max(r["max_displacement"] for r in fits),
                    volume_flips=sum(r["volume_flips"] for r in fits),
                )
            )
            errors.extend(dict(model=model, k=k, **t) for t in packed_summary(fits))
    return {"centers_export_summary": totals, "centers_precision": errors}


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


def grid_contrasts(rows):
    """Compare sampling grids on matched fields. Keep failed extractions in closure."""
    plans = (
        ("raw_256", "raw_64"),
        ("box_grid_64", "bounded_64"),
        ("box_grid_64", "bounded_256"),
        ("box_grid_64", "raw_64"),
    )
    output = []
    for field, items in group(rows, "model").items():
        labeled = [
            dict(
                row,
                dataset="grid",
                status="complete",
                model=f"{row['variant']}_{row['resolution']}",
            )
            for row in items
        ]
        for left, right in plans:
            for metric in ("chamfer", "f01", "oriented", "closed_rate"):
                result = contrast(labeled, left, right, metric)
                if result is not None:
                    output.append(dict(field=field, **result))
    return output


def inference_summary(rows, *, ranked=False):
    """Select the columns shared between the timing ledger and each CSV."""
    fields = [
        "k",
        "model",
        "batch",
        "gradient",
        "median_s",
        "p95_s",
        "points_s",
        "build_s",
        "freeze_s",
        "load_s",
        "rss_peak",
        "rss_delta",
        "full_bytes",
        "hot_bytes",
        "snapshot_bytes",
        "reference",
        "speedup",
        "break_even_batches",
        "error",
    ]
    if ranked:
        fields.insert(0, "rank")
    return [{k: r.get(k) for k in fields} for r in rows]


def packed_summary(rows):
    """Compare deployment arithmetic without treating it as another trained method."""
    output = []
    for key in (
        "field",
        "gradients",
        "reference_vs_double",
        "packed_vs_double",
        "double_field",
        "double_gradient",
    ):
        values = [r[key] for r in rows]
        count = sum(v["count"] for v in values)
        output.append(
            dict(
                comparison=key,
                fits=len(rows),
                count=count,
                misses=sum(v["misses"] for v in values),
                maximum=max(v["maximum"] for v in values),
                mean=sum(v["mean"] * v["count"] for v in values) / count,
            )
        )
    return output
