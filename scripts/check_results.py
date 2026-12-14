"""Check the published comparison without downloading any meshes or checkpoints."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from moe_sdf.config import config
from moe_sdf.data import digest
from moe_sdf.diagnostics import grid_jobs
from moe_sdf.evidence import (
    CENTER_CLOCK_CONTRASTS,
    CENTER_CONTRASTS,
    CONTROL_CONTRASTS,
    REPLICATION_CONTRASTS,
    ROW_CONTRASTS,
    SUBSET_CONTRASTS,
    TIME_CONTRASTS,
    anchor_tables,
    as_bounded,
    center_export_tables,
    center_labels,
    check_curve,
    comparisons,
    deployment_fits,
    deployment_table,
    fitted_summary,
    grid_contrasts,
    grid_summary,
    group,
    inference_summary,
    learning_summary,
    packed_summary,
    rank_tables,
    routing_summary,
    row_budget_controls,
    sampler_summary,
    scale_summary,
    scaling_summary,
    selection_tables,
    sensitivity_table,
    subset_rows,
    summary,
    surface_contrasts,
    sweep_summary,
)
from moe_sdf.matrix import jobs
from moe_sdf.models import model_config
from moe_sdf.tuning import (
    ARMS,
    TUNED_CONTRASTS,
    design_sensitivity,
    frozen_rates,
    normal_effect,
    tuning_table,
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def check_scores(cell, key):
    for metric in ("mae", "rmse", "iou", "sign"):
        check(
            math.isfinite(cell[metric]) and cell[metric] >= 0,
            f"Invalid {metric}: {key}",
        )
    for metric in ("iou", "sign"):
        check(cell[metric] <= 1, f"Invalid {metric}: {key}")
    if "mesh_failure" in cell:
        check(
            not any(k in cell for k in ("chamfer", "closed", "f01")),
            f"Conflicting surface status: {key}",
        )
    else:
        check(
            cell["chamfer"] >= 0
            and 0 <= cell["f01"] <= 1
            and type(cell["closed"]) is bool,
            f"Invalid mesh metrics: {key}",
        )


def verify_matrix(root, name):
    cfg = config(f"configs/experiments/{name}.yaml")
    data = read(root / f"{name}.json")
    rows = data["runs"]
    expected = {k: (c, band) for k, c, band in jobs(cfg)}
    check(not data.get("blocked"), f"Incomplete cohort for {name}")
    check(
        len(expected) == len(rows) == len({r["key"] for r in rows}),
        f"Missing or repeated rows for {name}",
    )
    sources = {}
    for dataset in cfg["datasets"]:
        manifest = Path(f"manifests/{dataset}.json")
        doc = read(manifest)
        sources[dataset] = (digest(manifest), {s["id"]: s for s in doc["shapes"]})
    for r in rows:
        key = r["key"]
        c, band = expected[key]
        check(r["status"] == "complete", f"Failed or pending job: {key}")
        check(
            r["category"] == band and model_config(r["config"]) == c,
            f"Settings changed: {key}",
        )
        check(
            all(r[k] == c[k] for k in ("model", "seed", "id", "dataset")),
            f"Incorrect key: {key}",
        )
        sha, index = sources[r["dataset"]]
        check(r["manifest_sha256"] == sha, f"Manifest drift: {key}")
        source = index[r["id"]].get("source_sha256")
        if source:
            check(r["source_sha256"] == source, f"Source mismatch: {key}")
        check(
            r["split"] == ("validation" if c["role"] == "dev" else "test"),
            f"Wrong split: {key}",
        )
        check(
            0 < r["best_step"] <= r["steps"] <= c["steps"],
            f"Invalid selected checkpoint: {key}",
        )
        if c["seconds"] is None:
            check(r["steps"] == c["steps"], f"Incorrect budget: {key}")
        else:
            check(
                r["train_s"] >= c["seconds"] or r["steps"] == c["steps"],
                f"Truncated time budget: {key}",
            )
        check_scores(r, key)
        if c["box_bound"]:
            b = as_bounded(r)
            check_scores(b, key)
            check(
                b["max_label_violation"] < 1e-6,
                f"Input label violated the box bound: {key}",
            )
            for k in ("mae", "rmse"):
                check(
                    b[k] <= r[k] + 1e-6, f"Unexpected projection error increase: {key}"
                )
            check(
                b["iou"] >= r["iou"] and b["sign"] >= r["sign"],
                f"Occupancy regression: {key}",
            )
        if r.get("sampling"):
            check(r["sampling"]["method"] == c["sampler"], f"Sampler mismatch: {key}")
        if r["model"].startswith("L"):
            router = r["routing"]
            check(
                router["invalid"] == router["clamped"] == 0
                and router["den_min"] >= 1.0,
                f"Unstable feature normalization: {key}",
            )
            check(
                router["cache_max"] < 1e-5, f"Explicit and cached field disagree: {key}"
            )
    print(
        f"{name:16} {len(rows):4} complete  {sum('mesh_failure' in r for r in rows):3} extraction failures"
    )
    return rows


def check_csv(path, expected):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == len(expected), f"Row count mismatch in {path}")
    for i, (row, truth) in enumerate(zip(rows, expected, strict=True)):
        for key, value in truth.items():
            got = row[key]
            if isinstance(value, bool):
                match = got == str(value)
            elif isinstance(value, (int, float)):
                match = math.isclose(float(got), value, abs_tol=1e-12, rel_tol=1e-10)
            else:
                match = got == ("" if value is None else value)
            check(match, f"Stale {path}, row {i + 2}, field {key}")


def check_cohort(root, dataset, per_band):
    manifest = Path(f"manifests/{dataset}.json")
    doc = read(manifest)
    items = doc["shapes"]
    bands = Counter(s["category"] for s in items)
    ids = {r["thing_id"] for r in items}
    check(
        len(ids) == len(items) == 5 * per_band
        and len(bands) == 5
        and set(bands.values()) == {per_band}
        and len({r["source_sha256"] for r in items}) == len(items),
        f"Expected {per_band} distinct designs per band in {dataset}",
    )
    check(
        not set(doc["previous_designs"].values()) & ids,
        "A previous design entered the confirmation cohort",
    )
    audit = read(root / f"{dataset}_audit.json")
    hashes = {s["id"]: s["source_sha256"] for s in items}
    check(
        len(audit) == len(items) and {a["id"] for a in audit} == set(hashes),
        "Audit cohort mismatch",
    )
    settings = config("configs/experiments/main.yaml")["data"]
    sha = digest(manifest)
    for a in audit:
        check(
            a["status"] == "accepted"
            and all(a["quality_checks"].values())
            and a["sha256"] == hashes[a["id"]]
            and a["manifest"] == sha
            and a["settings"] == settings,
            "Invalid shape " + a["id"],
        )
        for key, count in (
            ("supervision", settings["queries"]),
            ("occupancy", settings["volume"]),
        ):
            check(
                a["sign_audit"][key]["checked"] == count,
                "Incomplete sign audit for " + a["id"],
            )
    return doc


def check_main(root):
    check_cohort(root, "thingi10k_confirm", 10)
    rows = verify_matrix(root, "main")
    check_csv(root / "main_summary.csv", summary(rows, extended=True))
    check_csv(
        root / "bounded.csv", summary([as_bounded(r) for r in rows], extended=True)
    )
    check_csv(root / "main_paired.csv", comparisons(rows))
    check_csv(root / "sampling.csv", sampler_summary(rows))
    check_csv(root / "routing.csv", routing_summary(rows))
    check_csv(
        root / "main_by_category.csv", summary(rows, category=True, extended=True)
    )
    return rows


def verify_history(name, history, rows):
    records = history[name]["runs"]
    check(
        set(records) == {r["key"] for r in rows},
        "Missing checkpoint records for " + name,
    )
    for row in rows:
        key = row["key"]
        record = records[key]
        check(
            record["source"] in history[name]["sources"],
            "Missing environment for " + key,
        )
        for field in ("best_sha256", "restart_sha256", "source"):
            code = record[field]
            check(
                len(code) == 64 and all(ch in "0123456789abcdef" for ch in code),
                f"Missing {field} for {key}",
            )
        check_curve(row, record["curve"])


def check_secondary(root, main):
    history = read(root / "training_history.json")
    verify_history("main", history, main)
    rep = check_cohort(root, "thingi10k_replication", 4)
    original = read(Path("manifests/thingi10k_confirm.json"))
    previous = dict(original["previous_designs"])
    previous.update({s["id"]: s["thing_id"] for s in original["shapes"]})
    check(
        previous == rep["previous_designs"], "Incomplete exclusion list for replication"
    )
    previous.update({s["id"]: s["thing_id"] for s in rep["shapes"]})
    new = check_cohort(root, "thingi10k_normals", 6)
    check(
        len(previous) == 85 and previous == new["previous_designs"],
        "Incomplete exclusions for normal supervision",
    )
    check_tuned(root, history)
    previous.update({s["id"]: s["thing_id"] for s in new["shapes"]})
    check_centers(root, history, previous)
    check_sensitivity(root, history)
    higher, controls, development = [], [], []
    for name in (
        "kernel_dev",
        "dev_scale",
        "higher_k",
        "rank_budget",
        "subset",
        "controls",
        "matched_time",
        "replication",
    ):
        rows = verify_matrix(root, name)
        verify_history(name, history, rows)
        if name in ("kernel_dev", "controls", "replication", "subset", "matched_time"):
            base = subset_rows(main, rows) if name == "subset" else rows
            check_csv(root / f"{name}_summary.csv", summary(base, extended=True))
        if name == "kernel_dev":
            development = rows
        if name == "dev_scale":
            check_csv(root / "dev_scale_summary.csv", scale_summary(development, rows))
        if name == "controls":
            controls = rows
            check_csv(root / "controls_routing.csv", routing_summary(rows))
            check_csv(
                root / "controls_bounded.csv",
                summary([as_bounded(r) for r in rows], extended=True),
            )
            check_csv(
                root / "controls_paired.csv",
                comparisons(main + rows, CONTROL_CONTRASTS, projected=False),
            )
        if name == "replication":
            check_csv(
                root / "replication_paired.csv",
                comparisons(rows, REPLICATION_CONTRASTS, projected=False),
            )
            tables = selection_tables(main + rows)
            check(
                [r["decisions"] for r in tables["selection_summary"]] == [150, 60],
                "Incomplete validation choices",
            )
            for table, values in tables.items():
                check_csv(root / f"{table}.csv", values)
        if name == "subset":
            check_csv(root / "subset_paired.csv", comparisons(base, SUBSET_CONTRASTS))
        if name == "matched_time":
            check_csv(
                root / "matched_time_paired.csv", comparisons(rows, TIME_CONTRASTS)
            )
            check_csv(
                root / "learning.csv", learning_summary(main, rows, history, controls)
            )
        if name == "higher_k":
            higher = rows
            for table, values in anchor_tables(main, rows).items():
                check_csv(root / f"{table}.csv", values)
            cells = [r for r in main + rows if r["model"] == "L3"]
            check(
                len({r["export_bytes"] for r in cells}) == 1,
                "L3 export size changed with K",
            )
        if name == "rank_budget":
            tables = rank_tables(higher, rows)
            check(
                len(tables["rank_budget_summary"]) == 4
                and all(r["runs"] == 30 for r in tables["rank_budget_summary"]),
                "Missing rank-budget cells",
            )
            for table, values in tables.items():
                check_csv(root / f"{table}.csv", values)
    check_packed(root, main, history)
    check_frozen(root, main)
    check_benchmarks(root)
    check_fitted_time(root, history)
    print("Validation histories", sum(len(d["runs"]) for d in history.values()), "fits")


def check_tuned(root, history):
    development = {}
    for arm in ARMS:
        development[arm] = []
        for prefix in ("tuning", "rates"):
            name = f"{prefix}_{arm}"
            rows = verify_matrix(root, name)
            verify_history(name, history, rows)
            development[arm].extend(rows)
    table = tuning_table(development)
    check_csv(root / "tuning.csv", table)
    labels = read(Path("manifests/thingi10k_confirm.json"))["previous_designs"]
    balanced = design_sensitivity(development, labels)
    check(len(balanced) == 40, "Unexpected design count in the development pool")
    check_csv(root / "tuning_by_design.csv", balanced)
    shapes = read(Path("manifests/thingi10k_normals.json"))["shapes"]
    for prefix, count, filename in (
        ("tuned", 360, "normal_effect"),
        ("clock", 40, "clock_effect"),
    ):
        test = {}
        for arm in ARMS:
            rates = frozen_rates(table, arm)
            name = prefix + "_" + arm
            runs = test[arm] = verify_matrix(root, name)
            verify_history(name, history, runs)
            expected_ids = {
                r["id"] for i, r in enumerate(shapes) if prefix == "tuned" or i % 6 < 2
            }
            check(
                len(runs) == count
                and {r["id"] for r in runs} == expected_ids
                and all(
                    r["config"]["lr"] == rates[r["model"]]
                    and r["config"]["weights"]
                    == [1, 0.1, 0, 0.01 if arm == "normal" else 0]
                    for r in runs
                ),
                f"Development choice or supervision changed in {name}",
            )
            check_csv(root / f"{name}_summary.csv", summary(runs, extended=True))
            check_csv(
                root / f"{name}_paired.csv",
                comparisons(runs, TUNED_CONTRASTS, projected=False),
            )
        check_csv(
            root / f"{filename}.csv", normal_effect(test["distance"], test["normal"])
        )


def check_sensitivity(root, history):
    rows = verify_matrix(root, "sensitivity")
    cfg = config("configs/experiments/sensitivity.yaml")
    verify_history("sensitivity", history, rows)
    table = sensitivity_table(rows, cfg)
    check(
        len(table) == 17 and all(r["files"] == 5 and r["fits"] == 15 for r in table),
        "Incomplete one-factor comparison",
    )
    check_csv(root / "sensitivity_summary.csv", table)
    references = {
        (r["model"], r["id"], r["seed"]): r
        for source, mid in (("rates_normal", "S3"), ("centers_dev", "L4"))
        for r in read(root / f"{source}.json")["runs"]
        if r["model"] == mid and r["config"]["lr"] == cfg["lr"]
    }
    jobs_by_key = {r["key"]: r for r in rows}
    check(len(references) == 30, "Missing default development controls")
    for (mid, sid, seed), reference in references.items():
        repeat = jobs_by_key[f"thingi10k-{sid}-{mid}-{seed}"]
        check(
            repeat["source_sha256"] == reference["source_sha256"]
            and repeat["best_step"] == reference["best_step"]
            and math.isclose(repeat["val_mae"], reference["val_mae"], abs_tol=1e-6),
            f"Default fit differs from original development result for {repeat['key']}",
        )


def check_centers(root, history, previous):
    cohort = check_cohort(root, "thingi10k_centers", 4)
    check(
        len(previous) == 115 and previous == cohort["previous_designs"],
        "Incomplete exclusions for the learned-center study",
    )
    dev = verify_matrix(root, "centers_dev")
    check(len(dev) == 15, "Unexpected development count for L4")
    verify_history("centers_dev", history, dev)
    check_csv(root / "centers_dev_summary.csv", summary(dev))
    first = {r["id"] for i, r in enumerate(cohort["shapes"]) if i % 4 < 2}
    rates = config("configs/experiments/tuned_normal.yaml")["model_lrs"]
    rates["L4"] = rates["L3"]
    for name, pairs in (
        ("centers", CENTER_CONTRASTS),
        ("clock_centers", CENTER_CLOCK_CONTRASTS),
    ):
        rows = verify_matrix(root, name)
        verify_history(name, history, rows)
        check(
            all(
                r["config"]["lr"] == rates[r["model"]]
                and r["config"]["rank"] == 128
                and r["config"]["weights"] == [1, 0.1, 0, 0.01]
                for r in rows
            ),
            f"Unmatched optimization or supervision for {name}",
        )
        if name == "centers":
            check(len(rows) == 420, "Incomplete landmark experiment")
            check_packed(root, rows, history, name)
            labeled = center_labels(rows)
            extra = verify_matrix(root, "row_budget")
            verify_history("row_budget", history, extra)
            compact = row_budget_controls(rows, extra)
            check(
                len(extra) == 60
                and len(compact) == 300
                and all(r["config"]["k"] == 128 and r["model"] == "S3" for r in extra),
                "Incomplete row-matched exact control",
            )
            check_csv(root / "row_budget_summary.csv", summary(compact, extended=True))
            check_csv(
                root / "row_budget_paired.csv",
                comparisons(compact, ROW_CONTRASTS, projected=False),
            )
        else:
            check(
                len(rows) == 40
                and {r["id"] for r in rows} == first
                and all(r["config"]["k"] == 512 and r["seed"] == 0 for r in rows),
                "Incorrect time control for the larger anchor count",
            )
            labeled = rows
        table = summary(labeled, extended=True)
        paired = comparisons(labeled, pairs, projected=False)
        check(
            len([r for r in paired if r["metric"] == "mae"]) == len(pairs)
            and all(r["runs"] == (60 if name == "centers" else 10) for r in table),
            f"Incomplete model coverage for {name}",
        )
        check_csv(root / f"{name}_summary.csv", table)
        check_csv(root / f"{name}_paired.csv", paired)


def check_packed(root, main, history, study="main"):
    primary = study == "main"
    file = "packed_export" if primary else "centers_export"
    packed = read(root / f"{file}.json")["rows"]
    models = ["L3"] if primary else ["L3", "L4"]
    base = {r["key"]: r for r in main if r["model"] in models}
    check(
        len(packed) == len(base) == (150 if primary else 240)
        and set(base) == {s["key"] for s in packed},
        "Packed audit coverage mismatch",
    )
    for r in packed:
        key = r["key"]
        check(
            r["source"] == base[key]["fingerprint"]
            and r["model"] == base[key]["model"] + "P"
            and r["best_sha256"] == history[study]["runs"][key]["best_sha256"]
            and r["queries"] == r["field"]["count"] == 40000
            and r["gradient_points"] == r["double_field"]["count"] == 20000
            and all(
                r[k]["count"] == 60000
                for k in (
                    "gradients",
                    "double_gradient",
                    "packed_vs_double",
                    "reference_vs_double",
                )
            )
            and r["field"]["misses"]
            == r["double_gradient"]["misses"]
            == r["double_field"]["misses"]
            == 0,
            f"Invalid packed deployment result for {key}",
        )
        if not primary:
            check(
                r["k"] == base[key]["config"]["k"]
                and r["rank"] == 128
                and r["hot_bytes"] == 79168
                and all(
                    r[c] == base[key][c] for c in ("id", "seed", "category", "dataset")
                )
                and 0 <= r["mean_displacement"] <= r["max_displacement"]
                and (r["mean_displacement"] > 0) == (r["model"] == "L4P"),
                f"Inconsistent landmark metadata for {key}",
            )
    if primary:
        check_csv(root / "packed_export_summary.csv", packed_summary(packed))
    else:
        for filename, values in center_export_tables(packed).items():
            check_csv(root / f"{filename}.csv", values)
    print(
        "Packed export    ",
        len(packed),
        "fits,",
        sum(r["volume_flips"] for r in packed),
        "occupancy changes",
    )


def check_frozen(root, main):
    frozen = read(root / "frozen_features.json")["rows"]
    check(
        len(frozen)
        == len(
            {
                (r["id"], r["seed"], r["feature"], r["rank"], r["projection"])
                for r in frozen
            }
        )
        == 1125,
        "Frozen sweep is incomplete or has duplicate rows",
    )
    for r in frozen:
        check(
            len(r.get("fp32_disagreements", [])) == r["grad_misses"],
            "Unexplained FP32 disagreement",
        )
        check(
            r["fp64_value_max"] < 1e-9 and r["fp64_grad_max"] < 1e-9,
            "Double precision cache discrepancy",
        )
        check(
            r["clamped"] == r["invalid"] == 0,
            "Invalid denominators in the frozen sweep",
        )
    print("Frozen controls  ", len(frozen), "rows")
    verified = read(root / "verification.json")["numerical_audit"]
    check(
        sum(r["grad_misses"] for r in frozen)
        == verified["fp32_components_outside_tolerance"]
        and all(
            sum(r[k] for r in frozen) == count
            for k, count in verified["against_direct_fp64"].items()
        ),
        "Stale rounding audit",
    )
    check_csv(root / "frozen_features_summary.csv", sweep_summary(frozen))
    boxes = read(root / "box_grid.json")["rows"]
    check(
        len(boxes) == len(main)
        and {r["key"] for r in boxes} == {r["key"] for r in main},
        "Padded grid results do not cover the primary fits",
    )
    check(
        all(r["samples"] == 10000 and r["resolution"] == 64 for r in boxes),
        "Unexpected box-grid settings",
    )
    check_csv(root / "box_grid_summary.csv", grid_summary(boxes))
    print(
        "Padded grid      ",
        len(boxes),
        "rows,",
        sum("mesh_failure" in r for r in boxes),
        "failed",
    )
    for name, count, source in (
        ("resolution", 250, "main"),
        ("normal_resolution", 600, "tuned_normal"),
        ("centers_resolution", 400, "centers"),
    ):
        check_grids(root, name, count, source)


def check_grids(root, name, count, source):
    data = read(root / f"{name}.json")
    check(data["source"] == source, "Incorrect source of frozen meshes")
    grids = data["rows"]
    check_csv(root / f"{name}_summary.csv", grid_summary(grids))
    check_csv(root / f"{name}_paired.csv", grid_contrasts(grids))
    if name in ("normal_resolution", "centers_resolution"):
        pairs = (
            TUNED_CONTRASTS if name == "normal_resolution" else CENTER_CLOCK_CONTRASTS
        )
        check_csv(root / f"{name}_models.csv", surface_contrasts(grids, pairs))
    check(
        len(grids)
        == len({(r["key"], r["resolution"], r["variant"]) for r in grids})
        == count,
        "Missing resolution cells",
    )
    by_field = group(grids, "key")
    expected_keys = {
        key for key, _, _ in grid_jobs(config(f"configs/experiments/{name}.yaml"), name)
    }
    check(set(by_field) == expected_keys, "Wrong models in resolution comparison")
    for key, rows in by_field.items():
        check(
            {(r["resolution"], r["variant"]) for r in rows}
            == {
                (64, "raw"),
                (64, "bounded"),
                (64, "box_grid"),
                (256, "raw"),
                (256, "bounded"),
            }
            and all(r["samples"] == 100000 for r in rows),
            f"Wrong grid settings for {key}",
        )
    print(f"{name:18} {len(grids)} extraction records")


def check_fitted_time(root, history):
    source = read(root / "fitted_inference.json")
    measured = source["rows"]
    runs = deployment_fits(
        read(root / "centers.json")["runs"], read(root / "row_budget.json")["runs"]
    )
    truth = {r["key"]: r for r in runs if r["seed"] == 0}
    target = {(k, b, g) for k in truth for b in (1, 1024) for g in (True, False)}
    check(
        source["source"] == ["centers", "row_budget"]
        and source["seed"] == 0
        and source["dtype"] == "float32"
        and source["config"]
        == dict(
            batches=[1, 1024], threads=1, warmup=5, repeats=21, device="cpu", chunk=2048
        )
        and len(measured) == 640
        and {(r["key"], r["batch"], r["gradient"]) for r in measured} == target,
        "Missing fitted-field timing cells or invalid settings",
    )
    for r in measured:
        key = r["key"]
        fit = truth[key]
        mid, k = fit["model"], fit["config"]["k"]
        label = (
            "B0" if mid == "B0" else f"{mid}{'P' if mid.startswith('L') else ''}@{k}"
        )
        check(
            r["best_sha256"]
            == history[fit["study"]]["runs"][fit["source_key"]]["best_sha256"]
            and r["model"] == label
            and r["id"] == fit["id"]
            and r["hot_bytes"]
            == (
                79168
                if mid.startswith("L")
                else fit.get("packed_bytes") or fit["state_bytes"]
            )
            and 0 < r["median_s"] <= r["p95_s"]
            and r["build_s"] >= 0
            and math.isclose(r["points_s"], r["batch"] / r["median_s"]),
            f"Unexpected fitted timing record for {key}",
        )
    table = fitted_summary(measured)
    check_csv(root / "fitted_inference_summary.csv", table)
    deployed = deployment_table(
        list(truth.values()), read(root / "centers_export.json")["rows"], table
    )
    check(
        len(deployed) == 8 and all(r["designs"] == 20 for r in deployed),
        "Wrong deployment sample",
    )
    check_csv(root / "deployment.csv", deployed)
    print("Fitted snapshots ", len(measured), "timing cells")


def check_benchmarks(root):
    primary, ranked = [], []
    for name in ("inference", "dense_inference", "rank256", "rank512"):
        bench = read(root / f"{name}.json")
        c = bench["config"]
        check(
            c == config(f"configs/experiments/{name}.yaml"),
            "Timing configuration changed",
        )
        target = {
            (m, k, b, g)
            for m in c["models"]
            for k in c["counts"]
            if m[0] != "B" or k == c["k"]
            for b in c["batches"]
            for g in (True, False)
        }
        cells = {(r["model"], r["k"], r["batch"], r["gradient"]) for r in bench["rows"]}
        check(
            len(bench["rows"]) == len(cells) and cells == target,
            "Missing timings in " + name,
        )
        check(
            all("error" not in r and r["median_s"] > 0 for r in bench["rows"]),
            "Unsuccessful timing in " + name,
        )
        index = {
            (r["model"], r["k"], r["batch"], r["gradient"]): r for r in bench["rows"]
        }
        for (mid, k, b, g), r in index.items():
            check(
                r["median_s"] <= r["p95_s"]
                and math.isclose(r["points_s"], b / r["median_s"])
                and 0 < r["hot_bytes"] < r["snapshot_bytes"]
                and 0 <= r["rss_delta"] <= r["rss_peak"],
                f"Invalid throughput, latency or storage in {name} for {mid}",
            )
            if not mid.startswith("L"):
                continue
            exact = "S2" if mid == "L2" else "S1"
            ref = index[exact, k, b, g]
            gain = ref["median_s"] - r["median_s"]
            matched = r["break_even_batches"] is None
            if gain > 0:
                matched = math.isclose(
                    r["break_even_batches"],
                    max(0, r["build_s"] - ref["build_s"]) / gain,
                )
            check(
                matched
                and r["reference"] == exact
                and math.isclose(r["speedup"], ref["median_s"] / r["median_s"]),
                f"Incorrect timing reference in {name} for {mid}",
            )
        if name in ("inference", "dense_inference"):
            primary.extend(bench["rows"])
        if name != "dense_inference":
            ranked.extend(
                dict(rank=c["rank"], **r)
                for r in bench["rows"]
                if r["k"] == 512 and r["model"] in ("L3", "L3P", "S1")
            )
        for m in set(c["models"]) & {"L2", "L3", "L3P"}:
            check(
                len({r["hot_bytes"] for r in bench["rows"] if r["model"] == m}) == 1,
                "Export size changed with K",
            )
        print(f"{name:16} {len(cells):4} timing cells")
    check_csv(root / "inference_summary.csv", inference_summary(primary))
    check_csv(root / "scaling.csv", scaling_summary(primary))
    check_csv(root / "rank_inference.csv", inference_summary(ranked, ranked=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--primary-only", action="store_true")
    args = parser.parse_args()
    rows = check_main(args.results_root)
    if not args.primary_only:
        check_secondary(args.results_root, rows)
    print("All requested evidence checks passed.")


if __name__ == "__main__":
    main()
