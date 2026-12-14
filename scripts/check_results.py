"""Check the published comparison without downloading any meshes or checkpoints."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from moe_sdf.evidence import as_bounded, comparisons, group, summary

from moe_sdf.config import config
from moe_sdf.data import digest
from moe_sdf.matrix import jobs
from moe_sdf.models import model_config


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
            if isinstance(value, (int, float)):
                match = math.isclose(float(got), value, abs_tol=1e-12, rel_tol=1e-10)
            else:
                match = got == ("" if value is None else value)
            check(match, f"Stale {path}, row {i + 2}, field {key}")


def check_main(root):
    doc = read(Path("manifests/thingi10k_confirm.json"))
    items = doc["shapes"]
    bands = Counter(s["category"] for s in items)
    ids = {r["thing_id"] for r in items}
    check(
        len(ids) == len(items) == 50
        and len(bands) == 5
        and set(bands.values()) == {10},
        "The confirmation sample must have ten distinct designs per band",
    )
    check(
        not set(doc["previous_designs"].values()) & ids,
        "A previous design entered the confirmation cohort",
    )
    audit = read(root / "thingi10k_confirm_audit.json")
    check(
        len(audit) == 50 and {a["id"] for a in audit} == {r["id"] for r in items},
        "Audit cohort mismatch",
    )
    settings = config("configs/experiments/main.yaml")["data"]
    for a in audit:
        check(
            a["status"] == "accepted" and all(a["quality_checks"].values()),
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
    rows = verify_matrix(root, "main")
    check_csv(root / "main_summary.csv", summary(rows, extended=True))
    check_csv(
        root / "bounded.csv", summary([as_bounded(r) for r in rows], extended=True)
    )
    check_csv(root / "main_paired.csv", comparisons(rows))
    return rows


def check_secondary(root, main):
    for name in ("kernel_dev", "dev_scale", "higher_k", "subset", "matched_time"):
        rows = verify_matrix(root, name)
        if name == "higher_k":
            cells = [r for r in main + rows if r["model"] == "L3"]
            check(
                len({r["export_bytes"] for r in cells}) == 1,
                "L3 export size changed with K",
            )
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
            r["fp64_value_max"] < 1e-9 and r["fp64_grad_max"] < 1e-9,
            "Double precision cache discrepancy",
        )
        check(
            r["clamped"] == r["invalid"] == 0,
            "Invalid denominators in the frozen sweep",
        )
    print("Frozen controls  ", len(frozen), "rows")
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
    print(
        "Padded grid      ",
        len(boxes),
        "rows,",
        sum("mesh_failure" in r for r in boxes),
        "failed",
    )
    grids = read(root / "resolution.json")["rows"]
    check(
        len(grids)
        == len({(r["key"], r["resolution"], r["variant"]) for r in grids})
        == 250,
        "Missing resolution cells",
    )
    for key, rows in group(grids, "key").items():
        check(
            {r["resolution"] for r in rows} == {64, 256}
            and all(r["samples"] == 100000 for r in rows),
            f"Wrong grid settings for {key}",
        )
    for name in ("inference", "dense_inference"):
        bench = read(root / f"{name}.json")
        c = bench["config"]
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
        for m in ("L2", "L3"):
            check(
                len({r["hot_bytes"] for r in bench["rows"] if r["model"] == m}) == 1,
                "Export size changed with K",
            )
        print(f"{name:16} {len(cells):4} timing cells")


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
