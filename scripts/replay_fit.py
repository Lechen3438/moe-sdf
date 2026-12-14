"""Rebuild one fixed-step fit in isolation and compare it to the public record."""

import argparse
import json
import os
from pathlib import Path
from shutil import copyfile

from fetch_thingi import REV, download

from moe_sdf.comparison import INDEPENDENT, ORIGINAL
from moe_sdf.config import config
from moe_sdf.data import digest, prepare_one, save_json
from moe_sdf.evaluation import evaluate
from moe_sdf.matrix import jobs
from moe_sdf.training import fit


def select_job(shape_id, model, seed, study="main", k=None):
    """Resolve the first matching fit, honoring the optional numeric anchor count."""
    cfg = config(f"configs/experiments/{study}.yaml")
    selected = next(
        (
            (job_key, c)
            for job_key, c, _ in jobs(cfg)
            if c["id"] == shape_id
            and c["model"] == model
            and c["seed"] == seed
            and (k is None or c["k"] == k)
        ),
        None,
    )
    if selected is None:
        raise ValueError(
            f"Choose an ID, model, anchor count and seed included in {study}"
        )
    return selected


def replay(shape_id, model, seed, study="main", k=None):
    key, c = select_job(shape_id, model, seed, study, k)
    ds = c["dataset"]
    source = Path("manifests") / f"{ds}.json"
    cohort = json.loads(source.read_text())
    if cohort["version"] != REV:
        raise ValueError("Download revision differs from the frozen manifest")
    item = next(i for i in cohort["shapes"] if i["id"] == shape_id)
    expected = next(
        (
            r
            for r in json.loads(Path(f"results/{study}.json").read_text())["runs"]
            if r["key"] == key
        ),
        None,
    )
    if not expected or expected["status"] != "complete":
        raise ValueError(f"No published result for {key}")
    # The first manifest predates embedded source hashes. Its separate audit
    # records the hash of every input file for the same manifest.
    if ds == "thingi10k":
        audit = json.loads(Path("results/thingi10k_audit.json").read_text())
        entry = next(r for r in audit if r["id"] == shape_id)
        if entry["manifest"] != digest(source) or entry["path"] != item["path"]:
            raise ValueError("Source audit differs from the original manifest")
        item = dict(item, source_sha256=entry["sha256"])
    if (
        digest(source) != expected["manifest_sha256"]
        or item["source_sha256"] != expected["source_sha256"]
    ):
        raise ValueError("Source hashes differ from the published record")
    # Configurations with different losses can use the same data, model and seed.
    root = Path("output/replay")
    if study != "main":
        root /= study
    root /= key
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    copyfile(source, root / source)
    pool = Path("data") / ds
    raw = pool if (pool / item["path"]).exists() else root / pool
    raw.mkdir(parents=True, exist_ok=True)
    download(raw, item["path"], item["source_sha256"])
    origin = Path.cwd()
    try:
        raw = raw.resolve()
        os.chdir(root)
        prepare_one(ds, item, raw, c["data"], digest(source))
        dst = Path("fit")
        run = fit(dict(c), dst, resume=False)
        scored = evaluate(dst / "best.pt")
        deltas = {
            k: scored[k] - expected[k]
            for k in ("mae", "rmse", "iou", "sign", "near_mae", "far_mae")
        }
        result = dict(
            key=key,
            selected=run["best_step"],
            published_step=expected["best_step"],
            absolute_differences={k: abs(v) for k, v in deltas.items()},
            reproduced={k: scored[k] for k in deltas},
            published={k: expected[k] for k in deltas},
            closed=scored.get("closed"),
            mesh_failure=scored.get("mesh_failure"),
        )
        save_json(Path("comparison.json"), result)
        return result
    finally:
        os.chdir(origin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study",
        choices=[
            "main",
            "controls",
            "replication",
            "subset",
            "tuned_distance",
            "tuned_normal",
            "centers",
            "row_budget",
            *ORIGINAL,
            *INDEPENDENT,
        ],
        default="main",
    )
    parser.add_argument("--shape-id", default="311329")
    parser.add_argument("--model", default="L3")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, help="Select an anchor count from a sweep")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require the same selected step and absolute field metric differences at most 1e-6",
    )
    args = parser.parse_args()
    result = replay(args.shape_id, args.model, args.seed, args.study, args.k)
    print(json.dumps(result, indent=2))
    if args.strict and (
        max(result["absolute_differences"].values()) > 1.0e-6
        or result["selected"] != result["published_step"]
    ):
        raise SystemExit("Differences exceed the requested reproducibility tolerance")


if __name__ == "__main__":
    main()
