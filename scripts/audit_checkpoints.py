"""Verify local run artifacts and publish only checksums and validation curves."""

import argparse
import json
from pathlib import Path

import torch

from moe_sdf.data import digest, matches_run_directory, save_json
from moe_sdf.evidence import check_curve, group
from moe_sdf.models import model_config

STUDIES = (
    "kernel_dev",
    "dev_scale",
    "main",
    "subset",
    "higher_k",
    "rank_budget",
    "controls",
    "replication",
    "tuning_distance",
    "tuning_normal",
    "rates_distance",
    "rates_normal",
    "tuned_distance",
    "tuned_normal",
    "centers_dev",
    "centers",
    "sensitivity",
    "row_budget",
    "clock_distance",
    "clock_normal",
    "clock_centers",
    "matched_time",
)


def read(path: Path) -> dict | list:
    return json.loads(path.read_text())


def audit_study(name: str) -> dict:
    """Index artifacts and check the local weights-only checkpoint metadata."""
    data = read(Path("results") / f"{name}.json")
    records, sources = {}, {}
    for row in data["runs"]:
        key = row["key"]
        base = Path("runs") / name / key
        if (
            row["status"] != "complete"
            or key in records
            or base.parent != Path("runs") / name
            or not matches_run_directory(base, row["output"])
        ):
            raise ValueError(f"Expected one completed local fit for {key}")
        if read(base / "metrics.json") != row:
            raise ValueError(
                f"Consolidated metrics differ from the local fit for {key}"
            )
        meta = read(base / "run.json")
        if (
            model_config(meta["config"]) != model_config(row["config"])
            or meta["data"]["sha256"] != row["source_sha256"]
            or meta["data"]["manifest"] != row["manifest_sha256"]
        ):
            raise ValueError(f"Inputs or code settings differ for {key}")
        sources.setdefault(meta["code"], meta["environment"])
        if sources[meta["code"]] != meta["environment"]:
            raise ValueError(f"Mixed environments within one code version for {key}")
        curve = read(base / "curve.json")
        check_curve(row, curve)
        files = ["best.pt", "last.pt"]
        if row["model"].startswith("L"):
            files.append("inference.pt")
        if "mesh_failure" not in row:
            files.append("mesh.ply")
        if "bounded" in row and "mesh_failure" not in row["bounded"]:
            files.append("bounded.ply")
        for file in files:
            if (base / file).stat().st_size == 0:
                raise ValueError(f"Empty {file} for {key}")
        embedded = []
        for file, expected in (
            ("best.pt", row["best_step"]),
            ("last.pt", row["steps"]),
        ):
            state = torch.load(base / file, map_location="cpu", weights_only=True)
            # Early checkpoints store the input hash. Their manifest fingerprint
            # is in run.json and metrics.json, both independently checked above.
            embedded.append("manifest" in state)
            if (
                state["step"] != expected
                or state["source"] != row["source_sha256"]
                or state.get("manifest", meta["data"]["manifest"])
                != row["manifest_sha256"]
                or model_config(state["config"]) != model_config(row["config"])
                or not state["weights"]
            ):
                raise ValueError(f"Incompatible {file} for {key}")
            if file == "last.pt" and (
                state["curve"] != curve
                or state["best_mae"] != row["val_mae"]
                or not all(
                    k in state for k in ("optimizer", "scheduler", "rng", "cpu_rng")
                )
                or (any(row["config"]["weights"][2:]) and "surface_rng" not in state)
            ):
                raise ValueError(f"Invalid restart state for {key}")
        if embedded[0] != embedded[1]:
            raise ValueError(f"Mixed checkpoint schemas for {key}")
        records[key] = dict(
            source=meta["code"],
            manifest_in_checkpoint=all(embedded),
            best_sha256=digest(base / "best.pt"),
            restart_sha256=digest(base / "last.pt"),
            curve=curve,
        )
    return dict(sources=sources, runs=records)


def audit_extractions(name: str, primary: dict) -> None:
    """Tie every mesh-only control to the specific weights that generated it."""
    data = read(Path("results") / f"{name}.json")
    for key, rows in group(data["rows"], "key").items():
        base = Path("runs") / name / key
        info = read(base / "metrics.json")
        if info["sha256"] != primary[key]["best_sha256"] or info["rows"] != rows:
            raise ValueError(f"Mismatched {name} extraction for {key}")
        for row in rows:
            if "mesh_failure" not in row:
                path = base / f"{row['resolution']}-{row['variant']}.ply"
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f"Expected a nonempty mesh at {path}")
    print(name, len(data["rows"]), "extraction records verified", flush=True)


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study",
        choices=STUDIES,
        help="Check just one study without replacing the public record",
    )
    args = parser.parse_args()
    studies = [args.study] if args.study else STUDIES
    history = {}
    for name in studies:
        history[name] = audit_study(name)
        print(name, len(history[name]["runs"]), "fits verified", flush=True)
    if not args.study:
        for name in ("box_grid", "resolution"):
            audit_extractions(name, history["main"]["runs"])
        audit_extractions("normal_resolution", history["tuned_normal"]["runs"])
        audit_extractions("centers_resolution", history["centers"]["runs"])
        save_json(Path("results/training_history.json"), history)


if __name__ == "__main__":
    main()
