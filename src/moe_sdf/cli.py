"""Command line interface. Run from the checkout root."""

import argparse
import importlib.util
import json
from pathlib import Path

from .benchmark import approximation, benchmark
from .config import config
from .data import ADAPTERS, prepare
from .diagnostics import frozen_sweep, inference_model, rescore_resolution
from .evaluation import bound_grid, evaluate, grid_radius, mesh_from_grid, sample_grid
from .matrix import run
from .training import environment, fit, get_data, restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("doctor")
    sub.add_parser("frozen-sweep")
    deploy = sub.add_parser(
        "export-cache", help="Export a standalone frozen linear field"
    )
    deploy.add_argument("--checkpoint", type=Path, required=True)
    deploy.add_argument("--output", type=Path, required=True)
    deploy.add_argument(
        "--packed", action="store_true", help="Normalize rank rows at export"
    )
    deploy.add_argument(
        "--fp64",
        action="store_true",
        help="Build and store the entire snapshot in double precision",
    )
    for name in [
        "smoke",
        "train",
        "run-matrix",
        "resolution",
        "normal-resolution",
        "centers-resolution",
        "box-grid",
        "benchmark",
        "prepare",
        "evaluate",
        "export-mesh",
        "approximation",
        "summarize",
    ]:
        p = sub.add_parser(name)
        if name in ("smoke", "train", "run-matrix", "benchmark", "prepare"):
            default = {"train": "pilot", "run-matrix": "main", "prepare": "main"}.get(
                name, name
            )
            p.add_argument("--config", default=f"configs/experiments/{default}.yaml")
        if name not in ("prepare", "approximation", "summarize"):
            p.add_argument("--device")
        if name in ("train", "prepare"):
            p.add_argument(
                "--dataset",
                required=True,
                choices=[*ADAPTERS, "synthetic"],
            )
        if name == "prepare":
            p.add_argument("--data-root", type=Path)
            p.add_argument("--manifest", type=Path)
        if name == "train":
            p.add_argument("--shape-id", required=True)
            p.add_argument("--model", required=True)
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--resume", action="store_true")
        if name in (
            "resolution",
            "normal-resolution",
            "centers-resolution",
            "box-grid",
            "run-matrix",
        ):
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--parts", type=int, default=1)
        if name == "run-matrix":
            p.add_argument("--dry-run", action="store_true")
        if name in ("evaluate", "export-mesh", "approximation"):
            p.add_argument("--checkpoint", type=Path, required=True)
        if name == "evaluate":
            p.add_argument(
                "--split", default="test", choices=["train", "validation", "test"]
            )
        if name == "export-mesh":
            p.add_argument(
                "--box-bound",
                action="store_true",
                help="Intersect with the known input bounding box",
            )
            p.add_argument(
                "--box-grid",
                action="store_true",
                help="Apply the box bound and sample a padded per-axis grid",
            )
            p.add_argument("--resolution", type=int, default=256)
            p.add_argument("--output", type=Path, default=Path("reconstruction.ply"))
        if name == "summarize":
            p.add_argument(
                "--examples",
                action="store_true",
                help="Render qualitative diagnostics from local data and checkpoints",
            )
            p.add_argument(
                "--archive-plots",
                action="store_true",
                help="Also rebuild historical charts",
            )
            p.add_argument("--results-root", type=Path, default=Path("results"))
            p.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    if hasattr(args, "parts") and not 0 <= args.shard < args.parts:
        parser.error("Require 0 <= shard < parts")
    if hasattr(args, "config"):
        c = config(args.config)
        if getattr(args, "device", None):
            c["device"] = args.device
    match args.action:
        case "doctor":
            print(
                json.dumps(
                    dict(
                        environment(),
                        libigl=importlib.util.find_spec("igl") is not None,
                        prepared={
                            d: len(list((Path("data/processed") / d).glob("*.npz")))
                            for d in ["synthetic", *ADAPTERS]
                            if d == "synthetic" or (Path("data/processed") / d).exists()
                        },
                    ),
                    indent=2,
                )
            )
        case "prepare":
            prepare(
                args.dataset,
                args.data_root or Path("data") / args.dataset,
                args.manifest or Path("manifests") / (args.dataset + ".json"),
                c["data"],
                strict=bool(c.get("strict_mesh", True)),
            )
        case "smoke":
            folder = Path("output") / "smoke"
            prepare("synthetic", None, None, c["data"], results_root=folder)
            rows = run(
                args.config,
                device=args.device,
                results_root=folder,
                runs_root=folder / "runs",
            )
            if not rows or any(
                r["status"] != "complete"
                or (
                    r["model"] == "B0"
                    and (r["mae"] >= r["constant"] or "mesh_failure" in r)
                )
                for r in rows
            ):
                raise SystemExit("Smoke checks failed")
            from .evidence import summary
            from .report import export_tables, write_csv

            table = summary(rows)
            write_csv(folder / f"{Path(args.config).stem}_summary.csv", table)
            export_tables(folder, {"smoke": table}, [])
        case "train":
            c.update(
                id=args.shape_id, dataset=args.dataset, model=args.model, seed=args.seed
            )
            print(
                fit(
                    c,
                    Path("runs/manual")
                    / f"{args.dataset}-{args.shape_id}-{args.model}-{args.seed}",
                    args.resume,
                )
            )
        case "run-matrix":
            rows = run(args.config, args.dry_run, args.shard, args.parts, args.device)
            if any(r["status"] == "failed" for r in rows):
                raise SystemExit("One or more runs failed")
        case "evaluate":
            print(
                json.dumps(
                    evaluate(args.checkpoint, args.split, args.device or "cpu"),
                    indent=2,
                )
            )
        case "export-cache":
            import torch

            from .attention import FrozenField, PackedKernel

            if (
                args.output.resolve() == args.checkpoint.resolve()
                or args.output.exists()
            ):
                parser.error("Choose a new file for the inference snapshot")
            m, c = restore(args.checkpoint)
            if getattr(m, "kind", None) != "linear":
                parser.error(
                    "Only a linear kernel can be exported as a fixed-size cache"
                )
            torch.set_num_threads(c["threads"])
            if args.fp64:
                m.double()
            hot = PackedKernel(m) if args.packed else FrozenField(m)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save(hot, args.output)
            print(
                json.dumps(
                    dict(
                        output=str(args.output),
                        schema=hot.schema,
                        dtype=str(next(hot.parameters()).dtype),
                        fingerprint=hot.fingerprint,
                        tensor_bytes=sum(t.nbytes for t in hot.state_dict().values()),
                        file_bytes=args.output.stat().st_size,
                    ),
                    indent=2,
                )
            )
        case "export-mesh":
            import numpy as np
            import torch

            if args.resolution < 2:
                parser.error("Resolution must be at least two")
            m, c = restore(args.checkpoint, args.device or "cpu")
            torch.set_num_threads(c["threads"])
            half = None
            if args.box_bound or args.box_grid:
                half = (np.ptp(get_data(c)["vertices"], axis=0) / 2).astype("f")
            radius = grid_radius(half) if args.box_grid else None
            field = sample_grid(inference_model(m), args.resolution, c["chunk"], radius)
            if half is not None:
                field = bound_grid(field, half, radius)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            mesh_from_grid(field, radius).export(args.output)
        case "resolution" | "normal-resolution" | "centers-resolution" | "box-grid":
            rescore_resolution(
                args.shard,
                args.parts,
                args.device or "cpu",
                protocol=args.action.replace("-", "_"),
            )
        case "frozen-sweep":
            frozen_sweep()
        case "benchmark":
            benchmark(c, Path(args.config).stem)
        case "approximation":
            approximation(args.checkpoint)
        case "summarize":
            from .report import summarize

            summarize(
                args.results_root,
                args.output,
                archive_plots=args.archive_plots,
                examples=args.examples,
            )


if __name__ == "__main__":
    main()
