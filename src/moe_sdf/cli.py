"""Command line interface. Run from the checkout root."""

import argparse
import importlib.util
import json
from pathlib import Path

from .benchmark import approximation, benchmark
from .config import config
from .data import ADAPTERS, prepare
from .evaluation import evaluate, extract
from .matrix import run
from .training import environment, fit, restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("doctor")
    for name in [
        "smoke",
        "train",
        "run-matrix",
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
        if name == "run-matrix":
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--parts", type=int, default=1)
        if name in ("evaluate", "export-mesh", "approximation"):
            p.add_argument("--checkpoint", type=Path, required=True)
        if name == "evaluate":
            p.add_argument(
                "--split", default="test", choices=["train", "validation", "test"]
            )
        if name == "export-mesh":
            p.add_argument("--resolution", type=int, default=256)
            p.add_argument("--output", type=Path, default=Path("reconstruction.ply"))
        if name == "summarize":
            p.add_argument("--results-root", type=Path, default=Path("results"))
            p.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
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
            prepare("synthetic", None, None, c["data"])
            rows = run(args.config, device=args.device)
            if any(
                r["status"] != "complete"
                or (
                    r["model"] == "B0"
                    and (r["mae"] >= r["constant"] or "mesh_failure" in r)
                )
                for r in rows
            ):
                raise SystemExit("Smoke checks failed")
            from .report import summarize

            summarize(Path("results"), Path("reports"))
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
            if not 0 <= args.shard < args.parts:
                parser.error("Require 0 <= shard < parts")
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
        case "export-mesh":
            m, c = restore(args.checkpoint, args.device or "cpu")
            extract(m, args.resolution, c["chunk"]).export(args.output)
        case "benchmark":
            benchmark(c, Path(args.config).stem)
        case "approximation":
            approximation(args.checkpoint)
        case "summarize":
            from .report import summarize

            summarize(args.results_root, args.output)


if __name__ == "__main__":
    main()
