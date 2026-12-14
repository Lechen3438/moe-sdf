"""Export four trained fields and a single shared test split as numeric arrays."""

import argparse
import json
import tempfile
from contextlib import chdir
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from fetch_thingi import REV, download

from moe_sdf.attention import FrozenSoftmax, PackedKernel
from moe_sdf.data import digest, matches_run_directory, prepare_one
from moe_sdf.portable import MODELS, rows_for, verify
from moe_sdf.training import fit, get_data, restore


def refit(shape_id: str, destination: Path) -> None:
    """Download one pinned mesh and reproduce the example in a private directory."""
    destination = destination.resolve()
    ledger = Path("results/centers.json")
    rows = rows_for(shape_id, ledger)
    first = rows["B0"]
    dataset = first["dataset"]
    manifest = Path("manifests") / f"{dataset}.json"
    cohort = json.loads(manifest.read_text())
    sha = digest(manifest)
    item = next(s for s in cohort["shapes"] if s["id"] == shape_id)
    if (
        cohort["version"] != REV
        or sha != first["manifest_sha256"]
        or item["source_sha256"] != first["source_sha256"]
    ):
        raise ValueError("The example no longer matches the pinned mesh or cohort")
    with tempfile.TemporaryDirectory() as tmp:
        for source in (manifest, ledger):
            (Path(tmp) / source.parent).mkdir(parents=True, exist_ok=True)
            copyfile(source, Path(tmp) / source)
        with chdir(tmp):
            raw = Path("data") / dataset
            raw.mkdir(parents=True)
            download(raw, item["path"], item["source_sha256"])
            prepare_one(dataset, item, raw, first["config"]["data"], sha)
            root = Path("runs/centers")
            for mid in MODELS:
                row = rows[mid]
                directory = root / row["key"]
                if directory.parent != root or not matches_run_directory(
                    directory, row["output"]
                ):
                    raise ValueError("Unexpected example directory")
                info = fit(row["config"].copy(), directory, resume=False)
                if info["best_step"] != row["best_step"]:
                    raise ValueError(f"Selected step differs from the study for {mid}")
            export(shape_id, destination)


def export(shape_id: str, destination: Path) -> None:
    """Use the locally measured, validation-selected center study checkpoints."""
    ledger = Path("results/centers.json")
    rows = rows_for(shape_id, ledger)
    data = get_data(rows["B0"]["config"])
    test = data["split"] == 2
    arrays = {"shape_id": shape_id, "x": data["x"][test], "y": data["y"][test, 0]}
    for mid in MODELS:
        row = rows[mid]
        field, cfg = restore(Path(row["output"]) / "best.pt")
        if (
            cfg != row["config"]
            or row["source_sha256"] != data["meta"]["sha256"]
            or row["manifest_sha256"] != data["meta"]["manifest"]
        ):
            raise ValueError(f"Mismatched checkpoint or test data for {mid}")
        if mid == "S3":
            field = FrozenSoftmax(field)
        elif mid in ("L3", "L4"):
            field = PackedKernel(field)
        for name, tensor in field.state_dict().items():
            arrays[f"{mid}/{name}"] = tensor.detach().cpu().numpy()

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        tmp = Path(scratch) / "fields.npz"
        np.savez_compressed(tmp, **arrays)
        verify(tmp, ledger)
        # A hard link fails atomically if the requested file already exists.
        destination.hardlink_to(tmp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--shape-id", default="1146169")
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Rebuild just these four fits from one mesh",
    )
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("Choose a new destination")
    torch.set_num_threads(1)
    (refit if args.refit else export)(args.shape_id, args.destination)
