"""Measure real frozen fields on identical, held-out queries within each design."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from moe_sdf.attention import PackedKernel, pack_kernel, pack_softmax
from moe_sdf.benchmark import batch_query, measure
from moe_sdf.config import config
from moe_sdf.data import digest, save_json
from moe_sdf.diagnostics import inference_model
from moe_sdf.evidence import deployment_fits, group
from moe_sdf.training import environment, get_data, restore


def timing_cell(row, settings):
    path = Path(row["output"]) / "best.pt"
    model, c = restore(path)
    data = get_data(c)
    if (
        row["status"] != "complete"
        or row["manifest_sha256"] != data["meta"]["manifest"]
        or row["source_sha256"] != data["meta"]["sha256"]
        or row["config"]["k"] != c["k"]
        or row["model"] != c["model"]
    ):
        raise ValueError(f"Stale fitted field for {row['key']}")
    test = data["x"][data["split"] == 2]
    mid = c["model"]
    if mid == "B0":
        build = 0.0
        hot = model
        label = mid
    elif mid == "S3":
        build = measure(lambda: pack_softmax(model), settings)["median_s"]
        hot = inference_model(model)
        label = f"S3@{c['k']}"
    else:
        build = measure(lambda: pack_kernel(model), settings)["median_s"]
        hot = PackedKernel(model)
        label = f"{mid}P@{c['k']}"
    result = []
    sha = digest(path)
    for size in settings["batches"]:
        # Cell midpoints span both the near-surface and uniform components.
        indices = ((np.arange(size) + 0.5) * (len(test) / size)).astype(int)
        points = torch.from_numpy(test[indices])
        input_hash = hashlib.sha256(points.numpy().tobytes()).hexdigest()
        for grad in (False, True):
            coords = points.detach().requires_grad_(grad)
            stats = measure(
                lambda: batch_query(hot, coords, grad, settings["chunk"]), settings
            )
            result.append(
                dict(
                    key=row["key"],
                    best_sha256=sha,
                    id=row["id"],
                    model=label,
                    batch=size,
                    gradient=grad,
                    input_sha256=input_hash,
                    build_s=build,
                    hot_bytes=sum(t.nbytes for t in hot.state_dict().values()),
                    points_s=size / stats["median_s"],
                    **stats,
                )
            )
    return result


def main():
    c = config("configs/experiments/inference.yaml")
    settings = {
        key: c[key]
        for key in ("batches", "threads", "warmup", "repeats", "device", "chunk")
    }
    if settings["device"] != "cpu" or settings["threads"] != 1:
        raise ValueError("Use one CPU thread for the fitted-field timing control")
    torch.set_num_threads(1)
    fits = deployment_fits(
        json.loads(Path("results/centers.json").read_text())["runs"],
        json.loads(Path("results/row_budget.json").read_text())["runs"],
    )
    batches = group([r for r in fits if r["seed"] == 0], "id")
    output = dict(
        config=settings,
        source=["centers", "row_budget"],
        seed=0,
        environment=environment(),
        dtype="float32",
        inputs="Midpoint systematic sample from the same held-out coordinates per design.",
        rows=[],
    )
    if len(batches) != 20 or any(len(v) != 8 for v in batches.values()):
        raise ValueError("Expected eight seed-0 models on each of 20 designs")
    for index, rows in enumerate(batches.values()):
        start = index % len(rows)
        for row in rows[start:] + rows[:start]:
            output["rows"].extend(timing_cell(row, settings))
            print(row["key"], len(output["rows"]), flush=True)
    save_json(Path("results/fitted_inference.json"), output)


if __name__ == "__main__":
    main()
