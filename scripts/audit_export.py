"""Check packed finite kernels against the same fitted fields and FP64."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from moe_sdf.attention import FrozenField, PackedKernel
from moe_sdf.data import digest, save_json
from moe_sdf.evaluation import predict, query_metrics
from moe_sdf.training import get_data, gradient, restore


def discrepancy(a: torch.Tensor, b: torch.Tensor, *, atol=1e-5, rtol=1e-4) -> dict:
    a, b = a.detach().double(), b.detach().double()
    error = (a - b).abs()
    if not error.isfinite().all():
        raise FloatingPointError("Nonfinite difference in the export audit")
    return {
        "count": error.numel(),
        "maximum": float(error.max()),
        "mean": float(error.mean()),
        "misses": int((~torch.isclose(a, b, atol=atol, rtol=rtol)).sum()),
    }


def differentiated(model, x, chunk, **kwargs):
    """Compute the entire validation of derivatives with bounded activation storage."""
    values, gradients = [], []
    for block in x.split(chunk):
        pts = block.detach().requires_grad_()
        out = model(pts, **kwargs)
        values.append(out.detach())
        gradients.append(gradient(out, pts))
    return torch.cat(values), torch.cat(gradients)


def inspect(record: dict) -> dict:
    torch.set_num_threads(1)
    path = Path(record["output"]) / "best.pt"
    net, cfg = restore(path)
    data = get_data(cfg)
    base, fast = FrozenField(net), PackedKernel(net)
    if (
        record["fingerprint"] != base.fingerprint
        or base.fingerprint != fast.fingerprint
        or record["source_sha256"] != data["meta"]["sha256"]
        or record["manifest_sha256"] != data["meta"]["manifest"]
    ):
        raise ValueError(f"Source model mismatch for {record['key']}")
    test = data["split"] == 2
    x, y = data["x"][test], data["y"][test, 0]
    # Preserve the original chunk boundaries at the start of each split.
    outputs = []
    for model in (base, fast):
        outputs.append(
            np.concatenate(
                [predict(model, q, cfg["chunk"]) for q in (x, data["volume"])]
            )
        )
    ref, packed = outputs
    truth = data["truth"].ravel() < 0
    metrics = query_metrics(packed[: len(x)], y, packed[len(x) :], truth)
    if any(
        abs(v - record[k]) > 1e-7
        for k, v in query_metrics(ref[: len(x)], y, ref[len(x) :], truth).items()
        if v is not None
    ):
        raise ValueError(f"Unpacked metrics no longer reproduce {record['key']}")
    points = torch.from_numpy(x)
    grad32 = [differentiated(model, points, cfg["chunk"])[1] for model in (base, fast)]
    # Regenerate both tables from the underlying checkpoint in double precision.
    net.double()
    coords = points.double()
    direct, dg = differentiated(net, coords, cfg["chunk"], path="explicit_kernel")
    fast64, fg = differentiated(PackedKernel(net), coords, cfg["chunk"])
    result = dict(
        key=record["key"],
        id=record["id"],
        model=record["model"] + "P",
        seed=record["seed"],
        dataset=record["dataset"],
        status="complete",
        source=record["fingerprint"],
        best_sha256=digest(path),
        hot_bytes=sum(t.nbytes for t in fast.state_dict().values()),
        queries=len(packed),
        gradient_points=len(points),
        field=discrepancy(torch.from_numpy(packed), torch.from_numpy(ref)),
        volume_flips=int(((ref[len(x) :] < 0) != (packed[len(x) :] < 0)).sum()),
        gradients=discrepancy(grad32[1], grad32[0]),
        reference_vs_double=discrepancy(grad32[0], dg),
        packed_vs_double=discrepancy(grad32[1], dg),
        double_field=discrepancy(fast64, direct, atol=1e-9, rtol=1e-7),
        double_gradient=discrepancy(fg, dg, atol=1e-9, rtol=1e-7),
        **metrics,
    )
    if record["dataset"] == "thingi10k_centers":
        original = net.omega[:, -3:]
        centers = getattr(net, "centers", original)
        delta = (centers - original).norm(dim=1)
        result.update(
            k=cfg["k"],
            rank=len(centers),
            mean_displacement=float(delta.mean()),
            max_displacement=float(delta.max()),
            category=record["category"],
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=["main", "centers"], default="main")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    primary = args.study == "main"
    fits = json.loads(Path(f"results/{args.study}.json").read_text())["runs"]
    fields = ["L3"] if primary else ["L3", "L4"]
    fits = [r for r in fits if r["model"] in fields]
    result = dict(
        source=args.study,
        model="L3" if primary else fields,
        packed="L3P" if primary else [m + "P" for m in fields],
        gradient_split="test",
        rows=[],
    )

    def collect(records):
        for item in records:
            result["rows"].append(item)
            print(item["key"], len(result["rows"]), flush=True)

    if args.workers == 1:
        collect(map(inspect, fits))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            collect(pool.map(inspect, fits))
    name = "packed_export" if primary else "centers_export"
    save_json(Path(f"results/{name}.json"), result)


if __name__ == "__main__":
    main()
