"""Check the packed finite kernel on every fitted primary landmark field."""

import json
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
    return dict(
        key=record["key"],
        id=record["id"],
        model="L3P",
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


def main():
    torch.set_num_threads(1)
    fits = json.loads(Path("results/main.json").read_text())["runs"]
    result = dict(
        source="main", model="L3", packed="L3P", gradient_split="test", rows=[]
    )
    for row in fits:
        if row["model"] != "L3":
            continue
        result["rows"].append(inspect(row))
        print(row["key"], len(result["rows"]), flush=True)
    save_json(Path("results/packed_export.json"), result)


if __name__ == "__main__":
    main()
