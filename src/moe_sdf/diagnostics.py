"""Secondary analyses on fixed checkpoints. No training or parameter selection."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import trimesh

from .attention import FrozenField, FrozenSoftmax, make_omega
from .config import config
from .data import digest, save_json
from .evaluation import bound_grid, grid_radius, sample_grid, score_grid
from .matrix import jobs
from .models import model_config
from .training import get_data, gradient, restore


def inference_model(model):
    kind = getattr(model, "kind", None)
    if kind == "linear":
        return FrozenField(model)
    if kind == "separable_softmax" and model.gate_kernel == "gaussian":
        return FrozenSoftmax(model)
    return model


def compare_features(model, x, feature_types, ranks, projections, *, gradients=None):
    """Hold one learned S1 field fixed. Change only the finite feature map."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Freeze the field before comparing features")
    if model.kind != "separable_softmax" or model.per_expert_gate or model.ell is None:
        raise ValueError("Expected a shared-bandwidth separable softmax field")
    ref, ra = model(x, True, "softmax")
    ref_grad = gradient(ref, x).detach()
    old = model.feature_type, model.omega
    rows = []
    try:
        for kind in feature_types:
            model.feature_type = kind
            for rank in ranks:
                for seed in projections:
                    model.omega = make_omega(
                        rank, model.keys.size(1) + 3, seed, kind
                    ).to(x)
                    direct, aux = model(x, True, "explicit_kernel")
                    hot = FrozenField(model)
                    fast = hot(x)
                    dg, fg = gradient(direct, x), gradient(fast, x)
                    if gradients is not None:
                        gradients.append((dg.detach(), fg.detach()))
                    den = aux["denominator"].detach()
                    with torch.no_grad():
                        rows.append(
                            dict(
                                feature=kind,
                                rank=rank,
                                projection=seed,
                                mae=float((direct - ref).abs().mean()),
                                grad_l2=float((dg - ref_grad).norm(dim=1).mean()),
                                tv=float(
                                    (ra["weights"] - aux["weights"]).abs().sum(1).mean()
                                    / 2
                                ),
                                cache_max=float((direct - fast).abs().max()),
                                cache_grad_max=float((dg - fg).abs().max()),
                                grad_misses=int(
                                    (~torch.isclose(dg, fg, atol=1e-5, rtol=1e-4)).sum()
                                ),
                                den_min=float(den.min()),
                                den_median=float(den.median()),
                                den_max=float(den.max()),
                                invalid=int((~den.isfinite()).sum()),
                                clamped=int((den < model.eps).sum()),
                            )
                        )
    finally:
        model.feature_type, model.omega = old
        model.invalidate_cache()
    return rows


def rounding_audit(single, double):
    """Locate FP32 disagreements and compare both paths to direct FP64."""
    exact, cached = single
    reference, cached64 = double
    tol = dict(atol=1e-5, rtol=1e-4)
    mismatch = ~torch.isclose(exact, cached, **tol)
    audit = dict(
        direct_misses_vs_fp64=int(
            (~torch.isclose(exact.double(), reference, **tol)).sum()
        ),
        cache_misses_vs_fp64=int(
            (~torch.isclose(cached.double(), reference, **tol)).sum()
        ),
    )
    if mismatch.any():
        audit["fp32_disagreements"] = [
            dict(
                index=i,
                axis=j,
                direct=float(exact[i, j]),
                cache=float(cached[i, j]),
                direct64=float(reference[i, j]),
                cache64=float(cached64[i, j]),
            )
            for i, j in torch.nonzero(mismatch).tolist()
        ]
    return audit


def frozen_sweep():
    torch.set_num_threads(1)
    params = dict(
        feature_types=["iid", "orf", "landmark"],
        ranks=[32, 64, 128, 256, 512],
        projections=list(range(5)),
    )
    results = dict(
        source="kernel_dev", queries=512, split="validation", config=params, rows=[]
    )
    for key, cfg, _ in jobs(config("configs/experiments/kernel_dev.yaml")):
        if cfg["model"] != "S1":
            continue
        path = Path("runs/kernel_dev") / key / "best.pt"
        model, c = restore(path)
        if model_config(c) != cfg:
            raise ValueError(f"Checkpoint settings differ for {key}")
        a = get_data(c)
        valid = a["x"][a["split"] == 1]
        idx = np.linspace(0, len(valid) - 1, results["queries"], dtype=int)
        x = torch.from_numpy(valid[idx]).requires_grad_()
        grads32, grads64 = [], []
        fp32 = compare_features(model, x, gradients=grads32, **params)
        fp64 = compare_features(
            model.double(),
            x.detach().double().requires_grad_(),
            gradients=grads64,
            **params,
        )
        for row, precise, single, double in zip(
            fp32, fp64, grads32, grads64, strict=True
        ):
            results["rows"].append(
                dict(
                    id=c["id"],
                    seed=c["seed"],
                    ell=float(model.ell),
                    **row,
                    fp64_value_max=precise["cache_max"],
                    fp64_grad_max=precise["cache_grad_max"],
                    **rounding_audit(single, double),
                )
            )
        print(key, len(results["rows"]), flush=True)
    save_json(Path("results/frozen_features.json"), results)


def grid_jobs(cfg, protocol):
    """Keep matrix keys intact when selecting larger anchors from the fitted sweep."""
    for key, c, category in jobs(cfg):
        if protocol == "centers_resolution" and c["model"] != "B0" and c["k"] != 512:
            continue
        yield key, c, category


def rescore_resolution(shard=0, parts=1, device="cpu", *, protocol="resolution"):
    """Compute surface scores only, leaving all primary meshes and metrics untouched."""
    if protocol not in (
        "box_grid",
        "resolution",
        "normal_resolution",
        "centers_resolution",
    ):
        raise ValueError("Unknown extraction protocol")
    box_only = protocol == "box_grid"
    source = {"normal_resolution": "tuned_normal", "centers_resolution": "centers"}.get(
        protocol, "main"
    )
    experiment = source if box_only else protocol
    cfg = config(f"configs/experiments/{experiment}.yaml")
    cfg["device"] = device
    torch.set_num_threads(cfg["threads"])
    results = dict(config=cfg, source=source, box_padding=0.10, rows=[])
    objects = {}
    for i, (key, c, category) in enumerate(grid_jobs(cfg, protocol)):
        index = (
            objects.setdefault((c["dataset"], c["id"]), len(objects))
            if box_only or protocol == "centers_resolution"
            else i
        )
        if index % parts != shard:
            continue
        path = Path("runs") / source / key / "best.pt"
        model, original = restore(path, device)
        if any(
            original[k] != c[k]
            for k in (
                "id",
                "model",
                "seed",
                "dataset",
                "k",
                "rank",
                "basis",
                "query",
                "steps",
                "sampler",
                "lr",
                "weights",
            )
        ):
            raise ValueError(f"Mismatched checkpoint for {key}")
        dest = Path("runs") / protocol / key
        dest.mkdir(parents=True, exist_ok=True)
        record = dest / "metrics.json"
        checksum = digest(path)
        if record.exists():
            previous = json.loads(record.read_text())
            if previous["sha256"] != checksum or previous["config"] != c:
                raise ValueError(f"Incompatible saved evaluation for {key}")
            results["rows"].extend(previous["rows"])
            print(key, "reused", flush=True)
            continue
        a = get_data(c)
        gt = trimesh.Trimesh(a["vertices"], a["faces"], process=False)
        hot = inference_model(model)
        half = (gt.extents / 2).astype("f")
        rows = []
        sizes = [] if box_only else [original["resolution"], c["resolution"]]
        for resolution in sizes:
            t = perf_counter()
            field = sample_grid(hot, resolution, c["chunk"])
            grid_s = perf_counter() - t
            for bounded in (False, True):
                t = perf_counter() - grid_s
                values = bound_grid(field, half) if bounded else field
                name = "bounded" if bounded else "raw"
                metrics = score_grid(
                    values, gt, c, dest / f"{resolution}-{name}.ply", t
                )
                rows.append(
                    dict(
                        key=key,
                        model=c["model"],
                        seed=c["seed"],
                        id=c["id"],
                        category=category,
                        resolution=resolution,
                        variant=name,
                        samples=c["surface_points"],
                        **metrics,
                    )
                )
                del values
            del field
        # Post-hoc mesh diagnostic under an unchanged query count. The bounding
        # box makes the field strictly positive outside the sampled region.
        resolution = original["resolution"]
        radius = grid_radius(half)
        t = perf_counter()
        grid = sample_grid(hot, resolution, c["chunk"], radius)
        adjusted = bound_grid(grid, half, radius)
        metrics = score_grid(
            adjusted, gt, c, dest / f"{resolution}-box_grid.ply", t, radius
        )
        rows.append(
            dict(
                key=key,
                model=c["model"],
                seed=c["seed"],
                id=c["id"],
                category=category,
                resolution=resolution,
                variant="box_grid",
                samples=c["surface_points"],
                radius=radius.tolist(),
                **metrics,
            )
        )
        save_json(record, dict(sha256=checksum, config=c, rows=rows))
        results["rows"].extend(rows)
        print(key, "scored", flush=True)
    if parts == 1:
        save_json(Path("results") / f"{protocol}.json", results)
