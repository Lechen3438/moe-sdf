"""Held-out field metrics, surface extraction and frozen routing diagnostics."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from .attention import FrozenField
from .data import surface
from .training import get_data, restore, sync


@torch.no_grad()
def predict(model, x, chunk):
    device = next(model.parameters()).device
    return (
        torch.cat(
            [
                model(t.to(device)).cpu()
                for t in torch.as_tensor(x, dtype=torch.float32).split(chunk)
            ]
        )
        .numpy()
        .ravel()
    )


def extract(model, resolution: int, chunk: int):
    # Stream coordinates to keep only the scalar grid resident.
    field = np.empty(resolution**3, dtype="f")
    for i in range(0, len(field), chunk):
        ids = np.arange(i, min(i + chunk, len(field)))
        x = (
            np.stack(np.unravel_index(ids, (resolution,) * 3), 1)
            * (2 / (resolution - 1))
            - 1
        )
        field[ids] = predict(model, x, chunk)
    if not np.isfinite(field).all() or not field.min() < 0 < field.max():
        raise ValueError("Invalid field or missing zero crossing")
    v, f, _, _ = marching_cubes(
        field.reshape((resolution,) * 3),
        0,
        spacing=(2 / (resolution - 1),) * 3,
        gradient_direction="descent",
        allow_degenerate=False,
    )
    return trimesh.Trimesh(v - 1, f, process=False)


def mesh_metrics(gt, mesh, sid, count):
    rng = np.random.default_rng(112)
    p, n = surface(gt, sid, count, rng)
    q, m = surface(mesh, "prediction", count, rng)
    a, i = cKDTree(q).query(p)
    b, j = cKDTree(p).query(q)
    dots = np.concatenate([(n * m[i]).sum(1), (m * n[j]).sum(1)])
    metrics = dict(
        chamfer=float((a.mean() + b.mean()) / 2),
        oriented=float(dots.mean()),
        absolute=float(abs(dots).mean()),
        closed=bool(mesh.is_watertight),
    )
    for name, ratio in [("f005", 0.005), ("f01", 0.01)]:
        cutoff = ratio * np.linalg.norm(gt.extents)
        recall, precision = (a < cutoff).mean(), (b < cutoff).mean()
        metrics[name] = float(2 * precision * recall / max(precision + recall, 1e-15))
    return metrics


@torch.no_grad()
def routing(model, x, y):
    linear = model.kind == "linear"
    pred, aux = model(x, True, "explicit_kernel" if linear else "softmax")
    a = aux["weights"]
    distance = (x[:, None] - model.p).norm(dim=-1)
    entropy = -(a * a.clamp_min(1e-30).log()).sum(1)
    ell_tensor = model.ell
    result = dict(
        entropy=float(entropy.mean()),
        effective=float(entropy.exp().mean()),
        ell=None if ell_tensor is None else float(ell_tensor.mean()),
        ell_min=None if ell_tensor is None else float(ell_tensor.min()),
        ell_max=None if ell_tensor is None else float(ell_tensor.max()),
        ell_std=(
            None
            if ell_tensor is None
            else (float(ell_tensor.std()) if ell_tensor.numel() > 1 else 0.0)
        ),
    )
    for name, mask in [
        ("near", distance <= 0.2),
        ("mid", (distance > 0.2) & (distance <= 0.5)),
        ("far", distance > 0.5),
    ]:
        mass = (a * mask).sum(1)
        result[name + "_mass"] = float(mass.mean())
        result[name + "_mae"] = (
            float((mass * (pred - y).abs().flatten()).sum() / mass.sum())
            if mass.sum() > 0
            else None
        )
    if linear:
        denom = aux["denominator"]
        exact = model(x, path="softmax")
        result.update(
            kernel_mae=float((exact - pred).abs().mean()),
            cache_max=float((model(x) - pred).abs().max()),
            den_min=float(denom.min()),
            den_median=float(denom.median()),
            den_max=float(denom.max()),
            invalid=float((~torch.isfinite(denom)).float().mean()),
            clamped=float((denom < model.eps).float().mean()),
        )
    return result


def evaluate(path: Path, split="test", device="cpu"):
    model, c = restore(path, device)
    torch.set_num_threads(c["threads"])
    a = get_data(c)
    mask = a["split"] == {"train": 0, "validation": 1, "test": 2}[split]
    x, y = a["x"][mask], a["y"][mask, 0]
    out = {
        "split": split,
        "parameters": sum(t.numel() for t in model.parameters()),
        "state_bytes": sum(t.nbytes for t in model.state_dict().values()),
        "checkpoint_bytes": path.stat().st_size,
        "geometry_bytes": model.p.nbytes * 2 if hasattr(model, "p") else 0,
    }
    hot = model
    if getattr(model, "kind", None) == "linear":
        sync(device)
        t = perf_counter()
        hot = FrozenField(model)
        sync(device)
        out.update(
            export_s=perf_counter() - t,
            cache_bytes=hot.table.nbytes + hot.offset.nbytes,
            export_bytes=sum(t.nbytes for t in hot.state_dict().values()),
            fingerprint=hot.fingerprint,
            cache_schema=hot.schema,
        )
        torch.save(hot, path.with_name("inference.pt"))
    err = predict(hot, x, c["chunk"]) - y
    if not np.isfinite(err).all():
        raise ValueError("Invalid predictions")
    for prefix, idx in [
        ("", np.ones(len(x), bool)),
        ("near_", abs(y) <= 0.02),
        ("far_", abs(y) > 0.02),
        ("positive_", y >= 0),
        ("negative_", y < 0),
    ]:
        out[prefix + "mae"] = float(abs(err[idx]).mean()) if idx.any() else None
        out[prefix + "rmse"] = (
            float(np.sqrt((err[idx] ** 2).mean())) if idx.any() else None
        )
    out["constant"] = float(abs(y - np.median(a["y"][a["split"] == 0])).mean())
    inside = predict(hot, a["volume"], c["chunk"]) < 0
    truth = a["truth"].ravel() < 0
    out.update(
        sign=float((inside == truth).mean()),
        iou=float((inside & truth).sum() / max(1, (inside | truth).sum())),
    )
    if hasattr(model, "kind"):
        out["routing"] = routing(
            model,
            torch.tensor(x[:512], device=device),
            torch.tensor(y[:512, None], device=device),
        )
    t = perf_counter()
    try:
        mesh = extract(hot, c["resolution"], c["chunk"])
        out["mesh_s"] = perf_counter() - t
        mesh.export(path.with_name("mesh.ply"))
        gt = trimesh.Trimesh(a["vertices"], a["faces"], process=False)
        out.update(mesh_metrics(gt, mesh, c["id"], c["surface_points"]))
    except (ValueError, RuntimeError) as exc:
        out["mesh_failure"] = str(exc)
    with torch.no_grad():
        probe = torch.tensor(x[:1], device=device)
        for _ in range(5):
            hot(probe)
        times = []
        sync(device)
        for _ in range(25):
            start = perf_counter()
            hot(probe)
            sync(device)
            times.append(perf_counter() - start)
    out["latency_us"] = float(np.median(times) * 1e6)
    return out
