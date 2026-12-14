"""Held-out field metrics, surface extraction and frozen routing diagnostics."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from .attention import FrozenField, FrozenSoftmax
from .data import save_json, surface
from .modulation import expert_spacing, summarize, weight_diagnostics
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


def sample_grid(model, resolution: int, chunk: int, radius=None):
    # Stream coordinates to keep only the scalar grid resident.
    field = np.empty(resolution**3, dtype="f")
    for i in range(0, len(field), chunk):
        ids = np.arange(i, min(i + chunk, len(field)))
        x = (
            np.stack(np.unravel_index(ids, (resolution,) * 3), 1)
            * (2 / (resolution - 1))
            - 1
        )
        if radius is not None:
            x *= radius
        field[ids] = predict(model, x, chunk)
    return field.reshape((resolution,) * 3)


def mesh_from_grid(field, radius=None):
    resolution = field.shape[0]
    if not np.isfinite(field).all() or not field.min() < 0 < field.max():
        raise ValueError("Invalid field or missing zero crossing")
    v, f, _, _ = marching_cubes(
        field,
        0,
        spacing=(2 / (resolution - 1),) * 3,
        gradient_direction="descent",
        allow_degenerate=False,
    )
    vertices = v - 1
    if radius is not None:
        vertices = vertices * radius
    return trimesh.Trimesh(vertices, f, process=False)


def extract(model, resolution: int, chunk: int):
    return mesh_from_grid(sample_grid(model, resolution, chunk))


def box_distance(x, half_extent):
    """Signed distance to the centered, normalized input bounding box."""
    d = np.abs(x) - half_extent
    return np.linalg.norm(d.clip(min=0), axis=-1) + d.max(axis=-1).clip(max=0)


def grid_radius(half_extent):
    """Sample the known box plus 10% padding along every axis of normalized space."""
    half = np.asarray(half_extent)
    if half.shape != (3,) or not np.all((half > 0) & (half < 1)):
        raise ValueError("Expected three positive half-extents inside the unit cube")
    return np.minimum(1.0, 1.1 * half)


def bound_grid(field, half_extent, radius=None):
    # Process one plane at a time so the optional projection scales to large grids.
    axis = np.linspace(-1, 1, len(field), dtype=field.dtype)
    points = np.empty((len(axis), len(axis), 3), dtype=field.dtype)
    span = (1.0, 1.0, 1.0) if radius is None else radius
    points[..., 1] = axis[:, None] * span[1]
    points[..., 2] = axis * span[2]
    out = np.empty_like(field)
    for i, coord in enumerate(axis):
        points[..., 0] = coord * span[0]
        np.maximum(field[i], box_distance(points, half_extent), out=out[i])
    return out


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
    # Spacing-relative fields, comparable across anchor counts and gate families.
    router = getattr(model, "router", None)
    if router is not None:
        fields = router.diagnose_weights(x, a)
    else:
        r_k = expert_spacing(model.p)[1]
        fields = weight_diagnostics(a, distance.square(), r_k)
        if ell_tensor is not None:
            fields["ell_over_rk"] = ell_tensor / r_k
    result["diagnostics"] = summarize(fields)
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


def query_metrics(pred, y, volume_pred, truth):
    err = pred - y
    if not np.isfinite(err).all() or not np.isfinite(volume_pred).all():
        raise ValueError("Invalid predictions")
    out = {}
    for prefix, idx in [
        ("", np.ones(len(y), bool)),
        ("near_", abs(y) <= 0.02),
        ("far_", abs(y) > 0.02),
        ("positive_", y >= 0),
        ("negative_", y < 0),
    ]:
        out[prefix + "mae"] = float(abs(err[idx]).mean()) if idx.any() else None
        out[prefix + "rmse"] = (
            float(np.sqrt((err[idx] ** 2).mean())) if idx.any() else None
        )
    inside = volume_pred < 0
    out.update(
        sign=float((inside == truth).mean()),
        iou=float((inside & truth).sum() / max(1, (inside | truth).sum())),
    )
    return out


def score_grid(grid, gt, c, output, started, radius=None):
    result = {}
    try:
        mesh = mesh_from_grid(grid, radius)
        result["mesh_s"] = perf_counter() - started
        mesh.export(output)
        result.update(mesh_metrics(gt, mesh, c["id"], c["surface_points"]))
    except (ValueError, RuntimeError) as exc:
        result["mesh_failure"] = str(exc)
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
    if (
        getattr(model, "kind", None) == "separable_softmax"
        and model.gate_kernel == "gaussian"
    ):
        hot = FrozenSoftmax(model)
        out["packed_bytes"] = sum(t.nbytes for t in hot.state_dict().values())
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
    pred = predict(hot, x, c["chunk"])
    volume_pred = predict(hot, a["volume"], c["chunk"])
    truth = a["truth"].ravel() < 0
    out.update(query_metrics(pred, y, volume_pred, truth))
    out["constant"] = float(abs(y - np.median(a["y"][a["split"] == 0])).mean())
    if hasattr(model, "kind"):
        # Prepared queries are grouped by stratum. Cover the whole split.
        idx = np.linspace(0, len(x) - 1, min(512, len(x)), dtype=int)
        out["routing"] = routing(
            model,
            torch.tensor(x[idx], device=device),
            torch.tensor(y[idx, None], device=device),
        )
        save_json(path.with_name("diagnostics.json"), out["routing"]["diagnostics"])
    gt = trimesh.Trimesh(a["vertices"], a["faces"], process=False)
    t = perf_counter()
    grid = sample_grid(hot, c["resolution"], c["chunk"])
    grid_s = perf_counter() - t
    out.update(score_grid(grid, gt, c, path.with_name("mesh.ply"), t))
    if c.get("box_bound", False):
        half = (gt.extents / 2).astype("f")
        lower = box_distance(x, half)
        volume_lower = box_distance(a["volume"], half)
        bounded = query_metrics(
            np.maximum(pred, lower), y, np.maximum(volume_pred, volume_lower), truth
        )
        bounded["max_label_violation"] = float(
            max(0, (lower - y).max(), (volume_lower - a["truth"].ravel()).max())
        )
        bounded["half_extent"] = half.tolist()
        t = perf_counter() - grid_s
        bounded.update(
            score_grid(bound_grid(grid, half), gt, c, path.with_name("bounded.ply"), t)
        )
        out["bounded"] = bounded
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
