"""Matched views, field slices and routing diagnostics from local checkpoints."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
import trimesh

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import audit_signs, oracle, save_json
from .diagnostics import inference_model
from .evidence import avg, group
from .figures import GOLD, INK, MUTE, TEAL
from .training import get_data, gradient, restore


def unit(a):
    return a / np.linalg.norm(a)


def camera(gt):
    """Look mostly along the shortest box axis. Use the same view for all fits."""
    order = np.argsort(-gt.extents)
    axes = np.eye(3)[order]
    view = unit(np.array([0.48, -0.65, 1.0]) @ axes)
    right = unit(np.cross(axes[1], view))
    if right @ axes[0] < 0:
        right = -right
    up = unit(np.cross(view, right))
    if up @ axes[1] < 0:
        up = -up
    frame = np.stack([right, up, view], axis=1)
    return frame, order


def render_mesh(mesh, frame, scale, resolution=320):
    """Orthographic ray casting against the actual triangles, with fixed shading."""
    import igl

    v, f = mesh.vertices, mesh.faces
    tree = igl.AABB()
    tree.init(v, f)
    axis = np.linspace(-scale, scale, resolution)
    screen = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    source = screen @ frame[:, :2].T + 3 * frame[:, 2]
    direction = np.repeat(-frame[:, 2][None, :], len(screen), axis=0)
    face, depth, _ = tree.intersect_ray_first(v, f, source, direction)
    hit = face >= 0
    img = np.ones((len(screen), 3))
    if hit.any():
        world = source[hit] + depth[hit, None] * direction[hit]
        normals = mesh.face_normals[face[hit]]
        local = normals @ frame
        light = unit(np.array([-0.38, 0.76, 0.58]))
        diffuse = np.maximum(local @ light, 0)
        specular = np.maximum(local @ unit(light + [0, 0, 1]), 0) ** 32
        sun = np.repeat((frame @ light)[None, :], len(world), axis=0)
        caster, _, _ = tree.intersect_ray_first(v, f, world + 1.0e-5 * sun, sun)
        visibility = np.where(caster < 0, 1.0, 0.35)
        brightness = (
            0.26 + 0.22 * np.maximum(local[:, 2], 0) + visibility * 0.55 * diffuse
        )
        base = np.array([0.45, 0.75, 0.79])
        img[hit] = np.clip(
            brightness[:, None] * base + 0.14 * (specular * visibility)[:, None], 0, 1
        )
    return img.reshape(resolution, resolution, 3)


def reference_image(gt, points, sid):
    y = oracle(gt, points, sid)
    audit_signs(gt, points, y)
    return y.ravel()


def grade_slice(gt, sid, order, size=144):
    axis = np.linspace(-1, 1, size)
    xy = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    points = xy @ np.eye(3)[order[:2]]
    # Avoid the medial plane of symmetric thin solids.
    points[:, order[2]] = 0.10 * gt.extents[order[2]]
    truth = reference_image(gt, points, sid)
    # Finite differences are for display only. Metrics use the continuous oracle.
    h = 0.0005
    grad = np.column_stack(
        [
            (
                reference_image(gt, points + h * e, sid)
                - reference_image(gt, points - h * e, sid)
            )
            / (2 * h)
            for e in np.eye(3)
        ]
    )
    return (
        torch.tensor(points, dtype=torch.float32),
        truth.reshape(size, size),
        np.linalg.norm(grad, axis=1).reshape(size, size),
    )


def slice_prediction(model, points, shape, half=None):
    predictions = []
    norms = []
    for chunk in points.split(2048):
        x = chunk.detach().requires_grad_()
        pred = model(x)
        if half is not None:
            d = x.abs() - torch.as_tensor(half, dtype=x.dtype)
            lower = d.relu().norm(dim=1) + d.amax(dim=1).clamp(max=0)
            pred = torch.maximum(pred, lower[:, None])
        predictions.append(pred.detach().numpy())
        norms.append(gradient(pred, x).norm(dim=1).numpy())
    return np.concatenate(predictions).reshape(shape), np.concatenate(norms).reshape(
        shape
    )


def load_case(rows, sid):
    cells = {
        r["model"]: r
        for r in rows
        if r["id"] == sid and r["seed"] == 0 and r["status"] == "complete"
    }
    path = Path(cells["B0"]["output"]) / "best.pt"
    _, c = restore(path)
    raw = get_data(c)
    gt = trimesh.Trimesh(raw["vertices"], raw["faces"], process=False)
    return cells, raw, gt


def render_case(rows, sid, dest, *, gate_comparison=False):
    cells, _, gt = load_case(rows, sid)
    frame, order = camera(gt)
    points, truth, ref_norm = grade_slice(gt, sid, order)
    lineup = [
        ("Reference", "Input"),
        ("B0", "Regular"),
        ("S1", "Exact"),
        ("L2", "Adaptive ORF"),
        ("L3", "Landmarks"),
        ("L3", "With box bound"),
    ]
    if gate_comparison:
        lineup[3:] = [("S2", "Local start"), ("S3", "Equal start"), ("L3", "Landmarks")]
    cases = []
    for i, (model, title) in enumerate(lineup):
        if not i:
            cases.append((gt, truth, ref_norm, None))
            continue
        bounded = not gate_comparison and i == len(lineup) - 1
        row = cells[model]
        folder = Path(row["output"])
        m, _ = restore(folder / "best.pt")
        pred, norm = slice_prediction(
            inference_model(m), points, truth.shape, gt.extents / 2 if bounded else None
        )
        scores = row["bounded"] if bounded else row
        ply = folder / ("bounded.ply" if bounded else "mesh.ply")
        mesh = (
            None if "mesh_failure" in scores else trimesh.load_mesh(ply, process=False)
        )
        cases.append((mesh, pred, norm, scores))
    scale = (
        max(
            np.max(np.abs(mesh.vertices @ frame[:, :2]))
            for mesh, _, _, _ in cases
            if mesh is not None
        )
        * 1.04
    )
    fig, axes = plt.subplots(4, 6, figsize=(12.5, 8.5))
    fig.subplots_adjust(
        left=0.058, right=0.928, bottom=0.048, top=0.893, wspace=0.065, hspace=0.08
    )
    cross = "xyz"[order[2]]
    coordinate = float(points[0, order[2]])
    fig.text(
        0.058,
        0.97,
        f"Design file {sid}   /   {len(gt.faces):,} triangles",
        fontweight="bold",
        size=14,
        color=INK,
    )
    fig.text(
        0.928,
        0.97,
        f"Seed 0     •     {cross} = {coordinate:.3f}     •     64³ grid",
        ha="right",
        color=MUTE,
        size=11,
    )
    colors = []
    for j, ((model, title), (mesh, pred, norm, scores)) in enumerate(
        zip(lineup, cases)
    ):
        ax = axes[0, j]
        ax.set_title(
            (f"{model}  ·  {title}" if j else "Reference"),
            color=INK,
            fontweight="bold",
            fontsize=10,
        )
        if mesh is not None:
            ax.imshow(render_mesh(mesh, frame, scale), origin="lower")
        else:
            ax.text(
                0.5,
                0.5,
                "No zero crossing",
                ha="center",
                va="center",
                transform=ax.transAxes,
                color=GOLD,
            )
        if scores is not None:
            quality = f"IoU {scores['iou']:.3f}"
            topology = (
                "closed"
                if scores.get("closed")
                else "open"
                if mesh is not None
                else "failed"
            )
            ax.text(
                0.5,
                0.004,
                f"{quality}  ·  {topology}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=INK,
                transform=ax.transAxes,
                bbox=dict(fc="white", ec="none", pad=1, alpha=0.90),
            )
        for r, (img, palette, low, high) in enumerate(
            [
                (pred, "RdBu_r", -0.28, 0.28),
                (np.abs(pred - truth), "magma", 0, 0.05),
                (norm, "PuOr_r", 0.5, 1.5),
            ],
            1,
        ):
            ax = axes[r, j]
            if r == 2 and j == 0:
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.text(
                    0.06, 0.82, "Test MAE × 1,000", size=9.5, weight="bold", color=INK
                )
                names = [
                    name if title != "With box bound" else name + " + box"
                    for name, title in lineup[1:]
                ]
                for ix, (label, cell) in enumerate(zip(names, cases[1:])):
                    ax.text(0.06, 0.65 - 0.13 * ix, label, size=9.1, color=MUTE)
                    ax.text(
                        0.9,
                        0.65 - 0.13 * ix,
                        f"{cell[3]['mae'] * 1000:.2f}",
                        size=9.1,
                        color=INK,
                        ha="right",
                    )
                continue
            im = ax.imshow(img, origin="lower", cmap=palette, vmin=low, vmax=high)
            if j == 1:
                colors.append(im)
            if r == 1 and pred.min() < 0 < pred.max():
                ax.contour(pred, levels=[0], colors=INK, linewidths=0.85)
            if r == 2 and truth.min() < 0 < truth.max():
                ax.contour(
                    truth, levels=[0], colors="white", linewidths=0.55, alpha=0.85
                )
    for i, label in enumerate(
        ["Mesh", "Signed distance", "Absolute error", "Gradient norm"]
    ):
        axes[i, 0].set_ylabel(
            label, color=INK, fontsize=10.5, fontweight="bold", labelpad=10
        )
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        if i:
            bb = axes[i, -1].get_position()
            cb = fig.colorbar(
                colors[i - 1],
                cax=fig.add_axes([0.943, bb.y0 + 0.012, 0.008, bb.height - 0.024]),
            )
            cb.outline.set_visible(False)
            cb.ax.tick_params(length=0, labelsize=8.5)
    fig.savefig(dest, bbox_inches="tight", pad_inches=0.1, dpi=160)
    plt.close(fig)
    return dict(
        id=sid, triangles=len(gt.faces), slice_axis=cross, coordinate=coordinate, seed=0
    )


def render_anchors(rows, sid, dest):
    cells, a, gt = load_case(rows, sid)
    frame, order = camera(gt)
    # The query is a fixed audit point shared by all samplers.
    q = a["audit"][0]
    plane = np.eye(3)[order[:2]].T
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    fig.subplots_adjust(wspace=0.09)
    upper = 0
    sets = []
    for mid, label in (
        ("SR", "Uniform random"),
        ("SF", "Farthest point"),
        ("S1", "Weighted medoids"),
    ):
        m, _ = restore(Path(cells[mid]["output"]) / "best.pt")
        with torch.no_grad():
            w = m(torch.tensor(q[None]), True)[1]["weights"].numpy()[0]
        upper = max(upper, w.max())
        sets.append((mid, label, m.p.numpy() @ plane, w))
    for ax, (mid, label, p, w) in zip(axes, sets):
        audit = a["audit"] @ plane
        ax.scatter(*audit.T, s=0.55, alpha=0.26, color="#7DA1B4", linewidth=0)
        idx = w.argsort()
        marks = ax.scatter(
            *p[idx].T,
            s=28,
            c=w[idx],
            vmin=0,
            vmax=upper,
            cmap="viridis",
            lw=0.65,
            edgecolor="white",
        )
        ax.scatter(
            *(q @ plane),
            marker="*",
            s=125,
            color=GOLD,
            edgecolor="white",
            linewidth=0.85,
        )
        ax.set_aspect("equal")
        ax.set(xlim=(-1, 1), ylim=(-1, 1))
        ax.set_title(label, fontsize=11, weight="bold", color=INK)
        ax.set_xlabel(
            f"Audit P95   {cells[mid]['sampling']['p95']:.3f}", fontsize=9.5, color=MUTE
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    cb = fig.colorbar(marks, cax=fig.add_axes([0.926, 0.26, 0.012, 0.48]))
    cb.set_label("Attention weight", color=INK)
    cb.outline.set_visible(False)
    fig.savefig(dest, bbox_inches="tight", pad_inches=0.15, dpi=165)
    plt.close(fig)


def render_examples(rows, root, folder):
    torch.set_num_threads(1)
    items = json.loads(Path("manifests/thingi10k_confirm.json").read_text())["shapes"]
    by_shape = group(
        [r for r in rows if r["model"] == "L3" and r["status"] == "complete"], "id"
    )
    worst = max(by_shape, key=lambda s: avg(by_shape[s], "mae"))
    choices = {"simple": items[0]["id"], "detailed": items[-10]["id"], "failure": worst}
    results = {}
    for name, sid in choices.items():
        results[name] = render_case(rows, sid, folder / f"example_{name}.png")
    controls = root / "controls.json"
    if controls.exists():
        extra = json.loads(controls.read_text())["runs"]
        results["initialization"] = render_case(
            rows + extra,
            "113342",
            folder / "example_initialization.png",
            gate_comparison=True,
        )
    render_anchors(rows, choices["detailed"], folder / "coverage.png")
    centers = root / "centers.json"
    if centers.exists():
        land = json.loads(centers.read_text())["runs"]
        resolution_file = root / "centers_resolution.json"
        high = (
            json.loads(resolution_file.read_text())["rows"]
            if resolution_file.exists()
            else []
        )
        results["centers"] = render_centers(land, folder / "example_centers.png", high)
    resolution = root / "resolution.json"
    if resolution.exists():
        render_thin(
            rows, json.loads(resolution.read_text())["rows"], folder / "thin_grid.png"
        )
    save_json(
        root / "field_examples.json",
        dict(
            rule="First design in the smallest and largest face-count bands, the largest seed-mean L3 test MAE and the case that motivated the initial-scale comparison.",
            examples=results,
        ),
    )


def render_centers(rows, dest, high=()):
    """Compare five deterministic objects without choosing images by error."""
    manifest = json.loads(Path("manifests/thingi10k_centers.json").read_text())
    items = [members[0] for members in group(manifest["shapes"], "category").values()]
    chosen = [r for r in rows if r["model"] == "B0" or r["config"]["k"] == 512]
    grids = {
        r["key"]: r for r in high if r["resolution"] == 256 and r["variant"] == "raw"
    }
    resolution = 256 if grids else 64
    labels = [
        "Reference",
        "B0  ·  Regular",
        "S3  ·  Exact",
        "L3  ·  Fixed",
        "L4  ·  Learned",
    ]
    fig, axes = plt.subplots(len(items), len(labels), figsize=(10.5, 2.12 * len(items)))
    fig.subplots_adjust(
        left=0.06, right=0.99, bottom=0.04, top=0.925, wspace=0.04, hspace=0.14
    )
    fig.text(0.05, 0.98, "Surfaces at 512 anchors", color=INK, size=14, weight="bold")
    fig.text(
        0.99,
        0.98,
        f"Seed 0    •    {resolution}³ cube    •    Raw predictions",
        color=MUTE,
        size=10.5,
        ha="right",
    )
    for i, item in enumerate(items):
        cells, _, gt = load_case(chosen, item["id"])
        frame, _ = camera(gt)
        predictions = [cells[m] for m in ("B0", "S3", "L3", "L4")]
        meshes = [gt]
        for r in predictions:
            if grids:
                cell = grids[r["key"]]
                path = Path("runs/centers_resolution") / r["key"] / "256-raw.ply"
            else:
                cell = r
                path = Path(r["output"]) / "mesh.ply"
            meshes.append(
                None
                if "mesh_failure" in cell
                else trimesh.load_mesh(path, process=False)
            )
        scale = (
            max(
                np.max(np.abs(m.vertices @ frame[:, :2]))
                for m in meshes
                if m is not None
            )
            * 1.045
        )
        for j, (ax, m) in enumerate(zip(axes[i], meshes)):
            if i == 0:
                ax.set_title(labels[j], size=11, loc="center", color=INK)
            if m is not None:
                ax.imshow(render_mesh(m, frame, scale, resolution=400), origin="lower")
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No zero crossing",
                    color=GOLD,
                    ha="center",
                    transform=ax.transAxes,
                )
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j == 0:
                ax.set_xlabel(
                    f"File {item['id']}  ·  {item['faces']:,} faces",
                    color=INK,
                    size=8.8,
                )
            else:
                row = predictions[j - 1]
                ax.set_xlabel(
                    f"MAE {row['mae']:.4f}    IoU {row['iou']:.3f}",
                    color=MUTE,
                    size=8.8,
                )
    fig.savefig(dest, bbox_inches="tight", dpi=180, facecolor="white", pad_inches=0.14)
    plt.close(fig)
    return dict(
        rule="First admitted design in each face-count band of the landmark experiment.",
        ids=[r["id"] for r in items],
        seed=0,
        k=512,
        resolution=resolution,
    )


def render_thin(rows, cells, dest):
    """Display the grid failure identified in the post-hoc geometry audit."""
    sid = "168075"
    records, a, gt = load_case(rows, sid)
    key = records["L3"]["key"]
    index = {(r["resolution"], r["variant"]): r for r in cells if r["key"] == key}
    methods = [(64, "raw"), (64, "bounded"), (64, "box_grid"), (256, "bounded")]
    if not all(k in index for k in methods):
        return
    views = [gt]
    for resolution, name in methods:
        row = index[resolution, name]
        path = Path("runs/resolution") / key / f"{resolution}-{name}.ply"
        views.append(
            None if "mesh_failure" in row else trimesh.load_mesh(path, process=False)
        )
    frame, order = camera(gt)
    scale = (
        max(
            np.abs(mesh.vertices @ frame[:, :2]).max()
            for mesh in views
            if mesh is not None
        )
        * 1.05
    )
    fig = plt.figure(figsize=(12.0, 5.5))
    grid = fig.add_gridspec(
        2,
        10,
        left=0.06,
        right=0.96,
        bottom=0.12,
        top=0.87,
        height_ratios=[1.1, 0.9],
        hspace=0.51,
        wspace=0.34,
    )
    titles = ["Reference", "Raw · 64³", "Box · 64³", "Padded box · 64³", "Box · 256³"]
    fig.text(
        0.06,
        0.968,
        "Thin geometry    /    file 168075",
        color=INK,
        fontweight="bold",
        size=14,
    )
    fig.text(
        0.96,
        0.968,
        "One frozen L3 field    •    seed 0",
        ha="right",
        color=MUTE,
        fontsize=10.5,
    )
    for j, (mesh, title) in enumerate(zip(views, titles)):
        ax = fig.add_subplot(grid[0, 2 * j : 2 * j + 2])
        ax.set_title(title, color=INK, fontweight="bold", fontsize=10.5)
        if mesh is not None:
            ax.imshow(render_mesh(mesh, frame, scale), origin="lower")
        else:
            ax.set_facecolor("#F9F0EB")
            ax.text(
                0.5,
                0.5,
                "No interior\ngrid samples",
                ha="center",
                va="center",
                transform=ax.transAxes,
                color=GOLD,
                size=12,
                fontweight="bold",
            )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if j == 0:
            label = "Input thickness 0.02755"
        elif mesh is None:
            label = "No zero crossing"
        else:
            v = index[methods[j - 1]]["chamfer"]
            label = f"Chamfer  {v:.5f}"
        ax.set_xlabel(label, color=MUTE, fontsize=9.3)
    thin = order[-1]
    half = gt.extents[thin] / 2
    for j, (limit, title) in enumerate(
        [(1.0, "Full cube"), (half * 1.1, "Padded box")]
    ):
        ax = fig.add_subplot(grid[1, :4] if j == 0 else grid[1, 6:])
        planes = np.linspace(-limit, limit, 64)
        inside = np.abs(planes) < half
        ax.set_title(
            f"{title}   /   {inside.sum()} of 64 planes within thickness",
            color=INK,
            fontsize=10.5,
        )
        ax.axvspan(-half, half, color="#E0F2EE", label="Box interior")
        ax.axvline(-half, color=TEAL, lw=1.1)
        ax.axvline(half, color=TEAL, lw=1.1)
        ax.vlines(planes[inside], 0.12, 0.85, color=TEAL, lw=0.9)
        ax.vlines(planes[~inside], 0.12, 0.85, color=GOLD, lw=1.1)
        ax.set(
            xlim=(-0.036, 0.036),
            ylim=(0, 1),
            yticks=[],
            xticks=[-0.03, -0.015, 0, 0.015, 0.03],
        )
        ax.set_xlabel(
            "Normalized position along the thin axis", color=MUTE, fontsize=9.4
        )
        ax.tick_params(axis="x", length=0, labelsize=8.5, pad=4)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(dest, dpi=165, bbox_inches="tight", pad_inches=0.17)
    plt.close(fig)
