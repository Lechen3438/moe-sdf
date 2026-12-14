"""Mesh admission, analytic controls and deterministic query splits."""

import hashlib
import importlib.metadata
import json
from pathlib import Path, PurePath
from time import perf_counter

import numpy as np
import trimesh


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matches_run_directory(expected: PurePath, recorded: str) -> bool:
    """Compare archive and native separators without accepting a different run."""
    return (
        isinstance(recorded, str)
        and not expected.anchor
        and ".." not in expected.parts
        and recorded.replace("\\", "/") == expected.as_posix()
    )


def save_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    tmp.replace(path)


class Thingi10KAdapter:
    @staticmethod
    def load(path: Path) -> trimesh.Trimesh:
        if path.suffix == ".npz":
            with np.load(path) as f:
                return trimesh.Trimesh(f["vertices"], f["facets"], process=False)
        return trimesh.load_mesh(path, process=False)


ADAPTERS = {
    "thingi10k": Thingi10KAdapter,
    "thingi10k_confirm": Thingi10KAdapter,
    "thingi10k_replication": Thingi10KAdapter,
    "thingi10k_normals": Thingi10KAdapter,
    "thingi10k_centers": Thingi10KAdapter,
}
AUDITED_DATASETS = frozenset(
    {
        "thingi10k_confirm",
        "thingi10k_replication",
        "thingi10k_normals",
        "thingi10k_centers",
    }
)


def normalize(mesh: trimesh.Trimesh, strict: bool = True):
    import igl

    if (
        len(mesh.vertices) == 0
        or len(mesh.faces) == 0
        or not np.isfinite(mesh.vertices).all()
    ):
        raise ValueError("Nonfinite or empty geometry")
    # Unify identical position indices at OBJ texture seams and STL triangle boundaries.
    mesh.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=12)
    if not strict:
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0 or mesh.extents.max() <= 0:
        raise ValueError("Degenerate geometry after vertex/face cleanup")
    checks = dict(
        nondegenerate=bool(mesh.nondegenerate_faces().all()),
        unique=bool(mesh.unique_faces().all()),
        closed=bool(mesh.is_watertight),
        oriented=bool(mesh.is_winding_consistent),
        manifold=bool(
            igl.is_vertex_manifold(mesh.faces).all()
            and igl.is_edge_manifold(mesh.faces)
        ),
        positive=bool(mesh.volume > 0) if mesh.is_watertight else False,
        single=bool(mesh.body_count == 1),
    )
    if strict and not all(checks.values()):
        raise ValueError(
            "Rejected geometry: " + ", ".join(k for k, v in checks.items() if not v)
        )
    center = mesh.bounds.mean(0)
    scale = float(mesh.extents.max() / 1.8)
    mesh.vertices = (mesh.vertices - center) / scale
    strict_ok = all(checks.values())
    sign_backend = "pseudonormal" if strict_ok else "fast_winding_number"
    if not strict_ok:
        rng = np.random.default_rng(0)
        probes = rng.uniform(-0.9, 0.9, (2048, 3))
        d = igl.signed_distance(
            probes,
            mesh.vertices,
            mesh.faces,
            igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER,
        )[0]
        if not np.isfinite(d).all() or (d < -1e-3).mean() < 1e-3:
            raise ValueError(
                "Rejected geometry: winding number found no valid interior volume"
            )
    mesh.metadata["quality_checks"] = checks
    mesh.metadata["body_count"] = int(mesh.body_count)
    mesh.metadata["track"] = "strict_manifold" if strict_ok else "winding_number"
    mesh.metadata["sign_backend"] = sign_backend
    return mesh, center, scale


def oracle(mesh, x: np.ndarray, sid: str) -> np.ndarray:
    if sid == "sphere":
        s = np.linalg.norm(x, axis=1) - 0.9
    elif sid == "box":
        d = np.abs(x) - mesh.extents / 2
        s = np.linalg.norm(d.clip(min=0), axis=1) + d.max(1).clip(max=0)
    else:
        import igl

        use_winding = (
            mesh is not None
            and mesh.metadata.get("sign_backend") == "fast_winding_number"
        )
        sign_type = (
            igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER
            if use_winding
            else igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
        )
        s = igl.signed_distance(
            x.astype(float),
            mesh.vertices,
            mesh.faces,
            sign_type,
        )[0]
    if not np.isfinite(s).all():
        raise ValueError("Invalid signed distances")
    return s[:, None].astype("f")


def surface(mesh, sid, count, rng):
    if sid == "sphere":
        n = rng.normal(size=(count, 3))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        return n * 0.9, n
    points, faces = trimesh.sample.sample_surface(mesh, count, seed=rng)
    return points, mesh.face_normals[faces]


def audit_signs(mesh, queries, signed):
    """Cross-check pseudonormals and resolve disagreements with full winding numbers."""
    import igl

    v, f = mesh.vertices, mesh.faces
    x = queries.astype(float)
    fast = igl.fast_winding_number(v, f, x)
    if not np.isfinite(fast).all():
        raise ValueError("Invalid winding-number audit")
    check = (fast > 0.5) != (signed[:, 0] < 0)
    exact = igl.winding_number(v, f, x[check]) if check.any() else np.empty(0)
    if not np.isfinite(exact).all():
        raise ValueError("Invalid winding number at a disputed query")
    old = signed[check, 0]
    resolved = np.where(exact > 0.5, -np.abs(old), np.abs(old))
    signed[check, 0] = resolved
    return dict(
        checked=len(x),
        disputed=int(check.sum()),
        corrected=int((old != resolved).sum()),
    )


def prepare_one(dataset, item, root, config, manifest_hash, strict: bool = True):
    start = perf_counter()
    sid = item["id"]
    rng = np.random.default_rng(config["data_seed"])
    if dataset == "synthetic":
        mesh = (
            trimesh.creation.icosphere(radius=0.9)
            if sid == "sphere"
            else trimesh.creation.box([1.8, 1.4, 1.2])
        )
        center, scale, sha = np.zeros(3), 1.0, sid
    else:
        source = Path(root) / item["path"]
        sha = digest(source)
        if item.get("source_sha256", sha) != sha:
            raise ValueError(f"Source hash mismatch for {sid}")
        use_strict = strict and item.get("track") != "winding_number"
        mesh, center, scale = normalize(
            ADAPTERS[dataset].load(source), strict=use_strict
        )
    t = perf_counter()
    p, n = surface(mesh, sid, config["pool"], rng)
    audit, _ = surface(mesh, sid, config["audit"], rng)
    pool_time = perf_counter() - t
    count = config["queries"]
    near = 4 * count // 5
    a, _ = surface(mesh, sid, near, rng)
    x = np.concatenate(
        [
            (
                a
                + rng.normal(size=a.shape) * rng.choice([0.005, 0.02, 0.05], (near, 1))
            ).clip(-1, 1),
            rng.uniform(-1, 1, (count - near, 3)),
        ]
    ).astype("f")
    split = np.empty(count, dtype="i1")
    for ids in (np.arange(near), np.arange(near, count)):
        rng.shuffle(ids)
        for j, b in enumerate(
            np.split(ids, [int(0.8 * len(ids)), int(0.9 * len(ids))])
        ):
            split[b] = j
    volume = rng.uniform(-1, 1, (config["volume"], 3)).astype("f")
    y = oracle(mesh, x, sid)
    truth = oracle(mesh, volume, sid)
    sign_audit = None
    if dataset in AUDITED_DATASETS:
        sign_audit = {
            "supervision": audit_signs(mesh, x, y),
            "occupancy": audit_signs(mesh, volume, truth),
        }
    path = Path("data/processed") / dataset / f"{sid}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(
        item,
        sha256=sha,
        manifest=manifest_hash,
        center=center.tolist(),
        scale=scale,
        settings=config,
        sign_audit=sign_audit,
        backend="analytic"
        if dataset == "synthetic"
        else "libigl " + importlib.metadata.version("libigl"),
        track="analytic"
        if dataset == "synthetic"
        else mesh.metadata.get("track", "strict_manifold"),
        sign_backend="analytic"
        if dataset == "synthetic"
        else mesh.metadata.get("sign_backend", "pseudonormal"),
        body_count=1 if dataset == "synthetic" else mesh.metadata.get("body_count", 1),
        quality_checks=None
        if dataset == "synthetic"
        else mesh.metadata.get("quality_checks"),
        status="accepted",
        pool_s=pool_time,
        prepare_s=perf_counter() - start,
    )
    with path.with_suffix(".tmp").open("wb") as out:
        np.savez(
            out,
            p=p.astype("f"),
            n=n.astype("f"),
            audit=audit.astype("f"),
            x=x,
            y=y,
            split=split,
            volume=volume,
            truth=truth,
            vertices=mesh.vertices,
            faces=mesh.faces,
            meta=json.dumps(meta),
        )
    path.with_suffix(".tmp").replace(path)
    return meta


def prepare(
    dataset,
    root,
    manifest,
    config,
    strict: bool = True,
    *,
    results_root=Path("results"),
):
    if dataset == "synthetic":
        entries = [
            dict(id=s, role="dev", category="analytic") for s in ["sphere", "box"]
        ]
        fingerprint = "analytic-v1"
    else:
        manifest = Path(manifest)
        entries = json.loads(manifest.read_text())["shapes"]
        if not entries:
            raise ValueError(f"No shapes in {manifest}. Check the selected cohort.")
        fingerprint = digest(manifest)
    audit = []
    for item in entries:
        try:
            row = prepare_one(dataset, item, root, config, fingerprint, strict=strict)
        except Exception as exc:
            row = dict(item, status="failed", error=str(exc))
        print(item["id"], row["status"], row.get("error", ""), flush=True)
        audit.append(row)
        save_json(results_root / f"{dataset}_audit.json", audit)
    if any(r["status"] == "failed" for r in audit):
        raise ValueError("Check audit for rejected shapes before running the matrix.")
