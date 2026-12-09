"""Mesh admission, analytic controls and deterministic query splits."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class ShapeNetAdapter:
    @staticmethod
    def load(path: Path) -> trimesh.Trimesh:
        return trimesh.load_scene(
            path, process=False, skip_materials=True
        ).to_geometry()


class Thingi10KAdapter:
    @staticmethod
    def load(path: Path) -> trimesh.Trimesh:
        if path.suffix == ".npz":
            with np.load(path) as f:
                return trimesh.Trimesh(f["vertices"], f["facets"], process=False)
        return trimesh.load_mesh(path, process=False)


ADAPTERS = {"shapenet": ShapeNetAdapter, "thingi10k": Thingi10KAdapter}


def normalize(mesh: trimesh.Trimesh):
    import igl

    if not np.isfinite(mesh.vertices).all():
        raise ValueError("Nonfinite geometry")
    # Unify identical position indices at OBJ texture seams and STL triangle boundaries.
    mesh.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=12)
    mesh.remove_unreferenced_vertices()
    checks = dict(
        nondegenerate=mesh.nondegenerate_faces().all(),
        unique=mesh.unique_faces().all(),
        closed=mesh.is_watertight,
        oriented=mesh.is_winding_consistent,
        manifold=igl.is_vertex_manifold(mesh.faces).all()
        and igl.is_edge_manifold(mesh.faces),
        positive=mesh.volume > 0,
        single=mesh.body_count == 1,
    )
    if not all(checks.values()):
        raise ValueError(
            "Rejected geometry: " + ", ".join(k for k, v in checks.items() if not v)
        )
    center = mesh.bounds.mean(0)
    scale = float(mesh.extents.max() / 1.8)
    mesh.vertices = (mesh.vertices - center) / scale
    return mesh, center, scale


def oracle(mesh, x: np.ndarray, sid: str) -> np.ndarray:
    if sid == "sphere":
        s = np.linalg.norm(x, axis=1) - 0.9
    elif sid == "box":
        d = np.abs(x) - mesh.extents / 2
        s = np.linalg.norm(d.clip(min=0), axis=1) + d.max(1).clip(max=0)
    else:
        import igl

        s = igl.signed_distance(
            x.astype(float),
            mesh.vertices,
            mesh.faces,
            igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL,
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


def prepare_one(dataset, item, root, config, manifest_hash):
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
        mesh, center, scale = normalize(ADAPTERS[dataset].load(source))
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
    path = Path("data/processed") / dataset / f"{sid}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(
        **item,
        sha256=sha,
        manifest=manifest_hash,
        center=center.tolist(),
        scale=scale,
        settings=config,
        backend="analytic"
        if dataset == "synthetic"
        else "libigl " + importlib.metadata.version("libigl"),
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


def prepare(dataset, root, manifest, config):
    if dataset == "synthetic":
        entries = [
            dict(id=s, role="dev", category="analytic") for s in ["sphere", "box"]
        ]
        fingerprint = "analytic-v1"
    else:
        manifest = Path(manifest)
        entries = json.loads(manifest.read_text())["shapes"]
        if not entries:
            raise ValueError(
                "Empty manifest. Run scripts/select_shapenet.py with an approved dataset first."
            )
        fingerprint = digest(manifest)
    audit = []
    for item in entries:
        try:
            row = prepare_one(dataset, item, root, config, fingerprint)
        except Exception as exc:
            row = dict(**item, status="failed", error=str(exc))
        print(item["id"], row["status"], row.get("error", ""), flush=True)
        audit.append(row)
        save_json(Path("results") / f"{dataset}_audit.json", audit)
    if any(r["status"] == "failed" for r in audit):
        raise ValueError("Check audit for rejected shapes before running the matrix.")
