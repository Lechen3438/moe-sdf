"""Fetch one of the fixed Thingi10K cohorts, verifying all recorded hashes."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path

REV = "2d5d3b2f3cd3711028ad75b12788c13b25559ec6"
BASE = f"https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/{REV}/"
BANDS = [(12, 100), (100, 500), (500, 2000), (2000, 5000), (5000, 20000)]


def fetch(path: str) -> bytes:
    return subprocess.check_output(["curl", "-fsSL", "--retry", "3", BASE + path])


def eligible():
    rows = list(
        csv.DictReader(io.StringIO(fetch("metadata/geometry_data.csv").decode()))
    )
    clean = [
        r
        for r in rows
        if all(
            r[k] == "1"
            for k in [
                "solid",
                "oriented",
                "vertex_manifold",
                "edge_manifold",
                "num_connected_components",
            ]
        )
        and all(
            r[k] == "0"
            for k in [
                "num_boundary_edges",
                "num_duplicated_faces",
                "num_self_intersections",
                "num_geometrical_degenerated_faces",
                "num_combinatorial_degenerated_faces",
            ]
        )
    ]
    return rows, clean


def original(rows, clean):
    items = []
    for lo, hi in BANDS:
        group = sorted(
            (r for r in clean if lo <= int(r["num_faces"]) < hi),
            key=lambda r: int(r["file_id"]),
        )
        for i, r in enumerate(group[:3]):
            sid = r["file_id"]
            items.append(
                dict(
                    id=sid,
                    path=sid + ".npz",
                    category=f"{lo}-{hi - 1}",
                    faces=int(r["num_faces"]),
                    role="dev" if i == 0 else "main",
                )
            )
    assert len(items) == 15
    return dict(version=REV, screened=len(rows), eligible=len(clean), shapes=items)


def download(root, filename, expected=None):
    path = root / filename
    if path.exists():
        data = path.read_bytes()
    else:
        data = fetch("npz/" + filename)
    sha = hashlib.sha256(data).hexdigest()
    if expected and sha != expected:
        raise ValueError(f"Source hash mismatch for {path}")
    if not path.exists():
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)
    print(path, flush=True)
    return sha


def confirmation(
    root, rows, clean, *, replication=False, normal_control=False, centers=False
):
    import numpy as np

    from moe_sdf.data import Thingi10KAdapter, normalize

    source = csv.DictReader(io.StringIO(fetch("metadata/input_summary.csv").decode()))
    design = {row["ID"]: row["Thing ID"] for row in source}
    previous = ["thingi10k"]
    if replication or normal_control or centers:
        previous.append("thingi10k_confirm")
    per_band = 4 if replication else 10
    salt = "replication-v1/" if replication else "confirm-v1/"
    if normal_control or centers:
        previous.append("thingi10k_replication")
        per_band = 6
        salt = "normal-control-v1/"
    if centers:
        previous.append("thingi10k_normals")
        per_band = 4
        salt = "adaptive-centers-v1/"
    prior_ids = {}
    signatures = []

    def signature(path):
        mesh, _, _ = normalize(Thingi10KAdapter.load(path))
        return np.r_[np.sort(mesh.extents), mesh.area, mesh.volume]

    for dataset in previous:
        manifest = json.loads(Path(f"manifests/{dataset}.json").read_text())
        for item in manifest["shapes"]:
            prior_ids[item["id"]] = design[item["id"]]
            signatures.append(signature(Path("data") / dataset / item["path"]))
    used = set(prior_ids.values())
    items, excluded = [], []
    for lo, hi in BANDS:
        band = [row for row in clean if lo <= int(row["num_faces"]) < hi]
        band.sort(key=lambda r: hashlib.sha256((salt + r["file_id"]).encode()).digest())
        count = 0
        for row in band:
            sid = row["file_id"]
            thing = design[sid]
            if thing in used:
                excluded.append(dict(id=sid, reason="repeated design"))
                continue
            filename = sid + ".npz"
            sha = download(root, filename)
            try:
                sig = signature(root / filename)
            except ValueError as exc:
                excluded.append(dict(id=sid, reason=str(exc)))
                continue
            if any(
                np.allclose(sig, other, atol=1e-5, rtol=1e-5) for other in signatures
            ):
                excluded.append(dict(id=sid, reason="matching geometry summary"))
                continue
            used.add(thing)
            signatures.append(sig)
            items.append(
                dict(
                    id=sid,
                    thing_id=thing,
                    path=filename,
                    category=f"{lo}-{hi - 1}",
                    faces=int(row["num_faces"]),
                    role="main",
                    source_sha256=sha,
                )
            )
            count += 1
            if count == per_band:
                break
        if count < per_band:
            raise ValueError(f"Only {count} eligible designs in band {lo}-{hi - 1}")
    return dict(
        version=REV,
        screened=len(rows),
        eligible=len(clean),
        previous_designs=prior_ids,
        exclusions=excluded,
        shapes=items,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument(
        "--confirm", action="store_true", help="Fetch 50 distinct additional designs"
    )
    cohort.add_argument(
        "--replication", action="store_true", help="Fetch 20 new replication designs"
    )
    cohort.add_argument(
        "--normal-control",
        action="store_true",
        help="Fetch 30 new normal-control designs",
    )
    cohort.add_argument(
        "--centers",
        action="store_true",
        help="Fetch 20 independent landmark-control designs",
    )
    args = parser.parse_args()
    name = "thingi10k_confirm" if args.confirm else "thingi10k"
    if args.replication:
        name = "thingi10k_replication"
    if args.normal_control:
        name = "thingi10k_normals"
    if args.centers:
        name = "thingi10k_centers"
    root = Path("data") / name
    root.mkdir(parents=True, exist_ok=True)
    path = Path("manifests") / (name + ".json")
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest["version"] != REV:
            raise ValueError("Manifest revision differs from download revision")
    else:
        rows, clean = eligible()
        manifest = (
            confirmation(
                root,
                rows,
                clean,
                replication=args.replication,
                normal_control=args.normal_control,
                centers=args.centers,
            )
            if args.confirm or args.replication or args.normal_control or args.centers
            else original(rows, clean)
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2) + "\n")
    for item in manifest["shapes"]:
        download(root, item["path"], item.get("source_sha256"))


if __name__ == "__main__":
    main()
