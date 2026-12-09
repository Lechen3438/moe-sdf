"""Freeze a metadata-stratified subset before training and fetch only those files."""

import csv
import io
import json
import subprocess
from pathlib import Path

REV = "2d5d3b2f3cd3711028ad75b12788c13b25559ec6"
BASE = f"https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/{REV}/"


def fetch(path: str) -> bytes:
    return subprocess.check_output(["curl", "-fsSL", "--retry", "3", BASE + path])


def main():
    root = Path("data/thingi10k")
    root.mkdir(parents=True, exist_ok=True)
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
    items = []
    for lo, hi in [(12, 100), (100, 500), (500, 2000), (2000, 5000), (5000, 20000)]:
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
    manifest = dict(version=REV, screened=len(rows), eligible=len(clean), shapes=items)
    Path("manifests/thingi10k.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for item in items:
        path = root / item["path"]
        if not path.exists():
            path.write_bytes(fetch("npz/" + path.name))
        print(path, flush=True)


if __name__ == "__main__":
    main()
