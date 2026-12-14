"""Audit source overlap and repeated geometry in the historical cohort."""

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from moe_sdf.data import save_json


def match(a, b):
    """Smallest two-sided vertex Hausdorff distance over signed axis permutations."""
    best = dict(distance=float("inf"))
    query = cKDTree(a)
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            x = b[:, order] * signs
            distance = max(query.query(x)[0].max(), cKDTree(x).query(a)[0].max())
            if distance < best["distance"]:
                matrix = np.eye(3)[list(order)] * np.array(signs)[:, None]
                best = dict(
                    distance=float(distance),
                    permutation=order,
                    signs=signs,
                    reflection=bool(np.linalg.det(matrix) < 0),
                )
    return best


def main():
    old = json.loads(Path("manifests/thingi10k.json").read_text())["shapes"]
    new = json.loads(Path("manifests/thingi10k_confirm.json").read_text())
    design = new["previous_designs"]
    info = {s["id"]: s for s in old}
    vertices = {}
    for r in old:
        with np.load(Path("data/processed/thingi10k") / (r["id"] + ".npz")) as data:
            vertices[r["id"]] = data["vertices"]
    groups = {
        role: {design[s["id"]] for s in old if s["role"] == role}
        for role in ("dev", "main")
    }
    fresh = {s["thing_id"] for s in new["shapes"]}
    check = []
    for u, v in itertools.combinations(vertices, 2):
        a, b = vertices[u], vertices[v]
        if len(a) != len(b) or info[u]["faces"] != info[v]["faces"]:
            continue
        check.append(
            dict(
                first=u,
                second=v,
                roles=[info[u]["role"], info[v]["role"]],
                aligned_distance=float(
                    max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max())
                ),
                best=match(a, b),
            )
        )
    probes = []
    for item in new["shapes"]:
        with np.load(
            Path("data/processed/thingi10k_confirm") / (item["id"] + ".npz")
        ) as data:
            probes.append(
                dict(
                    id=item["id"],
                    extent=np.ptp(data["vertices"], axis=0).tolist(),
                    occupancy_probes=len(data["truth"]),
                    inside=int((data["truth"] < 0).sum()),
                )
            )
    report = dict(
        probes=probes,
        archive_designs={role: sorted(v) for role, v in groups.items()},
        archive_shared_designs=sorted(groups["dev"] & groups["main"]),
        confirmation_designs=len(fresh),
        overlap_with_archive=sorted(fresh & set(design.values())),
        metric="Two-sided vertex Hausdorff distance in the normalized box. Only equal vertex and face counts are checked.",
        pairs=check,
    )
    save_json(Path("results/design_audit.json"), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
