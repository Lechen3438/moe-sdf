"""Freeze the first three admitted models per category in stable identifier order."""

import json
import sys
from pathlib import Path

from moe_sdf.data import ShapeNetAdapter, normalize, save_json

root = Path(sys.argv[1])
path = Path("manifests/shapenet.json")
spec = json.loads(path.read_text())
if spec["shapes"]:
    raise SystemExit("Manifest already frozen.")
errors = []
for category in spec["categories"]:
    accepted = 0
    for file in sorted((root / category).glob("*/models/model_normalized.obj")):
        try:
            mesh, _, _ = normalize(ShapeNetAdapter.load(file))
        except Exception as exc:
            errors.append(
                dict(
                    path=str(file.relative_to(root)),
                    reason=str(exc).replace(str(root), "<root>"),
                )
            )
            continue
        spec["shapes"].append(
            dict(
                id=file.parents[1].name,
                path=str(file.relative_to(root)),
                category=category,
                role="dev" if accepted == 0 else "main",
                faces=len(mesh.faces),
            )
        )
        accepted += 1
        if accepted == 3:
            break
    save_json(Path("results/shapenet_screen.json"), errors)
    if accepted < 3:
        raise SystemExit(f"Insufficient closed meshes in {category}: {accepted}/3")
save_json(path, spec)
