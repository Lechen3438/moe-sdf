"""Freeze the first three admitted models per category in stable identifier order."""

import argparse
import json
from pathlib import Path

from moe_sdf.data import ShapeNetAdapter, normalize, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Path to extracted ShapeNetCore v2")
    parser.add_argument(
        "--allow-winding",
        action="store_true",
        help="Admit multi-body or open ShapeNet meshes via fast winding number when strict solids are scarce",
    )
    args = parser.parse_args()
    root = args.root
    path = Path("manifests/shapenet.json")
    spec = json.loads(path.read_text())
    if spec["shapes"]:
        raise SystemExit("Manifest already frozen.")
    errors = []
    for category in spec["categories"]:
        accepted = []
        candidates = sorted((root / category).glob("*/models/model_normalized.obj"))
        for strict_pass in [True, False] if args.allow_winding else [True]:
            if len(accepted) == 3:
                break
            seen = {entry["id"] for entry in accepted}
            for file in candidates:
                sid = file.parents[1].name
                if sid in seen:
                    continue
                try:
                    mesh, _, _ = normalize(
                        ShapeNetAdapter.load(file), strict=strict_pass
                    )
                except Exception as exc:
                    if strict_pass:
                        errors.append(
                            dict(
                                path=str(file.relative_to(root)),
                                reason=str(exc).replace(str(root), "<root>"),
                            )
                        )
                    continue
                accepted.append(
                    dict(
                        id=sid,
                        path=str(file.relative_to(root)),
                        category=category,
                        role="dev" if len(accepted) == 0 else "main",
                        faces=len(mesh.faces),
                        track=mesh.metadata.get("track", "strict_manifold"),
                    )
                )
                if len(accepted) == 3:
                    break
        spec["shapes"].extend(accepted)
        save_json(Path("results/shapenet_screen.json"), errors)
        if len(accepted) < 3:
            hint = (
                ""
                if args.allow_winding
                else " (re-run with --allow-winding for multi-part ShapeNet meshes)"
            )
            raise SystemExit(
                f"Insufficient admitted meshes in {category}: {len(accepted)}/3{hint}"
            )
    save_json(path, spec)


if __name__ == "__main__":
    main()
