"""Compare the archived and final recipes without pooling evaluation cohorts."""

import json
from pathlib import Path
from statistics import mean

from .evidence import center_labels, group, summary, surface_success

ORIGINAL = ("original_budget", "original_rate", "original_final")
INDEPENDENT = ("earlier_recipe", "architecture_check")
FAMILIES = (("S2", "S3"), ("L2", "L4"))


def original_tables(rows, designs, audit):
    """Average seeds per file, then files per design for a sensitivity check."""
    sources = {a["id"]: a for a in audit if a["role"] == "main"}
    expected = {(sid, seed) for sid in sources for seed in range(3)}
    totals, files = [], []
    for prior, final in FAMILIES:
        stages = (
            ("archive", "converged_multi", prior, 64),
            ("repeat", "original_budget", prior, 64),
            ("model", "original_budget", final, 64),
            ("rate", "original_rate", final, 64),
            ("normals", "original_final", final, 64),
            ("anchors", "original_final", final, 512),
        )
        previous = {}
        for stage, study, model, k in stages:
            fits = [
                r for r in rows[study] if r["model"] == model and r["config"]["k"] == k
            ]
            keys = {(r["id"], r["seed"]) for r in fits}
            if keys != expected or len(fits) != len(expected):
                raise ValueError(f"Unmatched files or seeds for {stage} {model}")
            for r in fits:
                item = sources[r["id"]]
                if (
                    r["dataset"] != "thingi10k"
                    or r["split"] != "test"
                    or r["status"] != "complete"
                    or r["steps"] != 1000
                    or r["config"]["data"] != item["settings"]
                    or r["category"] != item["category"]
                    or (
                        stage != "archive"
                        and (
                            r["source_sha256"] != item["sha256"]
                            or r["manifest_sha256"] != item["manifest"]
                        )
                    )
                ):
                    raise ValueError(f"Incompatible archived comparison for {r['key']}")
            cfg = fits[0]["config"]
            label = dict(
                stage=stage,
                study=study,
                model=model,
                k=k,
                lr=cfg["lr"],
                normal_weight=cfg["weights"][3],
            )
            population = []
            for sid, seeds in sorted(group(fits, "id").items()):
                values = {
                    f: mean(r[f] for r in seeds) for f in ("mae", "iou", "rmse", "sign")
                }
                surfaces = [r["chamfer"] for r in seeds if "mesh_failure" not in r]
                if stage == "archive":
                    previous[sid] = values["mae"]
                population.append(
                    dict(
                        **label,
                        file=sid,
                        design=designs[sid],
                        **values,
                        chamfer=mean(surfaces) if surfaces else None,
                        closed=sum(map(surface_success, seeds)),
                        extracted=len(surfaces),
                        delta_mae=values["mae"] - previous[sid],
                    )
                )
            files.extend(population)
            by_design = group(population, "design")
            design_means = [mean(r["mae"] for r in g) for g in by_design.values()]
            mesh_values = [r["chamfer"] for r in population if r["chamfer"] is not None]
            mae = mean(r["mae"] for r in population)
            totals.append(
                dict(
                    **label,
                    files=len(population),
                    designs=len(by_design),
                    fits=len(fits),
                    mae=mae,
                    mae_reduction_pct=100 * (1 - mae / mean(previous.values())),
                    lower_mae_files=sum(r["delta_mae"] < 0 for r in population),
                    design_weighted_mae=mean(design_means),
                    iou=mean(r["iou"] for r in population),
                    chamfer=mean(mesh_values) if mesh_values else None,
                    closed=sum(r["closed"] for r in population),
                    extracted=sum(r["extracted"] for r in population),
                )
            )
    return {"comparison_original": totals, "comparison_files": files}


def independent_tables(rows):
    """Separate the original recipe from the matched 64- and 512-anchor controls."""
    steps = [
        dict(r, model=f"{r['model']}-original") for r in rows["earlier_recipe"]
    ] + center_labels(
        rows["architecture_check"]
        + [r for r in rows["centers"] if r["model"] in ("S3", "L4")]
    )
    return {"comparison_independent": summary(steps, extended=True)}


def main():
    """Format the saved comparisons independently of the primary study ledger."""
    from .report import write_csv

    root = Path("results")
    names = (*ORIGINAL, *INDEPENDENT, "converged_multi", "centers")
    rows = {
        name: json.loads((root / f"{name}.json").read_text())["runs"] for name in names
    }
    designs = json.loads(Path("manifests/thingi10k_confirm.json").read_text())[
        "previous_designs"
    ]
    audit = json.loads((root / "thingi10k_audit.json").read_text())
    tables = original_tables(rows, designs, audit)
    tables.update(independent_tables(rows))
    for name, table in tables.items():
        write_csv(root / f"{name}.csv", table)


if __name__ == "__main__":
    main()
