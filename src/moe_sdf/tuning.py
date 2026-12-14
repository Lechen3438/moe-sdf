"""Select one learning rate per architecture and supervision protocol on validation."""

import math
from statistics import mean

from .evidence import comparisons, group, sample_stats

ARMS = ("distance", "normal")
FIELDS = ("B0", "S1", "S3", "L3")
RATES = (0.001, 0.002, 0.004, 0.006, 0.008, 0.016)
TUNED_CONTRASTS = (
    ("S3", "B0"),
    ("S1", "B0"),
    ("L3", "B0"),
    ("S3", "S1"),
    ("L3", "S1"),
    ("L3", "S3"),
)


def tuning_table(arms: dict[str, list[dict]]) -> list[dict]:
    """Use only validation records. Every cell must have the same 15 trials."""
    output = []
    expected = None
    for arm in ARMS:
        trials = arms[arm]
        if len(trials) != len(FIELDS) * len(RATES) * 15:
            raise ValueError(f"Incomplete development grid for {arm}")
        by_model = group(trials, "model")
        for mid in FIELDS:
            scores = []
            for lr in RATES:
                fits = [r for r in by_model.get(mid, []) if r["config"]["lr"] == lr]
                files = group(fits, "id")
                units = {(r["id"], r["seed"], r["source_sha256"]) for r in fits}
                if expected is None:
                    expected = units
                if (
                    len(files) != 5
                    or len(fits) != 15
                    or any(
                        {r["seed"] for r in cell} != {0, 1, 2}
                        for cell in files.values()
                    )
                    or units != expected
                    or any(
                        r["status"] != "complete"
                        or r["split"] != "validation"
                        or r["config"]["role"] != "dev"
                        or r["config"]["weights"]
                        != [1, 0.1, 0, (0.01 if arm == "normal" else 0)]
                        or not math.isfinite(r["val_mae"])
                        or r["val_mae"] < 0
                        for r in fits
                    )
                ):
                    raise ValueError(f"Invalid validation cell for {arm}, {mid}, {lr}")
                mean, sd = sample_stats(fits, "val_mae")
                scores.append(
                    dict(
                        arm=arm,
                        model=mid,
                        lr=lr,
                        files=len(files),
                        fits=len(fits),
                        mesh_failed=sum("mesh_failure" in f for f in fits),
                        val_mae=mean,
                        val_mae_sd=sd,
                    )
                )
            best = min(scores, key=lambda r: (r["val_mae"], r["lr"]))
            output.extend(dict(r, selected=r is best) for r in scores)
    return output


def frozen_rates(table: list[dict], arm: str) -> dict[str, float]:
    return {r["model"]: r["lr"] for r in table if r["arm"] == arm and r["selected"]}


def design_sensitivity(arms, file_design):
    """Reweight duplicate development files. Never change the frozen settings."""
    table = tuning_table(arms)
    output = []
    for arm in ARMS:
        selected = frozen_rates(table, arm)
        for mid, records in group(arms[arm], "model").items():
            values = {}
            for lr in RATES:
                runs = [r for r in records if r["config"]["lr"] == lr]
                files = group(runs, "id")
                designs = {}
                for sid, seeds in files.items():
                    designs.setdefault(file_design[sid], []).append(
                        mean(r["val_mae"] for r in seeds)
                    )
                values[lr] = {k: mean(v) for k, v in designs.items()}
            keys = sorted(values[RATES[0]])
            if len(keys) < 2:
                raise ValueError("Need at least two development designs")
            for excluded in [None, *keys]:
                scores = {
                    lr: mean(v for key, v in by_design.items() if key != excluded)
                    for lr, by_design in values.items()
                }
                best = min(RATES, key=lambda lr: (scores[lr], lr))
                output.append(
                    dict(
                        arm=arm,
                        model=mid,
                        excluded_design=excluded,
                        designs=len(keys) - int(excluded is not None),
                        frozen_lr=selected[mid],
                        balanced_lr=best,
                        frozen_mae=scores[selected[mid]],
                        best_mae=scores[best],
                    )
                )
    return output


def normal_effect(distance, normal):
    """Within-architecture change when adding normals and retuning on development."""
    runs = [
        dict(r, model=f"{r['model']}@{arm}")
        for arm, rows in zip(ARMS, (distance, normal), strict=True)
        for r in rows
    ]
    contrasts = [(f"{m}@normal", f"{m}@distance") for m in FIELDS]
    return comparisons(runs, contrasts, projected=False)
