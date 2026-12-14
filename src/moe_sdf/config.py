"""Compose experiment overrides with validated defaults."""

import math
from pathlib import Path

import yaml


def config(path):
    c = yaml.safe_load(Path("configs/default.yaml").read_text())
    overrides = yaml.safe_load(Path(path).read_text())
    if "extends" in overrides:
        c = config(Path(path).with_name(overrides.pop("extends") + ".yaml"))
    unknown = overrides.keys() - c.keys() - {"lr_schedule", "model_lrs", "modulation"}
    if unknown:
        raise ValueError(f"Unknown options: {unknown}")
    c.update(overrides)
    if "model_lrs" in c:
        rates = c["model_lrs"]
        if (
            not isinstance(rates, dict)
            or set(rates) != set(c["models"])
            or any(
                type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0
                for rate in rates.values()
            )
            or any("lr" in axis for axis in c["sweep"].values())
        ):
            raise ValueError("Each model needs one positive fixed learning rate")
    if "modulation" in c and not isinstance(c["modulation"], dict):
        raise ValueError("Expected a mapping of router options for modulation")
    policy = c.get("lr_schedule", "steps")
    if policy not in ("elapsed", "steps"):
        raise ValueError("Select steps or elapsed for lr_schedule")
    if c["seconds"] is not None and c["seconds"] <= 0:
        raise ValueError("The elapsed-time budget must be positive")
    if policy == "elapsed" and c["seconds"] is None:
        raise ValueError("An elapsed schedule requires seconds")
    for key in (
        "k",
        "rank",
        "basis",
        "query",
        "steps",
        "validate",
        "batch",
        "threads",
        "chunk",
        "expert_chunk",
        "resolution",
    ):
        if type(c[key]) != int or c[key] <= 0:
            raise ValueError(f"Invalid {key}")
    if (
        not isinstance(c["weights"], list)
        or len(c["weights"]) != 4
        or any(
            type(w) not in (int, float) or not math.isfinite(w) or w < 0
            for w in c["weights"]
        )
        or not any(c["weights"])
    ):
        raise ValueError(
            "Expected four nonnegative loss weights with at least one active term"
        )
    if any(c["weights"][1:]) and (
        type(c["eik_points"]) is not int or c["eik_points"] < 1
    ):
        raise ValueError("Additional supervision requires positive probe counts")
    if c["gate_mode"] not in ("shared", "per_expert", "adaptive"):
        raise ValueError(f"Invalid gate_mode: {c['gate_mode']}")
    if c["gate_kernel"] not in ("gaussian", "cauchy"):
        raise ValueError(f"Invalid gate_kernel: {c['gate_kernel']}")
    if c["feature_type"] not in ("iid", "orf", "landmark"):
        raise ValueError(f"Invalid feature_type: {c['feature_type']}")
    if c["match_model"] not in ("D0", "S1") or type(c["box_bound"]) is not bool:
        raise ValueError("Invalid baseline match or bounding-box flag")
    if (
        c["gate_power"] <= 0
        or c["ell_knn_scale"] <= 0
        or c["gate_lr_scale"] <= 0
        or c["eta_min"] < 0
    ):
        raise ValueError("Invalid gate or learning-rate hyperparameter")
    return c
