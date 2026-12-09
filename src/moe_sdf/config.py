"""Compose experiment overrides with validated defaults."""

from pathlib import Path

import yaml


def config(path):
    c = yaml.safe_load(Path("configs/default.yaml").read_text())
    overrides = yaml.safe_load(Path(path).read_text())
    if "extends" in overrides:
        c = config(Path(path).with_name(overrides.pop("extends") + ".yaml"))
    if overrides.keys() - c.keys():
        raise ValueError(f"Unknown options: {overrides.keys() - c.keys()}")
    c.update(overrides)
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
    return c
