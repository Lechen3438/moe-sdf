"""Derive or verify the two study configurations using development records only."""

import argparse
import json
from pathlib import Path

import yaml

from moe_sdf.report import write_csv
from moe_sdf.tuning import ARMS, FIELDS, frozen_rates, tuning_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Write the selection and experiment files"
    )
    args = parser.parse_args()
    inputs = {
        arm: [
            row
            for prefix in ("tuning", "rates")
            for row in json.loads(Path(f"results/{prefix}_{arm}.json").read_text())[
                "runs"
            ]
        ]
        for arm in ARMS
    }
    table = tuning_table(inputs)
    if args.write:
        write_csv(Path("results/tuning.csv"), table)
    for arm in ARMS:
        entry = dict(
            extends="main",
            datasets=["thingi10k_normals"],
            models=list(FIELDS),
            weights=[1.0, 0.1, 0.0, 0.01 if arm == "normal" else 0.0],
            model_lrs=frozen_rates(table, arm),
        )
        path = Path(f"configs/experiments/tuned_{arm}.yaml")
        if args.write:
            path.write_text(
                "# Learning rates selected on the five development files.\n"
                + yaml.safe_dump(entry, sort_keys=False, default_flow_style=None)
            )
        if entry != yaml.safe_load(path.read_text()):
            raise ValueError(f"Development selection differs from {path}")
        print(arm, entry["model_lrs"])


if __name__ == "__main__":
    main()
