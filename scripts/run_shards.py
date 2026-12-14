"""Run independent CPU shards and collect results without duplicating fits."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from moe_sdf.comparison import INDEPENDENT, ORIGINAL


def run(name, workers, parts=None):
    parts = workers if parts is None else parts
    if workers < 1 or parts < 1:
        raise ValueError("Workers and parts must be positive")
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    base = [sys.executable, "-m", "moe_sdf.cli"]
    if name in ("resolution", "box-grid", "normal-resolution", "centers-resolution"):
        base += [name]
    else:
        base += ["run-matrix", "--config", f"configs/experiments/{name}.yaml"]
    logs = Path("output") / "shards" / name
    logs.mkdir(parents=True, exist_ok=True)

    def launch(shard):
        args = (
            base
            if shard == "collect"
            else base + ["--parts", str(parts), "--shard", str(shard)]
        )
        logfile = logs / f"{shard}.log"
        with logfile.open("w") as out:
            result = subprocess.run(args, stdout=out, stderr=subprocess.STDOUT, env=env)
        print(
            name,
            shard,
            "completed" if result.returncode == 0 else "failed",
            logfile,
            flush=True,
        )
        return result.returncode

    if parts > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            codes = list(pool.map(launch, range(parts)))
        if any(codes):
            raise SystemExit(
                f"One or more shards failed. Inspect {logs} and resume with the same command."
            )
    if launch("collect"):
        raise SystemExit(f"Collection failed. Inspect {logs}/collect.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "name",
        choices=[
            "main",
            "controls",
            "replication",
            "kernel_dev",
            "dev_scale",
            "subset",
            "higher_k",
            "rank_budget",
            "tuning_distance",
            "tuning_normal",
            "rates_distance",
            "rates_normal",
            "tuned_distance",
            "tuned_normal",
            "centers_dev",
            "centers",
            "sensitivity",
            "row_budget",
            "modulation_dev",
            "modulation_rate",
            "modulation_eval",
            "modulation_eval_rate",
            *ORIGINAL,
            *INDEPENDENT,
            "resolution",
            "normal-resolution",
            "centers-resolution",
            "box-grid",
        ],
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--parts", type=int)
    args = parser.parse_args()
    run(args.name, args.workers, args.parts)


if __name__ == "__main__":
    main()
