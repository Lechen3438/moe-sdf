"""Verify published source counts offline and optionally rehash local Git objects."""

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path


def git_digest(revision: str) -> str:
    """Hash the same sorted top-level package files used by training.fit."""
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Expected a full Git object ID")
    root = "src/moe_sdf"
    names = subprocess.check_output(
        ["git", "ls-tree", "--name-only", revision + ":" + root]
    )
    modules = sorted(
        line for line in names.decode().splitlines() if line.endswith(".py")
    )
    if not modules:
        raise ValueError(f"No source files under {root} at {revision}")
    result = hashlib.sha256()
    for name in modules:
        result.update(
            subprocess.check_output(["git", "show", f"{revision}:{root}/{name}"])
        )
    return result.hexdigest()


def verify(history: dict, versions: dict, with_git: bool = False) -> int:
    """Match each study and source digest to its exact number of training fits."""
    counts = Counter(
        (name, run["source"])
        for name, block in history.items()
        for run in block["runs"].values()
    )
    records = versions["records"]
    recorded = {
        (name, digest): n
        for digest, item in records.items()
        for name, n in item["studies"].items()
    }
    if dict(counts) != recorded:
        raise ValueError("Fit counts or source hashes differ from the archived study")
    replay = versions["development_replay"]
    replay_digest = replay["run_source_sha256"]
    for digest, item in records.items():
        revision = item["revision"]
        if revision is None:
            # The earliest development runs precede the first source snapshot.
            n = replay["checkpoint_runs"]
            differences = replay["maximum_absolute_difference"]
            if (
                item["studies"] != {"kernel_dev": n}
                or replay["source"] != "kernel_dev"
                or n != replay["matched_steps"]
                or n != replay["identical_selected_state_dicts"]
                or len(differences) != 12
                or any(gap != 0 for gap in differences.values())
                or not records[replay_digest]["revision"]
            ):
                raise ValueError("Incomplete evidence for the development rerun")
            print(f"Development replay recorded for {n} pre-snapshot fits")
        elif not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError(f"Invalid revision for {digest}")
        elif with_git and git_digest(revision) != digest:
            raise ValueError(f"Source digest mismatch at {revision}")
    return sum(counts.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--git", action="store_true", help="Requires a clone with full history"
    )
    args = parser.parse_args()
    root = Path("results")
    count = verify(
        json.loads((root / "training_history.json").read_text()),
        json.loads((root / "source_versions.json").read_text()),
        args.git,
    )
    print(f"{count} recorded fits matched their source ledger")
    if args.git:
        print("All referenced Git source snapshots verified")
