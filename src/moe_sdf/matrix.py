"""Plan, shard, resume and consolidate the experiment matrix."""

import json
import traceback
from pathlib import Path

from .config import config
from .data import AUDITED_DATASETS, digest, save_json
from .evaluation import evaluate
from .models import model_config
from .training import fit


def jobs(c):
    for dataset in c["datasets"]:
        shapes = (
            [dict(id=s, role="dev", category="analytic") for s in ["sphere", "box"]]
            if dataset == "synthetic"
            else json.loads(Path(f"manifests/{dataset}.json").read_text())["shapes"]
        )
        order = 0
        for shape in shapes:
            sid = shape["id"]
            if shape["role"] != c["role"] or (c["shapes"] and sid not in c["shapes"]):
                continue
            for seed in c["seeds"]:
                models = c["models"]
                if c.get("lr_schedule") == "elapsed":
                    # Rotate the first model on consecutive objects to spread clock drift.
                    start = order % len(models)
                    models = models[start:] + models[:start]
                    order += 1
                for model in models:
                    base = dict(c, id=sid, model=model, dataset=dataset, seed=seed)
                    key = f"{dataset}-{sid}-{model}-{seed}"
                    yield key, model_config(base), shape["category"]
                    for field, values in c["sweep"].get(model, {}).items():
                        for value in values:
                            if value != c[field]:
                                yield (
                                    f"{key}-{field}-{value}",
                                    model_config(dict(base, **{field: value})),
                                    shape["category"],
                                )


def run(
    path,
    dry=False,
    shard=0,
    parts=1,
    device=None,
    *,
    results_root=Path("results"),
    runs_root=Path("runs"),
):
    c = config(path)
    if device:
        c["device"] = device
    name = Path(path).stem
    root = results_root / name
    manifests = {
        d: digest(Path(f"manifests/{d}.json")) if d != "synthetic" else "analytic-v1"
        for d in c["datasets"]
    }
    blocked = [
        d
        for d in c["datasets"]
        if d != "synthetic"
        and not json.loads(Path(f"manifests/{d}.json").read_text())["shapes"]
    ]
    for dataset in blocked:
        print(dataset, "blocked: no admitted shapes", flush=True)
    plan = []
    objects = {}
    for key, cfg, category in jobs(c):
        index = objects.setdefault((cfg["dataset"], cfg["id"]), len(objects))
        if index % parts != shard:
            continue
        directory = runs_root / name / key
        record = directory / "metrics.json"
        row = dict(
            key=key,
            dataset=cfg["dataset"],
            id=cfg["id"],
            category=category,
            model=cfg["model"],
            seed=cfg["seed"],
            output=directory.as_posix(),
            status="pending",
        )
        if record.exists():
            saved = json.loads(record.read_text())
            # Historical runs predate manifest fingerprints. Confirmation jobs
            # require the recorded fingerprint even if all model options match.
            manifest = manifests[cfg["dataset"]]
            fallback = None if cfg["dataset"] in AUDITED_DATASETS else manifest
            matches = (
                bool(saved.get("config"))
                and model_config(saved["config"]) == cfg
                and saved.get("manifest_sha256", fallback) == manifest
            )
            if not dry and not matches and saved["status"] == "complete":
                raise ValueError(
                    f"Preserving incompatible results at {directory}. Use a new experiment name."
                )
            if matches and saved["status"] == "complete":
                row = saved
            elif dry and matches and saved["status"] == "failed":
                row = saved
        if row["status"] != "complete" and not dry:
            row["config"] = dict(cfg)
            try:
                stats = fit(dict(cfg), directory)
                metrics = evaluate(
                    directory / "best.pt",
                    "validation"
                    if cfg["role"] == "dev" and cfg["dataset"] != "synthetic"
                    else "test",
                    cfg["device"],
                )
                row.update(status="complete", **stats, **metrics)
            except Exception as exc:
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "failure.log").write_text(traceback.format_exc())
                row.update(status="failed", error=str(exc))
            save_json(record, row)
        print(key, row["status"], row.get("error", ""), flush=True)
        plan.append(row)
    if parts == 1:
        if not dry and not plan:
            raise ValueError(
                "No jobs matched the manifest and model filters. Existing results are preserved."
            )
        suffix = ".plan.json" if dry else ".json"
        save_json(root.with_suffix(suffix), dict(blocked=blocked, config=c, runs=plan))
    return plan
