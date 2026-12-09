"""Plan, shard, resume and consolidate the experiment matrix."""

import json
import traceback
from pathlib import Path

from .config import config
from .data import save_json
from .evaluation import evaluate
from .training import fit


def jobs(c):
    for dataset in c["datasets"]:
        shapes = (
            [dict(id=s, role="dev", category="analytic") for s in ["sphere", "box"]]
            if dataset == "synthetic"
            else json.loads(Path(f"manifests/{dataset}.json").read_text())["shapes"]
        )
        for shape in shapes:
            sid = shape["id"]
            if shape["role"] != c["role"] or (c["shapes"] and sid not in c["shapes"]):
                continue
            for seed in c["seeds"]:
                for model in c["models"]:
                    base = dict(c, id=sid, model=model, dataset=dataset, seed=seed)
                    key = f"{dataset}-{sid}-{model}-{seed}"
                    yield key, base, shape["category"]
                    for field, values in c["sweep"].get(model, {}).items():
                        for value in values:
                            if value != c[field]:
                                yield (
                                    f"{key}-{field}-{value}",
                                    dict(base, **{field: value}),
                                    shape["category"],
                                )


def run(path, dry=False, shard=0, parts=1, device=None):
    c = config(path)
    if device:
        c["device"] = device
    name = Path(path).stem
    root = Path("results") / name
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
        directory = Path("runs") / name / key
        record = directory / "metrics.json"
        row = dict(
            key=key,
            dataset=cfg["dataset"],
            id=cfg["id"],
            category=category,
            model=cfg["model"],
            seed=cfg["seed"],
            output=str(directory),
            status="pending",
        )
        if record.exists():
            saved = json.loads(record.read_text())
            if saved.get("config") == cfg and saved["status"] == "complete":
                row = saved
            elif dry and saved.get("config") == cfg and saved["status"] == "failed":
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
    if parts == 1 and dry and name != "main":
        save_json(
            root.with_suffix(".plan.json"), dict(blocked=blocked, config=c, runs=plan)
        )
    elif parts == 1:
        save_json(root.with_suffix(".json"), dict(blocked=blocked, config=c, runs=plan))
    return plan
