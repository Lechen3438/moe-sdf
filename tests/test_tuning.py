"""Controls for development-only selection, matched budgets and sample independence."""

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from moe_sdf.config import config
from moe_sdf.matrix import jobs
from moe_sdf.tuning import (
    ARMS,
    FIELDS,
    RATES,
    design_sensitivity,
    frozen_rates,
    normal_effect,
    tuning_table,
)


def make_grid():
    data = {}
    for arm in ARMS:
        data[arm] = [
            dict(
                model=c["model"],
                id=c["id"],
                seed=c["seed"],
                config=c,
                status="complete",
                split="validation",
                source_sha256=f"input-{c['id']}",
                val_mae=0.5 if c["lr"] != RATES[-1] else 0.8,
                mae=c["lr"],
            )
            for prefix in ("tuning", "rates")
            for _, c, _ in jobs(config(f"configs/experiments/{prefix}_{arm}.yaml"))
        ]
    return data


def test_development_ties_and_metric_isolation():
    data = make_grid()
    assert all(len(v) == 360 for v in data.values())
    tab = tuning_table(data)
    for arm in ARMS:
        assert frozen_rates(tab, arm) == dict.fromkeys(FIELDS, 0.001)
        data[arm].reverse()
        for r in data[arm]:
            r["mae"] *= -1
    assert tuning_table(data) == tab
    for r in data["normal"]:
        if r["model"] == "L3" and r["config"]["lr"] == 0.004:
            r["val_mae"] = 0.1
    chosen = tuning_table(data)
    assert frozen_rates(chosen, "distance")["L3"] == 0.001
    assert frozen_rates(chosen, "normal")["L3"] == 0.004


def test_tuning_rejects_unmatched_seeds_and_test_inputs():
    data = make_grid()
    for change in (
        dict(seed=99),
        dict(split="test"),
        dict(status="failed"),
        dict(val_mae=float("nan")),
        dict(source_sha256="unmatched"),
    ):
        bad = deepcopy(data)
        bad["normal"][2].update(change)
        with pytest.raises(ValueError, match="validation cell"):
            tuning_table(bad)
    with pytest.raises(ValueError, match="Incomplete"):
        tuning_table({**data, "distance": data["distance"][1:]})


def test_development_design_weights_and_omissions():
    data = make_grid()
    labels = json.loads(Path("manifests/thingi10k_confirm.json").read_text())[
        "previous_designs"
    ]
    for runs in data.values():
        for r in runs:
            if r["config"]["lr"] == RATES[0]:
                r["val_mae"] = 0.0 if labels[r["id"]] == "11322" else 0.75
    # File-weighted 0.45 is best; design-weighted 0.5625 is worse than 0.5.
    tab = design_sensitivity(data, labels)
    full = [r for r in tab if r["excluded_design"] is None]
    assert len(tab) == 40 and len(full) == 8
    assert all(r["frozen_lr"] == 0.001 and r["balanced_lr"] == 0.002 for r in full)
    assert all(r["frozen_mae"] == pytest.approx(0.5625) for r in full)
    assert all(r["designs"] == 3 for r in tab if r not in full)


def test_normal_contrast_pairs_same_model_within_seed():
    base = [
        dict(
            dataset="example",
            id="a",
            seed=seed,
            model=m,
            category="one",
            status="complete",
            mae=0.4,
        )
        for m in FIELDS
        for seed in range(3)
    ]
    extra = [dict(x, mae=0.1) for x in base]
    rows = [r for r in normal_effect(base, extra) if r["metric"] == "mae"]
    assert len(rows) == len(FIELDS)
    for r in rows:
        assert r["model"].split("@")[0] == r["reference"].split("@")[0]
        assert r["pairs"] == 3
        assert r["delta"] == pytest.approx(-0.3)


def test_new_designs_and_matched_supervision_schedules():
    original = json.loads(Path("manifests/thingi10k_replication.json").read_text())
    prior = dict(original["previous_designs"])
    prior.update({r["id"]: r["thing_id"] for r in original["shapes"]})
    cohort = json.loads(Path("manifests/thingi10k_normals.json").read_text())
    shapes = cohort["shapes"]
    ids = [r["id"] for r in shapes]
    assert cohort["previous_designs"] == prior and len(prior) == 85
    assert len(ids) == len(set(ids)) == len({r["thing_id"] for r in shapes}) == 30
    assert set(prior).isdisjoint(ids)
    assert set(prior.values()).isdisjoint(r["thing_id"] for r in shapes)
    assert list(Counter(r["category"] for r in shapes).values()) == [6] * 5
    for prefix in ("tuned", "clock"):
        first = [sid for i, sid in enumerate(ids) if i % 6 < 2]
        timed = prefix == "clock"
        expected_ids = first if timed else ids
        pairs = {}
        for arm in ARMS:
            c = config(f"configs/experiments/{prefix}_{arm}.yaml")
            assert c["seeds"] == ([0] if timed else [0, 1, 2])
            assert c["steps"] == (4000 if timed else 1000)
            assert c["seconds"] == (5 if timed else None)
            if timed:
                assert c["lr_schedule"] == "elapsed"
            tasks = list(jobs(c))
            assert len(tasks) == (40 if timed else 360)
            assert {run["id"] for _, run, _ in tasks} == set(expected_ids)
            for key, run, _ in tasks:
                assert run["lr"] == c["model_lrs"][run["model"]]
                assert run["weights"] == [1, 0.1, 0, 0.01 if arm == "normal" else 0]
                pairs.setdefault(key, []).append(
                    {
                        k: v
                        for k, v in run.items()
                        if k not in ("weights", "model_lrs", "lr")
                    }
                )
        assert all(
            len(values) == 2 and values[0] == values[1] for values in pairs.values()
        )


@pytest.mark.parametrize(
    "updates,message",
    [
        (dict(model_lrs={}), "fixed learning rate"),
        (dict(model_lrs={"S1": 0.001, "B0": 0.0}), "fixed learning rate"),
        (dict(model_lrs={"S1": True, "B0": 0.006}), "fixed learning rate"),
        (dict(model_lrs={"S1": float("inf"), "B0": 0.006}), "fixed learning rate"),
        (
            dict(model_lrs={"S1": 0.008, "B0": 0.006}, sweep={"S1": {"lr": [0.01]}}),
            "fixed learning rate",
        ),
        (dict(weights=[0, 0, 0, 0]), "loss weights"),
        (dict(weights=[1, 0.1, 0, -0.1]), "loss weights"),
        (dict(weights=[1, 0.1, 0, float("nan")]), "loss weights"),
        (dict(weights=[1, 0, 0, 0.01], eik_points=0), "positive probe counts"),
    ],
)
def test_invalid_tuning_and_supervision(tmp_path, updates, message):
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(dict(models=["B0", "S1"], **updates)))
    with pytest.raises(ValueError, match=message):
        config(path)
