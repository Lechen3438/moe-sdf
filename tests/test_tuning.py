"""Controls for development-only selection, matched budgets and sample independence."""

from copy import deepcopy

import pytest

from moe_sdf.config import config
from moe_sdf.matrix import jobs
from moe_sdf.tuning import (
    ARMS,
    FIELDS,
    RATES,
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
