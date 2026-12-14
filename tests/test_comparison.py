"""Version comparisons must match files and seeds and keep the budgets distinct."""

import pytest

from moe_sdf.comparison import FAMILIES, ORIGINAL, original_tables
from moe_sdf.config import config
from moe_sdf.matrix import jobs


def original_example():
    designs = {"1": "a", "2": "a", "3": "b"}
    audit = [
        dict(id=s, role="main", settings={}, category="band", manifest="v", sha256=s)
        for s in designs
    ]
    rows = {n: [] for n in ("converged_multi", *ORIGINAL)}
    for old, new in FAMILIES:
        for name, model, k, factor in [
            ("converged_multi", old, 64, 1.0),
            ("original_budget", old, 64, 1.0),
            ("original_budget", new, 64, 0.9),
            ("original_rate", new, 64, 0.8),
            ("original_final", new, 64, 0.7),
            ("original_final", new, 512, 0.5),
        ]:
            for sid in designs:
                for seed in range(3):
                    rows[name].append(
                        dict(
                            key=f"{name}-{model}-{k}-{sid}-{seed}",
                            dataset="thingi10k",
                            id=sid,
                            seed=seed,
                            model=model,
                            split="test",
                            steps=1000,
                            status="complete",
                            category="band",
                            manifest_sha256="v",
                            source_sha256=sid,
                            config=dict(data={}, k=k, lr=0.001, weights=[1, 0.1, 0, 0]),
                            mae=(int(sid) + seed) * factor,
                            sign=1,
                            iou=0.8,
                            rmse=1,
                            chamfer=0.1,
                            closed=True,
                        )
                    )
    return rows, designs, audit


def test_file_and_design_means_are_distinct():
    rows, designs, audit = original_example()
    rows["original_final"].reverse()
    output = original_tables(rows, designs, audit)
    first, *_, last = output["comparison_original"]
    assert first["mae"] == 3.0 and first["design_weighted_mae"] == 3.25
    assert last["mae"] == 1.5 and last["mae_reduction_pct"] == 50
    assert last["lower_mae_files"] == 3
    assert len(output["comparison_files"]) == 36


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 1),
        ("source_sha256", "different"),
        ("split", "validation"),
        ("steps", 500),
    ],
)
def test_inconsistent_pairs_are_rejected(field, value):
    rows, designs, audit = original_example()
    rows["original_budget"][0][field] = value
    with pytest.raises(ValueError, match="Incompatible|Unmatched"):
        original_tables(rows, designs, audit)


def test_architecture_rate_normals_and_anchor_budgets():
    def study(name):
        return [c for _, c, _ in jobs(config(f"configs/experiments/{name}.yaml"))]

    budget, rate, final = map(study, ORIGINAL)
    assert (len(budget), len(rate), len(final)) == (120, 60, 120)
    assert all(c["lr"] == 0.001 and c["k"] == 64 for c in budget)
    assert all(c["lr"] == 0.008 and c["k"] == 64 for c in rate)
    assert all(c["weights"] == [1, 0.1, 0, 0] for c in budget + rate)
    assert all(c["lr"] == 0.008 and c["weights"] == [1, 0.1, 0, 0.01] for c in final)
    assert {c["k"] for c in final} == {64, 512}
    for c in budget + rate + final:
        assert c["steps"] == 1000 and c["batch"] == 512 and not c["box_bound"]
