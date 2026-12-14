"""Statistical aggregation, frozen controls and benchmark accounting."""

import pytest
import torch
from moe_sdf.diagnostics import compare_features
from moe_sdf.evidence import as_bounded, contrast, summary

from moe_sdf.benchmark import batch_query, crossover
from moe_sdf.config import config
from moe_sdf.models import make
from moe_sdf.training import elapsed_update


def row(model, sid, seed, mae, status="complete"):
    return dict(
        key=f"{sid}-{model}-{seed}",
        dataset="example",
        id=sid,
        seed=seed,
        model=model,
        category="band",
        split="test",
        status=status,
        mae=mae,
    )


def test_intersect_seeds_then_macro_average():
    rows = [
        row("A", "1", 0, 1.0),
        row("A", "1", 1, 3.0),
        row("A", "1", 2, 500.0),
        row("B", "1", 0, 3.0),
        row("B", "1", 1, 5.0),
        row("B", "1", 2, 0.0, "failed"),
        row("A", "2", 0, 2.0),
        row("B", "2", 0, 1.0),
        row("B", "2", 1, 100.0),
        row("B", "3", 0, 300.0),
    ]
    pair = contrast(rows, "A", "B")
    assert pair["pairs"] == 3 and pair["shapes"] == 2
    assert (pair["wins"], pair["ties"], pair["losses"]) == (1, 0, 1)
    assert pair["delta"] == pytest.approx(-0.5)
    assert pair["median_delta"] == pytest.approx(-0.5)
    assert (pair["leave_one_out_min"], pair["leave_one_out_max"]) == (-2.0, 1.0)
    assert pair == contrast(rows[::-1], "A", "B")
    with pytest.raises(ValueError, match="Non-unique"):
        contrast(rows + [rows[0]], "A", "B")
    rows[3]["split"] = "validation"
    with pytest.raises(ValueError, match="Incompatible"):
        contrast(rows, "A", "B")


def test_projection_does_not_borrow_raw_mesh_metrics():
    r = dict(
        row("A", "1", 0, 0.1),
        chamfer=0.1,
        closed=True,
        bounded=dict(mae=0.09, mesh_failure="no crossing"),
    )
    adjusted = as_bounded(r)
    assert "chamfer" not in adjusted and "closed" not in adjusted
    table = summary([adjusted], extended=True)[0]
    assert (
        table["mesh_failed"] == 1
        and table["closed_rate"] == 0
        and table["chamfer"] is None
    )
    assert contrast([r], "A", "A", "mae", "effect")["delta"] == pytest.approx(-0.01)
    assert contrast([r], "A", "A", "chamfer", "effect") is None
    assert contrast([r], "A", "A", "closed_rate", "effect")["delta"] == -1


def test_elapsed_scheduler_honors_groups():
    a, b = torch.nn.Parameter(torch.rand(1)), torch.nn.Parameter(torch.rand(1))
    opt = torch.optim.Adam([{"params": [a], "lr": 0.001}, {"params": [b], "lr": 0.005}])
    torch.optim.lr_scheduler.CosineAnnealingLR(opt, 100)
    c = config("configs/experiments/matched_time.yaml")
    for t, fraction in ((0, 1.0), (2.5, 0.5), (5.0, 0.0), (5.1, 0.0)):
        elapsed_update(opt, c, t)
        assert [g["lr"] for g in opt.param_groups] == pytest.approx(
            [0.0001 + 0.0009 * fraction, 0.0001 + 0.0049 * fraction]
        )


def test_feature_study_restores_field_and_matches_gradients():
    c = config("configs/experiments/smoke.yaml")
    torch.manual_seed(55)
    p = torch.randn(9, 3) * 0.3
    model = (
        make(dict(c, model="S1"), p, torch.nn.functional.normalize(p))
        .eval()
        .requires_grad_(False)
        .double()
    )
    x = torch.rand(12, 3, dtype=torch.double, requires_grad=True)
    saved = model.omega.clone()
    rows = compare_features(model, x, ["orf", "landmark"], [16, 32], [1, 2])
    assert model.feature_type == "iid"
    torch.testing.assert_close(saved, model.omega)
    assert len(rows) == 8 and all(
        r["cache_max"] < 1e-9 and r["cache_grad_max"] < 1e-9 for r in rows
    )
    assert all(
        r["den_min"] >= 1.0 and r["invalid"] == 0 and r["clamped"] == 0 for r in rows
    )


def test_chunked_gradient_and_crossover():
    x = torch.randn((11, 3), requires_grad=True)
    fn = lambda z: z.square().sum(1, keepdim=True)
    torch.testing.assert_close(batch_query(fn, x, True, 4), 2 * x)
    torch.testing.assert_close(batch_query(fn, x, False, 4), fn(x))
    assert (
        crossover(dict(build_s=6.0, median_s=1.0), dict(build_s=2.0, median_s=3.0))
        == 2.0
    )
    assert (
        crossover(dict(build_s=1.0, median_s=2.0), dict(build_s=2.0, median_s=1.0))
        is None
    )
