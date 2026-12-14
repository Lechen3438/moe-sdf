"""Statistical aggregation, frozen controls and benchmark accounting."""

import pytest
import torch

from moe_sdf.benchmark import batch_query, crossover
from moe_sdf.config import config
from moe_sdf.diagnostics import compare_features, rounding_audit
from moe_sdf.evidence import (
    as_bounded,
    center_export_tables,
    check_curve,
    contrast,
    deployment_fits,
    deployment_table,
    fitted_summary,
    grid_contrasts,
    learning_summary,
    row_budget_controls,
    scaling_summary,
    selection_tables,
    sensitivity_table,
    summary,
    surface_contrasts,
    validation_selection,
)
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


def test_grid_changes_keep_failed_objects_in_closure_only():
    rows = []
    for sid in ("thin", "thick"):
        info = dict(id=sid, seed=0, category="band", model="S3", resolution=64)
        raw = dict(info, variant="bounded")
        if sid == "thin":
            raw["mesh_failure"] = "no crossing"
        else:
            raw.update(closed=True, chamfer=0.25, f01=0.75, oriented=0.9)
        rows.extend(
            [
                raw,
                dict(
                    info,
                    variant="box_grid",
                    closed=True,
                    chamfer=0.1,
                    f01=0.9,
                    oriented=0.85,
                ),
            ]
        )
    results = {r["metric"]: r for r in grid_contrasts(rows)}
    assert results["closed_rate"]["shapes"] == 2
    assert results["closed_rate"]["delta"] == 0.5
    assert results["chamfer"]["pairs"] == 1
    assert results["chamfer"]["delta"] == pytest.approx(-0.15)
    assert results["f01"]["delta"] == pytest.approx(0.15)
    assert results["oriented"]["delta"] == pytest.approx(-0.05)


def test_center_audit_keeps_each_rank_and_budget_separate():
    names = (
        "field",
        "gradients",
        "reference_vs_double",
        "packed_vs_double",
        "double_field",
        "double_gradient",
    )
    common = dict.fromkeys(names, dict(count=10, misses=1, maximum=0.01, mean=0.002))
    rows = [
        dict(
            common,
            model="L4P",
            id="three",
            k=k,
            rank=128,
            hot_bytes=79168,
            mean_displacement=0.17,
            max_displacement=0.5,
            volume_flips=1,
            mae=k / 100000,
        )
        for k in (64, 512)
    ]
    tabs = center_export_tables(rows)
    counts = tabs["centers_export_summary"]
    assert [r["packed_mae"] for r in counts] == [0.00064, 0.00512]
    assert len(tabs["centers_precision"]) == 2 * len(names)
    assert all(r["count"] == 10 and r["misses"] == 1 for r in tabs["centers_precision"])
    with pytest.raises(ValueError, match="dimensions"):
        center_export_tables(rows + [dict(rows[0], hot_bytes=100)])


def test_high_resolution_pairs_exclude_projection_and_mismatched_samples():
    shared = dict(
        category="test",
        variant="raw",
        samples=100000,
        id="a",
        seed=0,
        resolution=256,
        closed=True,
    )
    left = dict(shared, model="A", chamfer=0.2, f01=0.8, f005=0.7)
    right = dict(shared, model="B", chamfer=0.3, f01=0.9, f005=0.6)
    data = [
        left,
        right,
        dict(left, variant="bounded", chamfer=0.1),
        dict(left, resolution=64, samples=10000, chamfer=0.9),
    ]
    output = {r["metric"]: r for r in surface_contrasts(data, [("A", "B")])}
    assert output["chamfer"]["delta"] == pytest.approx(-0.1)
    assert output["f01"]["wins"] == 0
    assert output["f005"]["wins"] == 1
    assert output["closed_rate"]["ties"] == 1
    with pytest.raises(ValueError, match="samples"):
        surface_contrasts([dict(left, samples=10000), right], [("A", "B")])


def test_validation_selection_cannot_use_test_results():
    rows = [
        dict(row(m, "1", seed, test), train_s=3 + seed, steps=25, val_mae=val)
        for seed, m, val, test in (
            (0, "S2", 0.2, 0.1),
            (0, "S1", 0.2, 0.7),
            (1, "S1", 0.5, 0.3),
            (1, "S2", 0.4, 0.6),
            (2, "S2", 0.0, 0.0),
        )
    ]
    choices = validation_selection(rows)
    assert [r["chosen_model"] for r in choices] == ["S1", "S2"]
    assert [r["mae"] for r in choices] == [0.7, 0.6]
    assert [r["train_s"] for r in choices] == [6, 8]
    assert [r["steps"] for r in choices] == [50, 50]
    reversed_error = validation_selection(
        [dict(r, mae=1 - r["mae"]) for r in rows[::-1]]
    )
    assert [r["chosen_fit"] for r in reversed_error] == [
        r["chosen_fit"] for r in choices
    ]
    separate = [dict(r, dataset="new", mae=r["mae"] * 2) for r in rows]
    tables = selection_tables(rows + separate)
    assert [r["mae"] for r in tables["selection_summary"]] == pytest.approx([0.65, 1.3])
    assert all(r["pairs"] == 2 for r in tables["selection_paired"])
    rows[1]["val_mae"] = float("nan")
    with pytest.raises(ValueError, match="validation"):
        validation_selection(rows)


def test_historical_comparison_matches_seeds_before_averaging():
    from moe_sdf.report import paired

    rows = [
        row("S1", "1", 0, 100.0),
        row("S1", "1", 1, 4.0),
        row("B0", "1", 1, 1.0),
        row("B0", "1", 2, 400.0),
    ]
    assert paired(rows)[0]["delta"] == 3.0


def test_curve_checks_selection_ties_and_thresholds():
    example = dict(
        row("S1", "1", 0, 0.005),
        config=dict(threshold=0.02),
        train_s=2,
        steps=6,
        best_step=3,
        threshold_s=1,
        val_mae=0.02,
    )
    curve = [
        dict(step=3, seconds=1, mae=0.02, loss=0.02, ell=0.2),
        dict(step=6, seconds=2, mae=0.02, loss=0.02, ell=0.21),
    ]
    check_curve(example, curve)
    with pytest.raises(ValueError, match="out-of-order"):
        check_curve(example, curve[::-1])
    with pytest.raises(ValueError, match="Validation record"):
        check_curve(dict(example, best_step=6), curve)
    with pytest.raises(ValueError, match="Validation record"):
        check_curve(dict(example, threshold_s=2), curve)
    history = {
        s: {"runs": {example["key"]: {"curve": curve}}}
        for s in ("main", "matched_time")
    }
    results = learning_summary(
        [example, dict(example, key="unrelated")], [example], history
    )
    assert len(results) == 4 and all(r["fits"] == 1 for r in results)
    with pytest.raises(ValueError, match="Unmatched"):
        learning_summary([], [example], history)


def test_rounding_diagnostics_keep_the_actual_miss():
    a, b = torch.tensor([[8.0e-6]]), torch.tensor([[-8.0e-6]])
    c = torch.zeros_like(a, dtype=torch.double)
    info = rounding_audit((a, b), (c, c))
    assert len(info["fp32_disagreements"]) == 1
    assert info["direct_misses_vs_fp64"] == info["cache_misses_vs_fp64"] == 0
    assert info["fp32_disagreements"][0]["direct"] == float(a[0, 0])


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


def test_log_scaling_reports_constant_cache_and_linear_full_state():
    data = [
        dict(
            model="L3P",
            batch=1024,
            gradient=False,
            k=k,
            hot_bytes=2048,
            full_bytes=k * 80,
            build_s=k * 1e-6,
            median_s=0.001,
        )
        for k in (32, 128, 64, 256)
    ]
    slope = scaling_summary(data)[0]
    assert slope["hot_bytes_slope"] == pytest.approx(0.0)
    assert slope["median_s_ratio"] == 1.0
    assert slope["full_bytes_slope"] == pytest.approx(1.0)
    assert slope["build_s_ratio"] == 8
    with pytest.raises(ValueError, match="Duplicate"):
        scaling_summary(data + [data[0]])


def test_fitted_timing_uses_geometrically_matched_inputs_and_median_of_ratios():
    rows = []
    for sid, cost in enumerate((1, 8, 50)):
        info = dict(
            id=str(sid),
            input_sha256=str(sid),
            batch=1,
            gradient=False,
            hot_bytes=10,
            p95_s=51,
            points_s=0.5,
        )
        rows.append(dict(info, model="S3@512", median_s=cost, build_s=1))
        rows.append(
            dict(info, model="L4P@512", median_s=2 if sid < 2 else 25, build_s=5)
        )
    cache = next(r for r in fitted_summary(rows) if r["model"] == "L4P@512")
    assert cache["paired_speedup"] == 2.0 and cache["faster"] == 2
    assert cache["break_even_batches"] == pytest.approx((4 / 6 + 4 / 25) / 2)
    with pytest.raises(ValueError, match="Duplicate"):
        fitted_summary([*rows, rows[0]])
    rows[1]["input_sha256"] = "other"
    with pytest.raises(ValueError, match="share the same input"):
        fitted_summary(rows)


def test_pareto_uses_the_frozen_field_values_and_only_timed_seeds():
    common = dict(id="a", seed=0, config={"k": 512}, state_bytes=70, iou=0.6)
    reference = dict(common, key="regular", model="B0", mae=0.4)
    learned = dict(common, key="learned", model="L4", mae=0.8)
    fits = [reference, learned, dict(reference, seed=1, mae=0.001)]
    cached = [dict(learned, model="L4P", mae=0.3)]
    timings = [
        dict(model=mid, batch=b, gradient=grad, designs=1, hot_bytes=size, median_s=s)
        for mid, size, s in [("B0", 100, 0.2), ("L4P@512", 80, 0.3)]
        for b, grad in ((1, False), (1024, False), (1024, True))
    ]
    first, second = deployment_table(fits, cached, timings)
    assert first["mae"] == 0.4 and second["mae"] == 0.3
    assert not first["pareto_hot_bytes"] and second["pareto_hot_bytes"]
    assert not first["pareto_full_bytes"] and second["pareto_full_bytes"]
    assert first["pareto_batch_ms"] and second["pareto_batch_ms"]


def test_row_budget_keys_disambiguate_same_model_in_two_studies():
    r = dict(key="mesh-1-S3-0", model="S3", id="1", seed=0, config=dict(k=64))
    exact = dict(r, config=dict(k=128))
    rows = deployment_fits([r], [exact])
    assert len({s["key"] for s in rows}) == 2
    assert {s["source_key"] for s in rows} == {r["key"]}
    c = row_budget_controls([r], [exact])
    assert {x["model"] for x in c} == {"S3@64", "S3@128"}
    template = dict(
        id="1",
        input_sha256="same",
        median_s=0.5,
        p95_s=0.6,
        hot_bytes=100,
        build_s=0,
        batch=1,
        gradient=False,
        points_s=2,
    )
    source = [
        dict(template, model="S3@128"),
        dict(template, model="S3@512", median_s=2.5),
        dict(template, model="L4P@512", median_s=1.0),
    ]
    packed = next(x for x in fitted_summary(source) if x["model"] == "L4P@512")
    assert packed["paired_speedup"] == 2.5 and packed["equal_rows_speedup"] == 0.5


def test_sensitivity_rejects_duplicate_mixed_and_test_cells():
    c = config("configs/experiments/sensitivity.yaml")
    base = [
        dict(
            id="probe",
            seed=s,
            model="S3",
            status="complete",
            split="validation",
            config=c,
            val_mae=0.01,
        )
        for s in (0, 1)
    ]
    extra = [dict(r, config=dict(c, ell=0.08), val_mae=0.012) for r in base]
    table = sensitivity_table(base + extra, c)
    assert table[1]["delta"] == pytest.approx(0.002)
    assert table[1]["wins"] == 0 and table[0]["ties"] == 1
    for broken in (
        extra[:-1],
        extra + [extra[0]],
        [dict(r, split="test") for r in extra],
        [dict(r, config=dict(c, ell=0.08, alpha=0)) for r in extra],
    ):
        with pytest.raises(ValueError):
            sensitivity_table(base + broken, c)
