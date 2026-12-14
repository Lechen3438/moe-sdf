"""Regression checks for the independent evaluation cohort and run provenance."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh
import yaml

from moe_sdf.config import config
from moe_sdf.data import audit_signs
from moe_sdf.evaluation import (
    bound_grid,
    box_distance,
    grid_radius,
    mesh_from_grid,
    query_metrics,
    sample_grid,
    score_grid,
)
from moe_sdf.matrix import jobs, run
from moe_sdf.models import make, model_config
from moe_sdf.training import get_data


def test_confirmation_roles_groups_and_subset():
    cohort = json.loads(Path("manifests/thingi10k_confirm.json").read_text())
    previous = json.loads(Path("manifests/thingi10k.json").read_text())
    shapes = cohort["shapes"]
    assert set(cohort["previous_designs"]) == {x["id"] for x in previous["shapes"]}
    assert len(shapes) == len({x["thing_id"] for x in shapes}) == 50
    assert len({x["source_sha256"] for x in shapes}) == 50
    assert not set(cohort["previous_designs"].values()) & {
        x["thing_id"] for x in shapes
    }
    assert all(x["role"] == "main" and x["thing_id"] for x in shapes)
    assert list(Counter(x["category"] for x in shapes).values()) == [10] * 5
    first_two = [x["id"] for i, x in enumerate(shapes) if i % 10 < 2]
    assert config("configs/experiments/subset.yaml")["shapes"] == first_two
    assert len(list(jobs(config("configs/experiments/main.yaml")))) == 1800


def test_replication_excludes_both_previous_cohorts():
    rep = json.loads(Path("manifests/thingi10k_replication.json").read_text())
    main = json.loads(Path("manifests/thingi10k_confirm.json").read_text())
    expected = dict(main["previous_designs"])
    expected.update({r["id"]: r["thing_id"] for r in main["shapes"]})
    assert rep["previous_designs"] == expected
    items = rep["shapes"]
    assert len(items) == len({r["thing_id"] for r in items}) == 20
    assert not set(expected.values()) & {r["thing_id"] for r in items}
    assert list(Counter(r["category"] for r in items).values()) == [4] * 5
    assert len(list(jobs(config("configs/experiments/replication.yaml")))) == 360


def test_center_comparison_is_design_disjoint_and_never_pools_anchor_counts():
    from moe_sdf.diagnostics import grid_jobs
    from moe_sdf.evidence import CENTER_CONTRASTS, center_labels, matched_fits

    earlier = json.loads(Path("manifests/thingi10k_normals.json").read_text())
    prior = dict(earlier["previous_designs"])
    prior.update({r["id"]: r["thing_id"] for r in earlier["shapes"]})
    cohort = json.loads(Path("manifests/thingi10k_centers.json").read_text())
    shapes = cohort["shapes"]
    ids = {r["id"] for r in shapes}
    assert len(prior) == 115 and cohort["previous_designs"] == prior
    assert len(ids) == len({r["thing_id"] for r in shapes}) == len(shapes) == 20
    assert not ids & set(prior)
    assert set(prior.values()).isdisjoint(r["thing_id"] for r in shapes)
    assert list(Counter(r["category"] for r in shapes).values()) == [4] * 5
    c = config("configs/experiments/centers.yaml")
    raw = [
        dict(
            model=cfg["model"],
            config=cfg,
            id=cfg["id"],
            seed=cfg["seed"],
            category=group,
            dataset=cfg["dataset"],
            status="complete",
        )
        for _, cfg, group in jobs(c)
    ]
    assert len(raw) == 420
    rows = center_labels(raw)
    assert Counter(r["model"] for r in rows) == dict.fromkeys(
        ["B0"] + [f"{m}@{k}" for m in ["S3", "L3", "L4"] for k in [64, 512]], 60
    )
    assert len(CENTER_CONTRASTS) == len(set(CENTER_CONTRASTS)) == 15
    for a, b in CENTER_CONTRASTS:
        assert len(list(matched_fits(rows, a, b))) == 60
    for a, b in matched_fits(rows, "L4@512", "L3@512"):
        assert a["config"] == dict(b["config"], model="L4")
    control = config("configs/experiments/clock_centers.yaml")
    assert control["shapes"] == [r["id"] for i, r in enumerate(shapes) if i % 4 < 2]
    assert control["k"] == 512 and len(list(jobs(control))) == 40
    grid = config("configs/experiments/centers_resolution.yaml")
    sources = dict((key, settings) for key, settings, _ in jobs(c))
    planned = list(grid_jobs(grid, "centers_resolution"))
    assert len(planned) == 80
    for key, cfg, _ in planned:
        assert cfg["seed"] == 0 and cfg["resolution"] == 256
        assert cfg["model"] == "B0" or cfg["k"] == 512
        assert sources[key]["k"] == cfg["k"]


def test_logged_settings_and_seed_match():
    c = config("configs/experiments/main.yaml")
    by_model = {}
    for key, cfg, group in jobs(c):
        by_model[cfg["model"]] = cfg
        if len(by_model) == len(c["models"]):
            break
    assert by_model["L1O"]["feature_type"] == "orf"
    assert by_model["L2"]["feature_type"] == "orf"
    assert by_model["L2I"]["feature_type"] == "iid"
    assert by_model["L2I"]["gate_lr_scale"] == 5.0
    assert by_model["L3"]["feature_type"] == "landmark"
    assert by_model["SR"]["sampler"] == "random"
    assert by_model["SF"]["sampler"] == "fps"
    p = torch.randn(c["k"], 3)
    n = torch.nn.functional.normalize(p)
    models = {}
    for mid, cfg in by_model.items():
        assert model_config(cfg) == cfg
        torch.manual_seed(2026)
        models[mid] = make(cfg, p, n)
    for name, param in models["S1"].named_parameters():
        for mid in ("L3", "L1", "L1O", "SR", "SF"):
            torch.testing.assert_close(param, models[mid].get_parameter(name))
    nparam = {mid: sum(t.numel() for t in m.parameters()) for mid, m in models.items()}
    assert abs(nparam["BM"] / nparam["S1"] - 1) < 0.02
    assert nparam["L3"] == nparam["S1"]


def test_followup_only_changes_the_target_factor():
    cfg = config("configs/experiments/controls.yaml")
    assert len(list(jobs(cfg))) == 450
    torch.manual_seed(12)
    p = torch.randn(cfg["k"], 3) / 3
    n = torch.nn.functional.normalize(p)
    x = torch.randn(9, 3)
    fields = {}
    for name in ("S1", "S2", "S3", "SFix", "SNoPlane"):
        torch.manual_seed(42)
        c = model_config(dict(cfg, model=name))
        assert model_config(c) == c
        fields[name] = make(c, p, n)
    a, b, fresh = (fields[m] for m in ("S1", "S2", "S3"))
    assert fresh.ell.shape == b.ell.shape == (cfg["k"],)
    torch.testing.assert_close(fresh.ell, a.ell.expand_as(fresh.ell))
    assert not torch.allclose(b.ell, fresh.ell)
    for key, param in b.named_parameters():
        if key != "rho":
            torch.testing.assert_close(param, fresh.get_parameter(key))
    assert model_config(dict(cfg, model="S3"))["gate_lr_scale"] == 5.0
    assert fresh.rho.requires_grad and not fields["SFix"].rho.requires_grad
    out, extra = a(x, return_aux=True)
    torch.testing.assert_close(fields["SFix"](x), out)
    torch.testing.assert_close(fresh(x), out)
    planes = ((x[:, None] - p) * n).sum(-1)
    diff = (extra["weights"] * planes).sum(-1, keepdim=True)
    torch.testing.assert_close(out - fields["SNoPlane"](x), diff)
    fresh(x).sum().backward()
    assert torch.isfinite(fresh.rho.grad).all() and fresh.rho.grad.std() > 0


def test_disputed_sign_uses_full_winding():
    pytest.importorskip("igl")
    mesh = trimesh.creation.box([1.0, 1.0, 1.0])
    q = np.array([[0.0, 0.0, 0.0], [0.7, 0.0, 0.0], [0.2, 0.1, 0.1]])
    labels = np.array([[0.5], [-0.2], [-0.3]], dtype="f")
    stats = audit_signs(mesh, q, labels)
    assert stats == dict(checked=3, disputed=2, corrected=2)
    np.testing.assert_allclose(labels.ravel(), [-0.5, 0.2, -0.3])


def test_requires_audited_preparation(tmp_path, monkeypatch):
    c = config("configs/experiments/main.yaml")
    c.update(id="311329", dataset="thingi10k_confirm")
    monkeypatch.chdir(tmp_path)
    d = Path("data/processed/thingi10k_confirm")
    d.mkdir(parents=True)
    np.savez(d / "311329.npz", meta=json.dumps(dict(id=c["id"], settings=c["data"])))
    with pytest.raises(ValueError, match="audited signs"):
        get_data(c)


def test_box_bound_distance_error_and_mesh():
    xyz = np.random.default_rng(1).uniform(-1, 1, (3000, 3))
    e = np.full(3, 0.7)
    lower = box_distance(xyz, e)
    truth = np.linalg.norm(xyz, axis=1) - 0.7
    assert (lower <= truth + 1.0e-12).all()
    raw = truth - 0.3
    bounded = np.maximum(raw, lower)
    assert (abs(bounded - truth) <= abs(raw - truth) + 1.0e-12).all()
    for metric in ("sign", "iou"):
        assert (
            query_metrics(bounded, truth, bounded, truth < 0)[metric]
            >= query_metrics(raw, truth, raw, truth < 0)[metric]
        )
    field = np.full((24, 24, 24), -0.8, dtype="f")
    grid = bound_grid(field, e)
    assert (field == np.float32(-0.8)).all()
    points = np.stack(np.meshgrid(*[np.linspace(-1, 1, 24)] * 3, indexing="ij"), -1)
    np.testing.assert_allclose(grid, box_distance(points, e), atol=1e-6)
    mesh = mesh_from_grid(grid)
    assert mesh.is_volume
    np.testing.assert_allclose(mesh.extents, 2 * e, atol=1e-5)


def test_missing_crossing_recorded(tmp_path):
    out = tmp_path / "mesh.ply"
    row = score_grid(np.ones((5, 5, 5)), None, {}, out, 0.0)
    assert "zero crossing" in row["mesh_failure"]
    assert not out.exists()


def test_thin_solid_recovered_on_padded_grid():
    # The closest full-domain plane to z=0 is at |z|=1/63.
    half = np.array([0.8, 0.37, 0.01])
    radius = grid_radius(half)

    class NegativeField(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor([-1.0]))

        def forward(self, x):
            return self.bias.expand(len(x), 1)

    model = NegativeField()
    cube = sample_grid(model, 64, 4096)
    with pytest.raises(ValueError, match="zero crossing"):
        mesh_from_grid(bound_grid(cube, half))
    local = sample_grid(model, 64, 4096, radius)
    mesh = mesh_from_grid(bound_grid(local, half, radius), radius)
    assert mesh.is_volume
    np.testing.assert_allclose(mesh.extents, 2 * half, atol=2.0e-6)
    for invalid in ([0.2, 0.3, 0], [0.1, 0.1], [0.9, 0.4, 1.5]):
        with pytest.raises(ValueError):
            grid_radius(invalid)


def test_dry_run_preserves_public_artifacts(tmp_path, monkeypatch):
    c = config("configs/experiments/smoke.yaml")
    monkeypatch.chdir(tmp_path)
    Path("configs").mkdir()
    Path("configs/default.yaml").write_text(yaml.safe_dump(c))
    path = Path("main.yaml")
    path.write_text("models: [B0]\n")
    Path("results").mkdir()
    result = Path("results/main.json")
    result.write_text("published")
    rows = run(path, dry=True)
    assert result.read_text() == "published"
    assert json.loads(Path("results/main.plan.json").read_text())["runs"] == rows
    record = Path(rows[0]["output"]) / "metrics.json"
    record.parent.mkdir(parents=True)
    record.write_text(
        json.dumps(dict(status="complete", config=dict(c, model="B0", steps=1)))
    )
    with pytest.raises(ValueError, match="Preserving incompatible"):
        run(path)
    assert result.read_text() == "published"
    path.write_text("models: [B0]\nshapes: [missing]\n")
    with pytest.raises(ValueError, match="No jobs"):
        run(path)
    assert result.read_text() == "published"


def test_rotating_time_budget_preserves_exact_pairs():
    c = config("configs/experiments/matched_time.yaml")
    cells = list(jobs(c))
    n = len(c["models"])
    assert len(cells) == n * 10 and n == 8
    assert [cfg["model"] for _, cfg, _ in cells[::n]][:n] == c["models"]
    keys = {key for key, _, _ in cells}
    prior = {
        k
        for name in ("main", "controls")
        for k, _, _ in jobs(config(f"configs/experiments/{name}.yaml"))
    }
    assert len(keys) == len(cells) and keys <= prior
    assert all(cfg["seconds"] == 5 and cfg["seed"] == 0 for _, cfg, _ in cells)
