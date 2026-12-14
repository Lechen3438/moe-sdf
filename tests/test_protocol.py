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
    mesh_from_grid,
    query_metrics,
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
