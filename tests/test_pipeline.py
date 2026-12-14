from pathlib import Path

import torch

from moe_sdf.config import config
from moe_sdf.data import prepare
from moe_sdf.evaluation import evaluate
from moe_sdf.training import fit, restore


def test_train_reload_and_export(tmp_path, monkeypatch):
    c = config("configs/experiments/smoke.yaml")
    c.update(id="sphere", dataset="synthetic", model="B0", seed=0)
    monkeypatch.chdir(tmp_path)
    prepare("synthetic", None, None, c["data"])
    where = Path("runs/sphere")
    first = fit(c, where)
    second = fit(c, where)
    assert first["val_mae"] == second["val_mae"]
    m, _ = restore(where / "best.pt")
    assert m.predict_sdf(torch.zeros(2, 3)).shape == (2, 1)
    metrics = evaluate(where / "best.pt")
    assert metrics["mae"] < metrics["constant"]
    assert metrics["oriented"] > 0.9
    assert (where / "mesh.ply").exists()


def test_interrupted_kernel_fit_replays_draws_and_optimizer(tmp_path, monkeypatch):
    import pytest

    from moe_sdf import training

    c = config("configs/experiments/smoke.yaml")
    c.update(id="sphere", dataset="synthetic", model="L3", seed=11, steps=8, validate=4)
    monkeypatch.chdir(tmp_path)
    prepare("synthetic", None, None, c["data"])
    whole = Path("whole")
    partial = Path("interrupted")
    full = fit(c, whole)
    write = training.save_json

    def interrupt(path, data):
        write(path, data)
        if path.name == "curve.json" and data[-1]["step"] == 4:
            raise InterruptedError("simulated shutdown")

    with monkeypatch.context() as patch:
        patch.setattr(training, "save_json", interrupt)
        with pytest.raises(InterruptedError):
            fit(c, partial)
    resumed = fit(c, partial)
    assert resumed["steps"] == full["steps"] == 8
    assert resumed["val_mae"] == full["val_mae"]
    assert resumed["best_step"] == full["best_step"]
    a, b = [
        torch.load(root / "last.pt", weights_only=True) for root in (whole, partial)
    ]
    assert a["scheduler"] == b["scheduler"]
    torch.testing.assert_close(a["rng"], b["rng"], atol=0, rtol=0)
    for k, v in a["weights"].items():
        torch.testing.assert_close(v, b["weights"][k], atol=0, rtol=0)
    b["manifest"] = "replaced"
    torch.save(b, partial / "last.pt")
    with pytest.raises(ValueError, match="Resume inputs differ"):
        fit(c, partial)
