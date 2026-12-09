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
