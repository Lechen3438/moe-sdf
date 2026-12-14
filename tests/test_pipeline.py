from pathlib import Path

import pytest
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


@pytest.mark.parametrize("normal", [0.0, 0.01])
def test_interrupted_kernel_fit_replays_draws_and_optimizer(
    tmp_path, monkeypatch, normal
):
    from moe_sdf import training

    c = config("configs/experiments/smoke.yaml")
    c.update(id="sphere", dataset="synthetic", model="L3", seed=11, steps=8, validate=4)
    c["weights"][-1] = normal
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
    if normal:
        torch.testing.assert_close(a["surface_rng"], b["surface_rng"], atol=0, rtol=0)
        base = Path("no_normals")
        fit(dict(c, weights=[1.0, 0.1, 0.0, 0.0]), base)
        reference = torch.load(base / "last.pt", weights_only=True)
        torch.testing.assert_close(a["rng"], reference["rng"], atol=0, rtol=0)
        assert any(
            not torch.equal(v, reference["weights"][k]) for k, v in a["weights"].items()
        )
    for k, v in a["weights"].items():
        torch.testing.assert_close(v, b["weights"][k], atol=0, rtol=0)
    b["manifest"] = "replaced"
    torch.save(b, partial / "last.pt")
    with pytest.raises(ValueError, match="Resume inputs differ"):
        fit(c, partial)


def test_smoke_leaves_published_files_untouched(tmp_path, monkeypatch):
    import json
    import sys

    import yaml

    from moe_sdf.cli import main

    c = config("configs/experiments/smoke.yaml")
    monkeypatch.chdir(tmp_path)
    Path("configs/experiments").mkdir(parents=True)
    Path("configs/default.yaml").write_text(yaml.safe_dump(c))
    Path("configs/experiments/smoke.yaml").write_text("models: [B0]\n")
    protected = [
        Path("results/smoke.json"),
        Path("results/synthetic_audit.json"),
        Path("results/smoke_summary.csv"),
        Path("reports/tables.md"),
    ]
    for path in protected:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"unchanged")
    monkeypatch.setattr(sys, "argv", ["moe-sdf", "smoke", "--device", "cpu"])
    main()
    assert all(p.read_bytes() == b"unchanged" for p in protected)
    rows = json.loads(Path("output/smoke/smoke.json").read_text())["runs"]
    assert len(rows) == 2 and all(r["mae"] < r["constant"] for r in rows)
    assert all((Path(r["output"]) / "best.pt").is_file() for r in rows)
    assert Path("output/smoke/tables.md").is_file()


def test_export_cache_is_standalone_and_preserves_input(tmp_path, monkeypatch):
    import sys

    from moe_sdf.cli import main
    from moe_sdf.data import digest

    c = config("configs/experiments/smoke.yaml")
    c.update(id="sphere", dataset="synthetic", model="L3", seed=8, steps=3, validate=3)
    monkeypatch.chdir(tmp_path)
    prepare("synthetic", None, None, c["data"])
    fit(c, Path("example"))
    path = Path("example/best.pt")
    before = digest(path)
    model, _ = restore(path)
    for packed in (False, True):
        dest = Path("deploy") / f"{packed}.pt"
        args = [
            "moe-sdf",
            "export-cache",
            "--checkpoint",
            str(path),
            "--output",
            str(dest),
        ]
        if packed:
            args.extend(["--packed", "--fp64"])
            model.double()
        monkeypatch.setattr(sys, "argv", args)
        main()
        snapshot = torch.load(dest, weights_only=False)
        x = torch.rand(4, 3, dtype=next(model.parameters()).dtype)
        torch.testing.assert_close(snapshot(x), model(x))
        with pytest.raises(SystemExit):
            main()
    assert digest(path) == before
