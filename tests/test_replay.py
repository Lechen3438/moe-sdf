"""Guard the public replay commands before any downloads or optimizer steps."""

from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "study,shape,model,requested,expected",
    [
        ("main", "311329", "L3", None, 64),
        ("controls", "113342", "S3", None, 64),
        ("tuned_normal", "90279", "S3", None, 64),
        ("centers", "1716284", "L4", None, 64),
        ("centers", "1716284", "L4", 512, 512),
        ("row_budget", "1716284", "S3", 128, 128),
        ("original_budget", "37620", "S2", 64, 64),
        ("original_rate", "37620", "S3", 64, 64),
        ("original_final", "37620", "S3", 512, 512),
        ("earlier_recipe", "1716284", "S2", 64, 64),
        ("architecture_check", "1716284", "L2", 512, 512),
    ],
)
def test_replay_selection(monkeypatch, study, shape, model, requested, expected):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from replay_fit import select_job

    key, cfg = select_job(shape, model, 0, study, requested)
    suffix = "-k-512" if expected == 512 else ""
    assert key == f"{cfg['dataset']}-{shape}-{model}-0{suffix}"
    assert cfg["k"] == expected
    assert cfg["id"] == shape and cfg["model"] == model and cfg["seed"] == 0


def test_replay_rejects_an_unavailable_anchor_count(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from replay_fit import select_job

    with pytest.raises(ValueError, match="anchor count"):
        select_job("1716284", "L4", 0, "centers", 128)
