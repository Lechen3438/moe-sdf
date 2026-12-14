"""Independent NumPy check of frozen scalar fields, including extreme logits."""

import json

import numpy as np
import pytest
import torch

from moe_sdf.attention import FrozenSoftmax, PackedKernel
from moe_sdf.config import config
from moe_sdf.models import make
from moe_sdf.portable import MODELS, predict, rows_for


@pytest.mark.parametrize("model", MODELS)
def test_numpy_matches_field(model):
    torch.manual_seed(21)
    cfg = config("configs/experiments/smoke.yaml")
    p = torch.rand(cfg["k"], 3) - 0.5
    field = make(dict(cfg, model=model), p, torch.nn.functional.normalize(p))
    field.eval().requires_grad_(False)
    if model == "S3":
        field = FrozenSoftmax(field)
    if model in ("L3", "L4"):
        field = PackedKernel(field)
    if model != "B0":
        field.bias.add_(110)
    x = torch.rand(53, 3) * 2 - 1
    expected = field(x).detach().numpy().ravel()
    state = {key: value.numpy() for key, value in field.state_dict().items()}
    with np.errstate(over="raise"):
        actual = predict(state, x.numpy(), chunk=11)
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
    assert predict(state, np.empty((0, 3))).shape == (0,)


def test_bad_probes_are_rejected():
    for bad in (np.zeros((4, 2)), np.full((2, 3), np.nan)):
        with pytest.raises(ValueError, match="finite"):
            predict({}, bad)


def test_repeated_or_incomplete_examples_are_rejected(tmp_path):
    rows = [
        dict(
            id="a",
            model=mid,
            status="complete",
            seed=0,
            split="test",
            config={"k": 512},
        )
        for mid in MODELS
    ]
    file = tmp_path / "runs.json"
    for invalid in [rows[:-1], rows + [rows[-1]]]:
        file.write_text(json.dumps({"runs": invalid}))
        with pytest.raises(ValueError, match="distinct"):
            rows_for("a", file)
