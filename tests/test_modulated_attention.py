"""A-REQ verification for the distance-modulated router (TST-01 to TST-11)."""

import json
import math
from pathlib import Path

import pytest
import torch

from moe_sdf.config import config
from moe_sdf.data import prepare
from moe_sdf.evaluation import evaluate
from moe_sdf.models import MODULATED, MoE, make, model_config
from moe_sdf.modulation import MODES, ModulatedAttention, summarize
from moe_sdf.training import fit, restore

B, K, D, TAU = 8, 16, 8, 1.0


def fixture(batch=B, count=K, dtype=torch.float32):
    g = torch.Generator().manual_seed(0)
    direction = torch.nn.functional.normalize(
        torch.randn(count, 3, generator=g, dtype=dtype), dim=1
    )
    radius = torch.rand(count, 1, generator=g, dtype=dtype) ** (1 / 3)
    p = 0.8 * radius * direction
    n = torch.nn.functional.normalize(
        torch.randn(count, 3, generator=g, dtype=dtype), dim=1
    )
    x = torch.rand(batch, 3, generator=g, dtype=dtype) * 2 - 1
    q = torch.randn(batch, D, generator=g, dtype=dtype)
    keys = torch.randn(count, D, generator=g, dtype=dtype)
    return p, n, x, q, keys


def router(mode="iso", count=K, dtype=torch.float32, **options):
    p, n, x, q, keys = fixture(count=count, dtype=dtype)
    module = ModulatedAttention(D, mode, **options)
    module.set_experts(p, n)
    return module, x, q, keys


def randomize(module, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.add_(
                0.5 * torch.randn(parameter.shape, generator=g, dtype=parameter.dtype)
            )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("mask", [{}, {"truncate_radius": 1.0}, {"topk": 4}])
def test_weights_are_normalized(mode, mask):
    """TST-01 / FR-01: rows sum to one and stay finite and nonnegative."""
    module, x, q, keys = router(mode, **mask)
    weights = module(x, q, keys, TAU)
    assert weights.shape == (B, K)
    assert torch.isfinite(weights).all() and (weights >= 0).all()
    torch.testing.assert_close(weights.sum(1), torch.ones(B), atol=1e-6, rtol=0)


def test_none_and_wide_gate_reduce_to_softmax():
    """TST-02 / FR-02: no gate, or a very wide one, recovers content softmax."""
    module, x, q, keys = router("none")
    reference = (q @ keys.T / TAU).softmax(1)
    torch.testing.assert_close(module(x, q, keys, TAU), reference, atol=1e-6, rtol=0)
    wide, *_ = router("iso", dtype=torch.float64)
    with torch.no_grad():
        wide.rho.fill_(20000.0)
    _, _, x, q, keys = fixture(dtype=torch.float64)
    torch.testing.assert_close(
        wide(x, q, keys, TAU), (q @ keys.T / TAU).softmax(1), atol=1e-6, rtol=0
    )


@pytest.mark.parametrize(
    "mode,options",
    [
        ("none", {}),
        ("iso", {}),
        ("iso", {"ell_max": 4.0}),
        ("iso_per_expert", {}),
        ("aniso", {}),
        ("aniso", {"per_expert": True}),
    ],
)
@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-5), (torch.float64, 1e-10)])
def test_augmented_inner_product_matches_gate(mode, options, dtype, atol):
    """TST-03 / FR-08: the augmented query and keys reproduce the gated softmax."""
    module, x, q, keys = router(mode, dtype=dtype, **options)
    randomize(module)
    q_tilde = module.augment_query(x, q, TAU)
    k_tilde, log_c = module.augment_keys(keys, TAU)
    width = {"none": D, "iso": D + 3, "iso_per_expert": D + 4, "aniso": D + 12}[mode]
    assert q_tilde.shape == (B, width) and k_tilde.shape == (K, width)
    torch.testing.assert_close(
        (q_tilde @ k_tilde.T + log_c).softmax(1),
        module.logits(x, q, keys, TAU).softmax(1),
        atol=atol,
        rtol=0,
    )


def test_masks_do_not_enter_augmented_tensors():
    """FR-07: masks act on logits only."""
    plain, x, q, keys = router("iso")
    masked, *_ = router("iso", topk=4)
    torch.testing.assert_close(
        masked.augment_query(x, q, TAU), plain.augment_query(x, q, TAU)
    )
    for a, b in zip(masked.augment_keys(keys, TAU), plain.augment_keys(keys, TAU)):
        torch.testing.assert_close(a, b)


def test_zero_query_is_gaussian_blend():
    """TST-04 / FR-02: a zero query gives IMLS weights."""
    module, x, q, keys = router("iso")
    ell = module.length_scales()["ell"]
    d2 = (x[:, None] - module.p).square().sum(-1)
    torch.testing.assert_close(
        module(x, torch.zeros_like(q), keys, TAU),
        (-d2 / (2 * ell.square())).softmax(1),
        atol=1e-5,
        rtol=0,
    )


@pytest.mark.parametrize(
    "mode,options",
    [
        ("iso", {}),
        ("iso_per_expert", {}),
        ("aniso", {}),
        ("aniso", {"per_expert": True}),
        ("mono_mlp", {}),
    ],
)
def test_penalty_is_monotone_and_zero_at_anchor(mode, options):
    """TST-05 / FR-03: phi is nondecreasing in distance and vanishes at the anchor."""
    module, *_ = router(mode, dtype=torch.float64, **options)
    randomize(module)
    direction = torch.nn.functional.normalize(
        torch.tensor([[0.3, -0.5, 0.8]], dtype=torch.float64), dim=1
    )
    steps = torch.linspace(0, 2, 50, dtype=torch.float64)[:, None]
    for j in range(K):
        phi = module.phi(module.p[j] + steps * direction)[:, j]
        assert phi[0].abs() <= 1e-7
        assert (phi.diff() >= -1e-12).all()


def test_masks():
    """TST-06 / FR-07: masked weights are exactly zero and the nearest expert stays."""
    for options in ({"truncate_radius": 1.0}, {"topk": 4}):
        module, x, q, keys = router("iso", **options)
        weights = module(x, q, keys, TAU)
        d2 = (x[:, None] - module.p).square().sum(-1)
        nearest = d2.argmin(1)
        assert (weights[torch.arange(B), nearest] > 0).all()
        assert ((weights > 0).sum(1) >= 1).all()
        if "topk" in options:
            assert ((weights > 0).sum(1) == 4).all()
            kept = d2.topk(4, largest=False).indices
            assert (weights.gather(1, kept) > 0).all()
        else:
            outside = d2.sqrt() > 1.0 * module.r_k
            outside[torch.arange(B), nearest] = False
            assert outside.any()
            assert (weights[outside] == 0).all()
            assert (weights[~outside] > 0).all()
    with pytest.raises(ValueError, match="truncate_radius.*topk"):
        ModulatedAttention(D, truncate_radius=1.0, topk=4)


@pytest.mark.parametrize("mode", ["iso", "aniso"])
def test_gradients(mode):
    """TST-07 / NFR-05 / FR-04: exact input gradients and finite scale gradients."""
    p, n, x, q, keys = fixture(batch=3, count=5, dtype=torch.float64)
    module = ModulatedAttention(D, mode)
    module.set_experts(p, n)
    g = torch.Generator().manual_seed(3)
    v = torch.randn(3, 5, generator=g, dtype=torch.float64)
    x = x.requires_grad_()
    assert torch.autograd.gradcheck(lambda z: (module(z, q, keys, TAU) * v).sum(), x)
    (module(x, q, keys, TAU) * v).sum().backward()
    for parameter in module.parameters():
        assert torch.isfinite(parameter.grad).all() and (parameter.grad != 0).all()


def widen_normal_scale(module):
    with torch.no_grad():
        target = math.sqrt(10) * module.length_scales()["ell_t"] - module.ell_min_abs
        module.rho_n.copy_(target + torch.log(-torch.expm1(-target)))
    scales = module.length_scales()
    torch.testing.assert_close(scales["ell_n"], math.sqrt(10) * scales["ell_t"])


def test_anisotropic_gate_reaches_further_along_the_normal():
    """TST-08 / FR-02: with a wider normal scale, normal offsets keep more weight."""
    module, *_ = router("aniso", dtype=torch.float64)
    widen_normal_scale(module)
    for j in range(K):
        normal = module.n[j]
        tangent = torch.linalg.cross(
            normal, torch.eye(3, dtype=torch.float64)[normal.abs().argmin()]
        )
        tangent = tangent / tangent.norm()
        along = module.phi((module.p[j] + module.r_k * normal)[None])[0, j]
        across = module.phi((module.p[j] + module.r_k * tangent)[None])[0, j]
        torch.testing.assert_close(across, 10 * along)
    # Both probes are equally far from the second anchor and tangential to it,
    # so only the first anchor's penalty differs between them.
    p = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.6, 0.0]], dtype=torch.float64)
    n = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    pair = ModulatedAttention(D, "aniso")
    pair.set_experts(p, n)
    widen_normal_scale(pair)
    zero, keys = (
        torch.zeros(1, D, dtype=torch.float64),
        torch.zeros(2, D, dtype=torch.float64),
    )
    step = pair.r_k
    along = pair(torch.stack([p[0] + step * n[0]]), zero, keys, TAU)[0, 0]
    across = pair(
        torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64) * step, zero, keys, TAU
    )[0, 0]
    assert along > across


def test_invalid_inputs():
    """TST-09 / IF-02 / IF-03: invalid options and calls raise the documented errors."""
    p, n, x, q, keys = fixture()
    with pytest.raises(ValueError, match="mode"):
        ModulatedAttention(D, "gaussian")
    with pytest.raises(ValueError, match="ell_max"):
        ModulatedAttention(D, ell_min=0.5, ell_max=0.2)
    with pytest.raises(ValueError, match="ell_min"):
        ModulatedAttention(D, ell_min=0.0)
    with pytest.raises(ValueError, match="topk"):
        ModulatedAttention(D, topk=0)
    with pytest.raises(ValueError, match="mono_hidden"):
        ModulatedAttention(D, "mono_mlp", mono_hidden=0)
    module = ModulatedAttention(D)
    with pytest.raises(RuntimeError, match="set_experts"):
        module(x, q, keys, TAU)
    with pytest.raises(ValueError, match="unit length"):
        module.set_experts(p, 2 * n)
    module.set_experts(p, n)
    with pytest.raises(ValueError, match="tau"):
        module(x, q, keys, 0.0)
    with pytest.raises(ValueError, match="width"):
        module(x, q[:, :-1], keys[:, :-1], TAU)
    with pytest.raises(ValueError, match="outside its bounds"):
        ModulatedAttention(D, ell_init=0.05).set_experts(p, n)
    mono, *_ = router("mono_mlp")
    with pytest.raises(NotImplementedError):
        mono.augment_query(x, q, TAU)
    with pytest.raises(NotImplementedError):
        mono.augment_keys(keys, TAU)


@pytest.mark.parametrize(
    "mode,options",
    [
        ("iso", {"truncate_radius": 2.0}),
        ("iso", {"ell_max": 4.0}),
        ("iso_per_expert", {}),
        ("aniso", {"per_expert": True}),
        ("mono_mlp", {}),
    ],
)
def test_state_round_trip(mode, options):
    """TST-10 / IF-04: a new instance loads and routes without set_experts."""
    module, x, q, keys = router(mode, **options)
    randomize(module)
    clone = ModulatedAttention(D, mode, **options)
    clone.load_state_dict(module.state_dict())
    assert torch.equal(clone(x, q, keys, TAU), module(x, q, keys, TAU))
    names = {name for name, _ in module.named_parameters()}
    expected = {
        "iso": {"rho"},
        "iso_per_expert": {"rho"},
        "aniso": {"rho_t", "rho_n"},
        "mono_mlp": {"mono.w1", "mono.b1", "mono.w2"},
    }[mode]
    assert names == expected


def test_reset_experts_keeps_learned_scales():
    """IF-04: a second set_experts call replaces buffers but not learned scales."""
    module, *_ = router("iso")
    randomize(module)
    saved = module.rho.clone()
    module.set_experts(module.p * 0.5, module.n)
    assert torch.equal(module.rho, saved)
    module.set_experts(module.p, module.n, reinit=True)
    torch.testing.assert_close(module.length_scales()["ell"], module.r_k)


def test_fixed_scale_and_initial_values():
    """FR-04 / FR-05 / FR-06: frozen scales and spacing-relative initialization."""
    fixed, *_ = router("iso", learn_ell=False)
    assert not fixed.rho.requires_grad
    module, *_ = router("iso", ell_init=1.5)
    torch.testing.assert_close(module.length_scales()["ell"], 1.5 * module.r_k)
    each, *_ = router("iso_per_expert")
    torch.testing.assert_close(
        each.length_scales()["ell"], each.r_j.clamp(0.5 * each.r_k, 2 * each.r_k)
    )
    distances = torch.cdist(each.p, each.p).fill_diagonal_(float("inf"))
    torch.testing.assert_close(each.r_j, distances.amin(1))
    torch.testing.assert_close(each.r_k, each.r_j.median())
    mono, *_ = router("mono_mlp")
    rise = mono.phi(mono.p[:1] + mono.r_k * torch.tensor([[1.0, 0.0, 0.0]]))[0, 0]
    torch.testing.assert_close(rise, torch.tensor(0.5), atol=1e-4, rtol=0)


def test_single_query_and_single_expert():
    """TST-11: B = 1 and K = 1 run, and one expert receives all weight."""
    module, x, q, keys = router("iso")
    assert module(x[:1], q[:1], keys, TAU).shape == (1, K)
    for mode in MODES:
        single, x, q, keys = router(mode, count=1)
        assert single.r_k == 1 and single.r_j.tolist() == [1.0]
        assert torch.equal(single(x, q, keys, TAU), torch.ones(B, 1))


def test_diagnostics_and_summary():
    """FR-09 / EXP-02: every field is present with the documented shape."""
    module, x, q, keys = router("aniso", count=32)
    diag = module.diagnostics(x, q, keys, TAU)
    for name in ("entropy", "n_eff", "far_leakage") + tuple(
        f"locality_at_{k}" for k in (1, 4, 16)
    ):
        assert diag[name].shape == (B,)
    assert diag["utilization"].shape == (32,)
    torch.testing.assert_close(diag["n_eff"], diag["entropy"].exp())
    assert (diag["locality_at_1"] <= diag["locality_at_4"] + 1e-6).all()
    assert (diag["locality_at_4"] <= diag["locality_at_16"] + 1e-6).all()
    weights = module(x, q, keys, TAU)
    d2 = (x[:, None] - module.p).square().sum(-1)
    torch.testing.assert_close(
        diag["locality_at_1"], weights[torch.arange(B), d2.argmin(1)]
    )
    far = (weights * (d2.sqrt() > 3 * module.r_k)).sum(1)
    torch.testing.assert_close(diag["far_leakage"], far, atol=1e-6, rtol=0)
    summary = summarize(diag)
    for name in (
        "entropy_mean",
        "entropy_p50",
        "entropy_p90",
        "n_eff_mean",
        "locality_at_16_p10",
        "far_leakage_p90",
        "utilization_gini",
        "dead_experts",
        "ell_t_over_rk",
        "ell_n_over_rk",
        "ell_n_over_ell_t",
        "phi_mean",
    ):
        assert name in summary
    json.dumps(summary, allow_nan=False)
    each, x, q, keys = router("iso_per_expert")
    summary = summarize(each.diagnostics(x, q, keys, TAU))
    assert summary["ell_over_rk_min"] <= summary["ell_over_rk_mean"]
    uniform = summarize({"utilization": torch.full((10,), 0.1)})
    assert abs(uniform["utilization_gini"]) < 1e-12 and uniform["dead_experts"] == 0
    peaked = summarize({"utilization": torch.tensor([0.0, 0.0, 0.0, 1.0])})
    assert peaked["utilization_gini"] == pytest.approx(0.75)
    assert peaked["dead_experts"] == 3


def test_presets_resolve_and_leave_other_models_unchanged():
    """CFG-02: all five preset files load, and existing variants are unaffected."""
    c = config("configs/experiments/smoke.yaml")
    for name in ("iso", "iso_fixed", "isope", "aniso", "iso_topk16"):
        assert Path(f"configs/attention/modulated_{name}.yaml").exists()
    resolved = {m: model_config(dict(c, model=m)) for m in MODULATED}
    assert resolved["MI"]["modulation"] == {"mode": "iso"}
    assert resolved["MAP"]["modulation"] == {"mode": "aniso", "per_expert": True}
    assert resolved["MK"]["modulation"] == {"mode": "iso", "topk": 16}
    assert resolved["I0"]["planes_only"] and not resolved["MI"]["planes_only"]
    assert all(r["sampler"] == "random" for r in resolved.values())
    again = model_config(resolved["MAP"])
    assert again == resolved["MAP"]
    override = model_config(dict(c, model="MI", modulation={"ell_init": 2.0}))
    assert override["modulation"] == {"mode": "iso", "ell_init": 2.0}
    for name in ("B0", "D0", "D1", "S3", "L4"):
        plain = model_config(dict(c, model=name))
        assert "modulation" not in plain and "planes_only" not in plain
        assert "modulation" not in model_config(
            dict(c, model=name, modulation={"ell_init": 2.0})
        )


def test_router_models_match_their_formula():
    """FR-01: the field is the routed sum of residuals and tangent planes."""
    c = config("configs/experiments/smoke.yaml")
    p, n, x, *_ = fixture(count=c["k"])
    for name in MODULATED:
        torch.manual_seed(0)
        model = make(dict(c, model=name), p, n).eval()
        value, aux = model(x, return_aux=True)
        weights = aux["weights"]
        torch.testing.assert_close(weights.sum(1), torch.ones(B), atol=1e-6, rtol=0)
        plane = ((x[:, None] - p) * n).sum(-1)
        if name == "I0":
            d2 = (x[:, None] - p).square().sum(-1)
            ell = model.router.length_scales()["ell"]
            expected = ((-d2 / (2 * ell.square())).softmax(1) * plane).sum(1)
            torch.testing.assert_close(value[:, 0], expected, atol=1e-5, rtol=0)
        assert model.ell is None and model.rho is None
    with pytest.raises(ValueError, match="Pluggable routers"):
        MoE(dict(c, modulation={"mode": "iso"}), p, n, "separable_softmax", "none")


@pytest.mark.parametrize("name", ["MA", "MK", "I0"])
def test_router_fit_reloads_and_writes_diagnostics(tmp_path, monkeypatch, name):
    """EXP-03: a fitted router model restores exactly and records diagnostics."""
    c = config("configs/experiments/smoke.yaml")
    c.update(id="sphere", dataset="synthetic", model=name, seed=0, steps=8, validate=4)
    c = model_config(c)
    monkeypatch.chdir(tmp_path)
    prepare("synthetic", None, None, c["data"])
    where = Path("runs") / name
    stats = fit(c, where)
    assert math.isfinite(stats["val_mae"])
    model, saved = restore(where / "best.pt")
    assert saved["modulation"]["mode"] in MODES
    state = torch.load(where / "best.pt", weights_only=True)["weights"]
    for key, value in model.state_dict().items():
        assert torch.equal(value, state[key])
    metrics = evaluate(where / "best.pt")
    diagnostics = json.loads((where / "diagnostics.json").read_text())
    assert diagnostics == metrics["routing"]["diagnostics"]
    assert "locality_at_4_mean" in diagnostics and "utilization_gini" in diagnostics
    if name == "MA":
        assert "ell_n_over_ell_t" in diagnostics
    if name == "MK":
        assert diagnostics["n_eff_mean"] <= c["k"]
    if name == "I0":
        first = torch.load(where / "last.pt", weights_only=True)["curve"]
        assert first[0]["mae"] == first[-1]["mae"]


@pytest.mark.parametrize("name,count", [("MI", 1), ("MAP", 2), ("MF", 0), ("MM", 0)])
def test_scale_learning_rate_group(tmp_path, monkeypatch, name, count):
    """CON-03: a scale learning-rate multiplier applies only when configured."""
    c = config("configs/experiments/smoke.yaml")
    c.update(id="sphere", dataset="synthetic", model=name, seed=0, steps=2, validate=2)
    c = model_config(dict(c, gate_lr_scale=5.0))
    monkeypatch.chdir(tmp_path)
    prepare("synthetic", None, None, c["data"])
    fit(c, Path("fast"))
    groups = torch.load("fast/last.pt", weights_only=True)["optimizer"]["param_groups"]
    if count:
        assert [len(g["params"]) for g in groups][1] == count
        assert groups[1]["initial_lr"] == 5 * groups[0]["initial_lr"]
    else:
        assert len(groups) == 1
    fit(dict(c, gate_lr_scale=1.0), Path("base"))
    base = torch.load("base/last.pt", weights_only=True)["optimizer"]["param_groups"]
    assert len(base) == 1
