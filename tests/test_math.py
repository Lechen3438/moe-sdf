import numpy as np
import pytest
import torch
import trimesh

from moe_sdf.attention import FrozenField, FrozenSoftmax, PackedKernel, make_omega
from moe_sdf.config import config
from moe_sdf.data import normalize, oracle, surface
from moe_sdf.evaluation import extract
from moe_sdf.models import make
from moe_sdf.sampling import sample, variation
from moe_sdf.training import gradient

torch.set_num_threads(1)


def example(mid="L1", k=7):
    torch.manual_seed(3)
    c = config("configs/experiments/smoke.yaml")
    p = torch.randn(k, 3) * 0.2
    n = torch.nn.functional.normalize(p)
    return make(
        dict(c, model=mid, chunk=3, expert_chunk=2), p, n
    ).double(), torch.randn(5, 3, dtype=torch.double) * 0.2


def test_plane_and_sign():
    m, x = example("B1", 1)
    with torch.no_grad():
        for param in m.residual.parameters():
            param.zero_()
        m.p.zero_()
        m.n.copy_(torch.tensor([[0.0, 0.0, 1.0]]))
    torch.testing.assert_close(m(x), x[:, 2:])
    np.testing.assert_allclose(
        oracle(None, np.array([[0, 0, 0], [1, 0, 0]]), "sphere").ravel(), [-0.9, 0.1]
    )


def test_mesh_scale_orientation():
    pytest.importorskip("igl")
    m, center, scale = normalize(
        trimesh.creation.icosphere(subdivisions=4, radius=2).apply_translation(
            [2.0, 1.0, 4.0]
        )
    )
    np.testing.assert_allclose(center, [2, 1, 4])
    assert scale == pytest.approx(2 / 0.9)
    np.testing.assert_allclose(
        oracle(m, np.array([[0, 0, 0], [1.0, 0, 0]]), "mesh").ravel(),
        [-0.9, 0.1],
        atol=0.002,
    )
    with pytest.raises(ValueError):
        normalize(trimesh.Trimesh(m.vertices, m.faces[1:], process=False))


def test_marching_orientation():
    class Sphere(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.r = torch.nn.Parameter(torch.tensor(0.8))

        def forward(self, x):
            return x.norm(dim=1, keepdim=True) - self.r

    assert extract(Sphere(), 24, 512).is_volume


@pytest.mark.parametrize("mid", ["B1", "D0", "DF"])
def test_formula(mid):
    m, x = example(mid)
    y, aux = m.predict_sdf(x, return_aux=True)
    logits = m.query(x) @ m.keys.T / m.tau
    if m.ell is not None:
        logits = logits - torch.cdist(x, m.p).square() / (2 * m.ell**2)
    weights = logits.softmax(1)
    values = []
    for p, n, e in zip(m.p, m.n, m.embedding):
        context = torch.cat([p, n, e]).expand(len(x), -1)
        values.append(
            m.residual(torch.cat([x, x - p, context], 1)).flatten() + (x - p) @ n
        )
    torch.testing.assert_close(y.flatten(), (torch.stack(values, 1) * weights).sum(1))
    assert (aux["weights"] >= 0).all()
    torch.testing.assert_close(aux["weights"].sum(1), torch.ones_like(y.flatten()))
    m.chunk = m.block = 100
    torch.testing.assert_close(y, m(x))


def test_gate_and_augmented_identity():
    m, x = example("D0")
    q = m.query(x)
    l = m.ell
    direct = q @ m.keys.T / m.tau - torch.cdist(x, m.p).square() / (2 * l * l)
    aug = (
        torch.cat([q / m.tau**0.5, x / l], 1)
        @ torch.cat([m.keys / m.tau**0.5, m.p / l], 1).T
    )
    aug = aug - (x.square().sum(1, keepdim=True) + m.p.square().sum(1)) / (2 * l * l)
    torch.testing.assert_close(direct.exp(), aug.exp(), atol=1e-12, rtol=1e-10)
    with torch.no_grad():
        m.keys.zero_()
    a = m(x, True)[1]["weights"]
    assert (a.gather(1, torch.cdist(x, m.p).argsort(1)).diff(dim=1) <= 0).all()
    m(x).sum().backward()
    assert 0 < abs(m.rho.grad) < float("inf")


@pytest.mark.parametrize("method", ["random", "fps", "geometry"])
def test_sampler(method):
    p = np.zeros((24, 3), dtype=float)
    p[-1, 0] = 1
    n = np.tile([0.0, 0.0, 1.0], (24, 1))
    ids = sample(p, n, 18, method, 4)
    assert len(set(ids)) == 18 and min(ids) >= 0 and max(ids) < 24
    np.testing.assert_array_equal(ids, sample(p, n, 18, method, 4))
    if method != "random":
        assert 23 in ids
    with pytest.raises(ValueError):
        sample(p, n, 25, method, 4)


@pytest.mark.parametrize("mid", ["L0", "L1", "L1O", "L2I", "L2", "L3"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_kernel(mid, dtype):
    m, x = example(mid)
    m = m.to(dtype)
    x = x.to(dtype).requires_grad_()
    a = m(x, path="explicit_kernel")
    b = m(x)
    tol = (1e-9, 1e-7) if dtype == torch.float64 else (1e-5, 1e-4)
    for v, w in [(a, b), (gradient(a, x), gradient(b, x))]:
        torch.testing.assert_close(v, w, atol=tol[0], rtol=tol[1])


@pytest.mark.parametrize("mid", ["L1", "L3"])
def test_gradients_and_cache(tmp_path, mid):
    m, x = example(mid)
    assert torch.autograd.gradcheck(m, (x.requires_grad_(),))
    m(x).sum().backward()
    for p in [m.keys, m.u, m.rho, *m.query.parameters(), *m.basis.parameters()]:
        assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
    with pytest.raises(ValueError):
        m.build_cache()
    m.eval().requires_grad_(False)
    old = m(x).detach()
    m.u.add_(0.2)
    assert not torch.allclose(old, m(x))
    table = m._cache
    m.load_state_dict(m.state_dict())
    m(x)
    assert m._cache is not table
    m.float()
    m(x.float())
    assert m._cache[0].dtype == torch.float32
    out = tmp_path / "export.pt"
    m.export_inference(out)
    hot = torch.load(out, weights_only=False)
    torch.testing.assert_close(hot(x.float()), m(x.float()))
    assert not any(7 in t.shape for t in hot.state_dict().values())
    from torch.utils._python_dispatch import TorchDispatchMode

    class CheckShapes(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            y = func(*args, **(kwargs or {}))
            for t in torch.utils._pytree.tree_leaves(y):
                if torch.is_tensor(t):
                    assert tuple(t.shape) != (5, 7)
            return y

    with CheckShapes():
        z = x.float()
        gradient(hot(z), z)
        fast = PackedKernel(m)
        gradient(fast(z), z)
    with pytest.raises(ValueError):
        example("B1")[0].build_cache()


@pytest.mark.parametrize("mid", ["L0", "L1", "L1O", "L2", "L2I", "L3", "L4"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_packed_kernel_preserves_finite_map(mid, dtype, tmp_path):
    sizes = []
    for k in (7, 19, 29):
        m, x = example(mid, k=k)
        m = m.to(dtype).eval().requires_grad_(False)
        m.tau = 1.25
        x = x.to(dtype).requires_grad_()
        reference = FrozenField(m)
        hot = PackedKernel(m)
        assert hot.fingerprint == reference.fingerprint
        sizes.append(sum(t.nbytes for t in hot.state_dict().values()))
        explicit = m(x, path="explicit_kernel")
        approx = hot(x)
        tol = (1e-9, 1e-7) if dtype == torch.float64 else (1e-5, 1e-4)
        torch.testing.assert_close(explicit, approx, atol=tol[0], rtol=tol[1])
        torch.testing.assert_close(
            gradient(explicit, x), gradient(approx, x), atol=tol[0], rtol=tol[1]
        )
        path = tmp_path / "packed.pt"
        torch.save(hot, path)
        original = approx.detach()
        m.u.add_(1)
        assert hot.fingerprint != PackedKernel(m).fingerprint
        torch.testing.assert_close(torch.load(path, weights_only=False)(x), original)
        torch.testing.assert_close(hot(x), original)
    assert len(set(sizes)) == 1


def test_per_expert_gate_identity_and_export(tmp_path):
    m, x = example("L2", k=9)
    q = m.query(x)
    ell = m.ell
    assert ell.shape == (9,) and not torch.allclose(ell, ell[0].expand_as(ell))
    ref = ell.mean()
    direct = q @ m.keys.T / m.tau - (x[:, None] - m.p).square().sum(-1) / (
        2 * ell.square()
    )
    v_q = torch.cat(
        [
            q / m.tau**0.5,
            x / ref,
            x.square().sum(1, keepdim=True) / ((2.0**0.5) * ref),
        ],
        1,
    )
    inv_ell2 = 1.0 / ell[:, None].square()
    v_k = torch.cat(
        [
            m.keys / m.tau**0.5,
            ref * m.p * inv_ell2,
            (ref / (2.0**0.5)) * (1.0 / ref.square() - inv_ell2),
        ],
        1,
    )
    aug = v_q @ v_k.T - 0.5 * m.p.square().sum(1, keepdim=True).T * inv_ell2.T
    aug_shifted = aug - x.square().sum(1, keepdim=True) / (2 * ref.square())
    torch.testing.assert_close(direct, aug_shifted, atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(
        direct.softmax(1), aug.softmax(1), atol=1e-12, rtol=1e-10
    )

    x_req = x.clone().requires_grad_(True)
    explicit_out = m(x_req, path="explicit_kernel")
    cached_out = m(x_req)
    torch.testing.assert_close(explicit_out, cached_out, atol=1e-9, rtol=1e-7)
    torch.testing.assert_close(
        gradient(explicit_out, x_req),
        gradient(cached_out, x_req),
        atol=1e-9,
        rtol=1e-7,
    )
    assert torch.autograd.gradcheck(m, (x.clone().requires_grad_(),))
    m(x).sum().backward()
    assert torch.isfinite(m.rho.grad).all() and (m.rho.grad.abs() > 0).all()

    m.eval().requires_grad_(False)
    out = tmp_path / "l2_export.pt"
    m.export_inference(out)
    hot = torch.load(out, weights_only=False)
    torch.testing.assert_close(hot(x), m(x), atol=1e-9, rtol=1e-7)
    assert not any(9 in t.shape for t in hot.state_dict().values())


def test_cauchy_gate_and_linear_rejection():
    m, x = example("DC", k=6)
    y, aux = m.predict_sdf(x, return_aux=True)
    assert (aux["weights"] >= 0).all()
    torch.testing.assert_close(aux["weights"].sum(1), torch.ones(len(x), dtype=y.dtype))
    with torch.no_grad():
        m.keys.zero_()
        m.rho.fill_(0.0)
    w = m(x, True)[1]["weights"]
    assert (w.gather(1, torch.cdist(x, m.p).argsort(1)).diff(dim=1) <= 1e-12).all()
    m(x).sum().backward()
    assert torch.isfinite(m.rho.grad).all() and m.rho.grad.norm() > 0

    c = config("configs/experiments/smoke.yaml")
    p = torch.randn(6, 3)
    n = torch.nn.functional.normalize(p)
    with pytest.raises(ValueError):
        make(dict(c, model="L1", gate_kernel="cauchy"), p, n)


def test_orf_block_orthogonality_and_variance():
    dim, rank = 16, 40
    omega = make_omega(rank, dim, seed=11, feature_type="orf").double()
    assert omega.shape == (rank, dim)
    torch.testing.assert_close(
        omega, make_omega(rank, dim, seed=11, feature_type="orf").double()
    )
    for block_start in (0, dim):
        block = omega[block_start : block_start + dim]
        unit = torch.nn.functional.normalize(block, dim=1)
        torch.testing.assert_close(
            unit @ unit.T, torch.eye(dim, dtype=torch.double), atol=1e-6, rtol=1e-6
        )
    gen = torch.Generator().manual_seed(21)
    u = torch.randn(32, dim, generator=gen, dtype=torch.double) * 0.3
    v = torch.randn(32, dim, generator=gen, dtype=torch.double) * 0.3
    p_true = (u @ v.T).softmax(1)
    tv = {"iid": [], "orf": []}
    for kind in ("iid", "orf"):
        for s in range(64):
            w = make_omega(32, dim, seed=100 + s, feature_type=kind).double()
            phi_u = ((u @ w.T) - 0.5 * u.square().sum(1, keepdim=True)).exp()
            phi_v = ((v @ w.T) - 0.5 * v.square().sum(1, keepdim=True)).exp()
            raw = phi_u @ phi_v.T
            p_hat = raw / raw.sum(1, keepdim=True)
            tv[kind].append(float((p_hat - p_true).abs().sum(1).mean() / 2))
    assert np.mean(tv["orf"]) < np.mean(tv["iid"])
    assert np.median(tv["orf"]) < np.median(tv["iid"])


def test_geometry_fps_avoids_alpha_collapse():
    box = trimesh.creation.box([1.6, 1.2, 0.8])
    rng = np.random.default_rng(7)
    p, n = surface(box, "box", 4000, rng)
    scores = variation(p, n)
    assert 0.0 < float((scores > 0).mean()) < 1.0
    ids_fps = sample(p, n, 32, "fps", 0)
    ids_a0 = sample(p, n, 32, "geometry", 0, alpha=0.0, scores=scores)
    ids_a05 = sample(p, n, 32, "geometry", 0, alpha=0.5, scores=scores)
    ids_a2 = sample(p, n, 32, "geometry", 0, alpha=2.0, scores=scores)
    np.testing.assert_array_equal(ids_fps, ids_a0)
    assert not np.array_equal(ids_a0, ids_a05)
    assert not np.array_equal(ids_a05, ids_a2)


def test_winding_number_multi_body_track():
    pytest.importorskip("igl")
    s1 = trimesh.creation.icosphere(subdivisions=3, radius=0.4)
    s2 = trimesh.creation.icosphere(subdivisions=3, radius=0.25).apply_translation(
        [1.1, 0.0, 0.0]
    )
    multi = trimesh.util.concatenate([s1, s2])
    with pytest.raises(ValueError):
        normalize(multi.copy(), strict=True)
    admitted, center, scale = normalize(multi.copy(), strict=False)
    assert admitted.metadata["track"] == "winding_number"
    assert admitted.metadata["sign_backend"] == "fast_winding_number"
    pts = (
        np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.55, 0.0, 0.0]]) - center
    ) / scale
    sdf = oracle(admitted, pts, "multi").ravel()
    assert sdf[0] < -0.1 and sdf[1] < -0.05 and sdf[2] > 0.05


@pytest.mark.parametrize("mid", ["S0", "S1", "S2"])
@pytest.mark.parametrize("tangent", [False, True])
def test_packed_reference_matches_direct_values_and_derivatives(mid, tangent):
    m, x = example(mid)
    m.tau = 0.7
    m.tangent = tangent
    m.eval().requires_grad_(False)
    ref = FrozenSoftmax(m)
    x.requires_grad_()
    a, b = m(x), ref(x)
    torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-8)
    torch.testing.assert_close(gradient(a, x), gradient(b, x), atol=1e-10, rtol=1e-8)
    original = ref(x)
    m.keys.zero_()
    m.u.zero_()
    torch.testing.assert_close(original, ref(x))


@pytest.mark.parametrize("mid", ["L3", "L4"])
def test_landmark_integral_matches_direct_finite_sum(mid):
    # Construct the original, unshifted features independently. No offsets,
    # query-factor cancellation or cached reductions enter the reference.
    m, x = example(mid)
    m.tau = 0.61
    x.requires_grad_()
    w, centers = m.omega[:, :-3], m.omega[:, -3:]
    assert (centers.abs() > 0.9).any()
    inverse_density = (((centers.abs() - 0.9).relu() / 0.1).sum(1)).exp()
    if mid == "L4":
        with torch.no_grad():
            m.centers.mul_(0.85)
        centers = m.centers

    def features(content, position):
        v = content / m.tau**0.5
        return (
            v @ w.T
            - v.square().sum(-1, keepdim=True) / 2
            - (position[:, None] - centers).square().sum(-1) / m.ell.square()
        ).exp()

    query = features(m.query(x), x)
    keys = features(m.keys, m.p)
    pair = (query * inverse_density) @ keys.T
    weights = pair / pair.sum(1, keepdim=True)
    expert = m.basis(x) @ m.u.T + ((x[:, None] - m.p) * m.n).sum(-1)
    ref = (weights * expert).sum(1, keepdim=True)
    actual, aux = m(x, True, "explicit_kernel")
    out, meta = m(x, True)
    torch.testing.assert_close(aux["weights"], weights, atol=1e-10, rtol=1e-8)
    torch.testing.assert_close(actual, ref, atol=1e-10, rtol=1e-8)
    torch.testing.assert_close(out, ref, atol=1e-10, rtol=1e-8)
    assert meta["denominator"].min() >= 1.0
    variables = (x, m.rho, m.u, m.keys)
    if mid == "L4":
        variables += (m.centers,)
    for a, b in zip(
        torch.autograd.grad(ref.sum(), variables),
        torch.autograd.grad(out.sum(), variables),
    ):
        torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-7)


def test_moving_centers_receive_gradients_and_survive_both_exports():
    fixed, x = example("L3")
    learned, _ = example("L4")
    x.requires_grad_()
    torch.testing.assert_close(learned(x), fixed(x), atol=0, rtol=0)
    before = learned.omega.clone()
    learned(x).sum().backward()
    grad = learned.centers.grad
    assert torch.isfinite(grad).all() and grad.norm() > 0
    learned.eval().requires_grad_(False)
    old = FrozenField(learned)
    first = learned(x)
    learned.centers.sub_(0.06 * grad.sign())
    torch.testing.assert_close(learned.omega, before)
    updated = learned(x)
    assert not torch.allclose(updated, first)
    torch.testing.assert_close(old(x), first)
    for snapshot in (FrozenField(learned), PackedKernel(learned)):
        assert snapshot.fingerprint != old.fingerprint
        torch.testing.assert_close(snapshot(x), updated, atol=1e-9, rtol=1e-7)
        torch.testing.assert_close(
            gradient(snapshot(x), x), gradient(learned(x), x), atol=1e-9, rtol=1e-7
        )


def test_landmarks_determinism_fixed_size_and_bandwidth():
    a = make_omega(64, 15, 10, "landmark")
    torch.testing.assert_close(a, make_omega(64, 15, 10, "landmark"))
    assert not torch.equal(a, make_omega(64, 15, 11, "landmark"))
    sizes = []
    for k in (1, 7, 73, 257):
        m, x = example("L3", k)
        m.eval().requires_grad_(False)
        m.rho.fill_(-10)
        hot = FrozenField(m)
        observed = hot(x)
        assert torch.isfinite(observed).all()
        torch.testing.assert_close(observed, m(x, path="explicit_kernel"))
        sizes.append(sum(t.nbytes for t in hot.state_dict().values()))
        m.rho.add_(11.5)
        assert FrozenField(m).fingerprint != hot.fingerprint
        torch.testing.assert_close(hot(x), observed)
    assert len(set(sizes)) == 1
    c = config("configs/experiments/main.yaml")
    with pytest.raises(ValueError, match="shared Gaussian"):
        make(dict(c, model="L3", gate_mode="adaptive"), m.p, m.n)
