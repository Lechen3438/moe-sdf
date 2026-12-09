import numpy as np
import pytest
import torch
import trimesh

from moe_sdf.config import config
from moe_sdf.data import normalize, oracle
from moe_sdf.evaluation import extract
from moe_sdf.models import make
from moe_sdf.sampling import sample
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


@pytest.mark.parametrize("mid", ["L0", "L1"])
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


def test_gradients_and_cache(tmp_path):
    m, x = example()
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
    with pytest.raises(ValueError):
        example("B1")[0].build_cache()
