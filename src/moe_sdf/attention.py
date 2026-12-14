"""Positive content and spatial features with a fixed-size inference cache."""

import copy
import hashlib
import math

import torch
from torch import Tensor, nn


def make_omega(rank: int, dim: int, seed: int, feature_type: str = "iid") -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    if feature_type == "iid":
        return torch.randn(rank, dim, generator=generator)
    if feature_type == "landmark":
        # The last three columns hold spatial centers, independent of the experts.
        # Each marginal is flat on [-0.9, 0.9], with exponential tails of scale 0.1.
        content = make_omega(rank, dim - 3, seed, "orf")
        unit = torch.quasirandom.SobolEngine(3, scramble=True, seed=seed + 1).draw(
            rank, dtype=torch.float64
        )
        signed = 2 * unit - 1
        tail = ((1 - signed.abs()) / 0.1).clamp_min(1e-15)
        centers = torch.where(
            signed.abs() <= 0.9, signed, signed.sign() * (0.9 - 0.1 * tail.log())
        )
        return torch.cat((content, centers.float()), 1)
    if feature_type != "orf":
        raise ValueError(f"Unsupported feature_type: {feature_type}")
    blocks = []
    needed = (rank + dim - 1) // dim
    for _ in range(needed):
        g = torch.randn(dim, dim, generator=generator, dtype=torch.float64)
        q, r = torch.linalg.qr(g)
        signs = torch.diagonal(r).sign()
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        q = (q * signs).T
        chi_norms = torch.randn(
            dim, dim, generator=generator, dtype=torch.float64
        ).norm(dim=1, keepdim=True)
        blocks.append((chi_norms * q).to(torch.float32))
    return torch.cat(blocks, dim=0)[:rank].contiguous()


def project(v: Tensor, omega: Tensor) -> Tensor:
    return (
        v @ omega.T
        - 0.5 * v.square().sum(-1, keepdim=True)
        - 0.5 * math.log(len(omega))
    )


def projection_rows(model):
    """Resolve optional learned centers for both query evaluation and export."""
    centers = getattr(model, "centers", None)
    if centers is None:
        return model.omega
    return torch.cat((model.omega[:, :-3], centers), dim=1)


def key_terms(model):
    v = model.keys / math.sqrt(model.tau)
    if model.feature_type == "landmark":
        content, initial = model.omega[:, :-3], model.omega[:, -3:]
        centers = getattr(model, "centers", initial)
        # Integrate the product of two spatial Gaussians. Fold the center-only
        # query term and inverse sampling density into the cached key features.
        # Keep the original quadrature weights fixed when adapting the centers.
        log_inverse_density = (initial.abs() - 0.9).clamp_min(0).sum(1) / 0.1
        spatial = (model.p[:, None] - centers).square().sum(-1) + centers.square().sum(
            1
        )
        logits = (
            project(v, content) - spatial / model.ell.square() + log_inverse_density
        )
    elif model.ell is None:
        logits = project(v, model.omega)
    elif not getattr(model, "per_expert_gate", False):
        pos = model.p / model.ell
        logits = project(torch.cat((v, pos), 1), model.omega) - 0.5 * pos.square().sum(
            1, keepdim=True
        )
    else:
        ell = model.ell[:, None]
        ref = model.ell.mean()
        inv_ell2 = 1.0 / ell.square()
        pos_linear = ref * model.p * inv_ell2
        pos_quad = (ref / math.sqrt(2.0)) * (1.0 / ref.square() - inv_ell2)
        logits = (
            project(torch.cat((v, pos_linear, pos_quad), 1), model.omega)
            - 0.5 * model.p.square().sum(1, keepdim=True) * inv_ell2
        )
    offset = logits.amax(0).detach()
    return (logits - offset).exp(), offset


def normalize_query(logits, training):
    maximum = logits.amax(1, keepdim=True)
    # In frozen derivative queries, center the backward pass too. This avoids
    # propagating the common offset through large logits in finite precision.
    # Retain the original stop-gradient convention for second-order training.
    return (logits - (maximum.detach() if training else maximum)).exp()


def query_terms(model, x, offset):
    v = model.query(x) / math.sqrt(model.tau)
    if getattr(model, "feature_type", "iid") == "landmark":
        # Terms shared by every column of a query cancel in the normalized ratio.
        v = torch.cat((v, 2 * x / model.ell.square()), 1)
        logits = v @ projection_rows(model).T + offset
        return normalize_query(logits, model.training)
    if model.ell is not None:
        if not getattr(model, "per_expert_gate", False):
            v = torch.cat((v, x / model.ell), 1)
        else:
            ref = model.ell.mean()
            quad = x.square().sum(1, keepdim=True) / (math.sqrt(2.0) * ref)
            v = torch.cat((v, x / ref, quad), 1)
    logq = project(v, model.omega) + offset
    return normalize_query(logq, model.training)


def expert_values(model):
    normals = model.n * float(model.tangent)
    return torch.cat(
        (
            model.u,
            normals,
            -(normals * model.p).sum(1, keepdim=True),
        ),
        1,
    )


def aggregate(model):
    keys, offset = key_terms(model)
    # Columns are z, U, N and -c.
    values = torch.cat((torch.ones_like(model.p[:, :1]), expert_values(model)), 1)
    return keys.T @ values, offset


def cached(model, x, cache, aux=False):
    table, offset = cache
    sums = query_terms(model, x, offset) @ table
    denominator = sums[:, :1]
    basis = torch.cat((model.basis(x), x, torch.ones_like(x[:, :1])), 1)
    output = (sums[:, 1:] * basis).sum(1, keepdim=True) / denominator.clamp_min(
        model.eps
    )
    return (output, {"denominator": denominator}) if aux else output


def fingerprint(model):
    meta = (
        model.tau,
        model.floor,
        model.tangent,
        model.eps,
        getattr(model, "gate_mode", "shared"),
        getattr(model, "gate_kernel", "gaussian"),
        getattr(model, "feature_type", "iid"),
    )
    h = hashlib.sha256(str(meta).encode())
    for name, value in model.state_dict().items():
        h.update(str((name, value.dtype, value.shape)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class FrozenField(nn.Module):
    """Snapshot for inference and spatial derivatives. All state is independent of K."""

    schema = 1

    def __init__(self, source):
        super().__init__()
        self.query = copy.deepcopy(source.query)
        self.basis = copy.deepcopy(source.basis)
        self.tau, self.eps = source.tau, source.eps
        self.feature_type = source.feature_type
        self.per_expert_gate = bool(getattr(source, "per_expert_gate", False))
        table, offset = source.build_cache()
        ell_snapshot = (
            None
            if source.ell is None
            else (
                source.ell.mean().detach().clone()
                if self.per_expert_gate
                else source.ell.detach().clone()
            )
        )
        for name, v in [
            ("ell", ell_snapshot),
            ("omega", projection_rows(source)),
            ("table", table),
            ("offset", offset),
        ]:
            self.register_buffer(name, None if v is None else v.detach().clone())
        self.fingerprint = fingerprint(source)
        self.requires_grad_(False).eval()

    def forward(self, x: Tensor) -> Tensor:
        return cached(self, x, (self.table, self.offset))


def pack_softmax(source):
    # Expand -||x-p||²/(2 ell²). A shared query norm cancels in softmax.
    features = [source.keys / source.tau]
    bias = None
    if source.ell is not None:
        inv = source.ell.reshape(-1, 1).square().reciprocal()
        features.append(source.p * inv)
        bias = -0.5 * (source.p.square() * inv).sum(1)
        if source.per_expert_gate:
            features.append(-0.5 * inv)
    return torch.cat(features, 1), bias, expert_values(source)


def pack_kernel(source):
    """Normalize feature rows once. Only the rank-R projections survive export."""
    if source.kind != "linear":
        raise ValueError("Expected a fitted linear field")
    table, offset = source.build_cache()
    mass = table[:, 0]
    # Every column has a unit term after centering the key log weights.
    if not (
        torch.isfinite(table).all()
        and torch.isfinite(offset).all()
        and (mass >= 1).all()
    ):
        raise ValueError("Invalid cached feature masses")
    bias = offset + mass.log()
    values = (table[:, 1:] / mass[:, None]).contiguous()
    # Fold the query's content and spatial scales into the projection matrix.
    # Query-only normalizers cancel over feature rows.
    projection = projection_rows(source).clone()
    d = source.keys.size(1)
    projection[:, :d] /= math.sqrt(source.tau)
    if source.ell is not None:
        scale = source.ell.mean()
        if source.feature_type == "landmark":
            projection[:, d:] *= 2 / scale.square()
        else:
            projection[:, d : d + 3] /= scale
            if source.per_expert_gate:
                projection[:, -1] /= math.sqrt(2.0) * scale
    return projection, bias, values


class _PackedProjection(nn.Module):
    """The same query computation for K exact experts or R cached feature rows."""

    def __init__(self, source, factors):
        super().__init__()
        self.query = copy.deepcopy(source.query)
        self.basis = copy.deepcopy(source.basis)
        self.chunk = source.chunk
        self.adaptive = source.per_expert_gate
        self.spatial = source.ell is not None
        keys, bias, values = factors
        self.register_buffer("keys", keys.detach())
        self.register_buffer("bias", bias.detach() if bias is not None else None)
        self.register_buffer("values", values.detach())
        self.requires_grad_(False).eval()

    def _block(self, x):
        features = [self.query(x)]
        if self.spatial:
            features.append(x)
            if self.adaptive:
                features.append(x.square().sum(1, keepdim=True))
        logits = nn.functional.linear(torch.cat(features, 1), self.keys, self.bias)
        coeff = logits.softmax(1) @ self.values
        basis = torch.cat((self.basis(x), x, torch.ones_like(x[:, :1])), 1)
        return (coeff * basis).sum(1, keepdim=True)

    def forward(self, x):
        if len(x) <= self.chunk:
            return self._block(x)
        return torch.cat([self._block(z) for z in x.split(self.chunk)])


class FrozenSoftmax(_PackedProjection):
    """Pack a separable exact reference into two matrix products. State grows with K."""

    def __init__(self, source):
        if source.kind != "separable_softmax" or source.gate_kernel != "gaussian":
            raise ValueError(
                "Expected a separable softmax model with Gaussian or no gating"
            )
        super().__init__(source, pack_softmax(source))


class PackedKernel(_PackedProjection):
    """Evaluate the same finite kernel with softmax over R features, independent of K."""

    schema = 2

    def __init__(self, source):
        super().__init__(source, pack_kernel(source))
        self.fingerprint = fingerprint(source)
