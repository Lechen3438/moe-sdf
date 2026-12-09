"""Stable IID positive features. The exported module has no expert axis."""

import copy
import hashlib
import math

import torch
from torch import Tensor, nn


def project(v: Tensor, omega: Tensor) -> Tensor:
    return (
        v @ omega.T
        - 0.5 * v.square().sum(-1, keepdim=True)
        - 0.5 * math.log(len(omega))
    )


def key_terms(model):
    v = model.keys / math.sqrt(model.tau)
    if model.ell is None:
        logits = project(v, model.omega)
    else:
        pos = model.p / model.ell
        logits = project(torch.cat((v, pos), 1), model.omega) - 0.5 * pos.square().sum(
            1, keepdim=True
        )
    offset = logits.amax(0).detach()
    return (logits - offset).exp(), offset


def query_terms(model, x, offset):
    v = model.query(x) / math.sqrt(model.tau)
    if model.ell is not None:
        v = torch.cat((v, x / model.ell), 1)
    logq = project(v, model.omega) + offset
    return (logq - logq.amax(1, keepdim=True).detach()).exp()


def aggregate(model):
    keys, offset = key_terms(model)
    normals = model.n * float(model.tangent)
    # Columns are z, U, N and -c.
    values = torch.cat(
        (
            torch.ones_like(normals[:, :1]),
            model.u,
            normals,
            -(normals * model.p).sum(1, keepdim=True),
        ),
        1,
    )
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
    h = hashlib.sha256(str((model.tau, model.floor, model.tangent, model.eps)).encode())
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
        table, offset = source.build_cache()
        for name, v in [
            ("ell", source.ell),
            ("omega", source.omega),
            ("table", table),
            ("offset", offset),
        ]:
            self.register_buffer(name, None if v is None else v.detach().clone())
        self.fingerprint = fingerprint(source)
        self.requires_grad_(False).eval()

    def forward(self, x: Tensor) -> Tensor:
        return cached(self, x, (self.table, self.offset))
