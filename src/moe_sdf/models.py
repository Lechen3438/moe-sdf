"""Coordinate MLP, conditional experts and separable fields."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import FrozenField, aggregate, cached, key_terms, query_terms


def network(inputs: int, width: int, depth: int, out: int):
    layers = []
    for _ in range(depth):
        layers.extend([nn.Linear(inputs, width), nn.Softplus(beta=20)])
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, out))


class Field(nn.Module):
    def predict_sdf(self, x: Tensor, *, return_aux=False):
        return self(x, return_aux=return_aux)


class Regular(Field):
    def __init__(self, c):
        super().__init__()
        self.net = network(3, c["regular_width"], c["regular_depth"], 1)

    def forward(self, x, return_aux=False):
        y = self.net(x)
        return (y, {}) if return_aux else y


class MoE(Field):
    def __init__(self, c, p, n, kind, gate):
        super().__init__()
        if kind not in (
            "conditional_softmax",
            "separable_softmax",
            "linear",
        ) or gate not in ("learned", "fixed", "none"):
            raise ValueError("Unsupported expert or gate configuration")
        self.kind = kind
        self.register_buffer("p", p.detach().clone())
        self.register_buffer("n", n.detach().clone())
        self.tau, self.floor, self.eps = c["tau"], c["floor"], c["eps"]
        self.tangent = c["tangent"]
        self.chunk, self.block = c["chunk"], c["expert_chunk"]
        if self.tau <= 0 or not 0 < self.floor < c["ell"] or not 0 < self.eps < 1:
            raise ValueError("Invalid temperature, distance scale or denominator floor")
        d, w = c["query"], c["width"]
        self.query = network(3, w, 2, d)
        self.keys = nn.Parameter(torch.randn(len(p), d) * 0.05)
        self.rho = (
            None
            if gate == "none"
            else nn.Parameter(
                torch.tensor(math.log(math.expm1(c["ell"] - self.floor))),
                requires_grad=gate == "learned",
            )
        )
        if kind == "conditional_softmax":
            self.embedding = nn.Parameter(torch.randn(len(p), c["embedding"]) * 0.05)
            self.residual = network(12 + c["embedding"], w, 3, 1)
        else:
            self.basis = network(3, w, 3, c["basis"])
            self.u = nn.Parameter(torch.randn(len(p), c["basis"]) * 0.05)
            generator = torch.Generator().manual_seed(c["projection"])
            self.register_buffer(
                "omega",
                torch.randn(c["rank"], d + 3 * (gate != "none"), generator=generator),
            )
        self.invalidate_cache()

    @property
    def ell(self):
        return None if self.rho is None else self.floor + F.softplus(self.rho)

    def invalidate_cache(self):
        self._cache = None
        self._stamp = None

    def stamp(self):
        return (
            self.tau,
            self.floor,
            self.tangent,
            self.eps,
            tuple(
                (id(t), t._version, t.device, t.dtype)
                for t in (*self.parameters(), *self.buffers())
            ),
        )

    def build_cache(self, differentiable=False):
        if self.kind == "conditional_softmax":
            raise ValueError("Conditional residuals cannot be pre-aggregated")
        if differentiable:
            return aggregate(self)
        if self.training or any(t.requires_grad for t in self.parameters()):
            raise ValueError("Freeze with eval().requires_grad_(False) before caching")
        self._cache = aggregate(self)
        self._stamp = self.stamp()
        return self._cache

    def export_inference(self, path):
        torch.save(FrozenField(self), path)

    def explicit(self, x, kernel, aux):
        if kernel:
            keys, offset = key_terms(self)
            raw = query_terms(self, x, offset) @ keys.T
            denom = raw.sum(1, keepdim=True)
            a = raw / denom.clamp_min(self.eps)
        else:
            logits = self.query(x) @ self.keys.T / self.tau
            if self.ell is not None:
                logits = logits - (x[:, None] - self.p).square().sum(-1) / (
                    2 * self.ell.square()
                )
            a = logits.softmax(1)
        total = x.new_zeros((len(x), 1))
        basis = None if self.kind == "conditional_softmax" else self.basis(x)
        for j in range(0, len(self.p), self.block):
            sl = slice(j, j + self.block)
            p, n = self.p[sl], self.n[sl]
            delta = x[:, None] - p
            if basis is None:
                context = torch.cat((p, n, self.embedding[sl]), 1)
                inputs = torch.cat(
                    (
                        x[:, None].expand_as(delta),
                        delta,
                        context.expand(len(x), -1, -1),
                    ),
                    2,
                )
                residual = self.residual(inputs).squeeze(-1)
            else:
                residual = basis @ self.u[sl].T
            if self.tangent:
                residual = residual + (delta * n).sum(-1)
            total = total + (a[:, sl] * residual).sum(1, keepdim=True)
        if aux:
            return total, (
                {"weights": a, "denominator": denom} if kernel else {"weights": a}
            )
        return total

    def forward(self, x: Tensor, return_aux=False, path=None):
        path = path or ("cached_kernel" if self.kind == "linear" else "softmax")
        if path == "cached_kernel":
            if self.training or any(t.requires_grad for t in self.parameters()):
                table = self.build_cache(differentiable=True)
            elif self._cache is None or self._stamp != self.stamp():
                table = self.build_cache()
            else:
                table = self._cache
            return cached(self, x, table, return_aux)
        if path not in ("softmax", "explicit_kernel") or (
            path == "explicit_kernel" and self.kind == "conditional_softmax"
        ):
            raise ValueError("Incompatible attention path")
        chunks = [
            self.explicit(z, path == "explicit_kernel", return_aux)
            for z in x.split(self.chunk)
        ]
        if return_aux:
            return torch.cat([y for y, _ in chunks]), {
                k: torch.cat([a[k] for _, a in chunks]) for k in chunks[0][1]
            }
        return torch.cat(chunks)


def make(c, p=None, n=None):
    name = c["model"]
    if name in ("B0", "BM", "regular"):
        return Regular(c)
    if name not in ("B1", "D0", "DF", "P0", "P1", "S0", "S1", "L0", "L1"):
        raise ValueError("Unknown model ID")
    kind = {"S": "separable_softmax", "L": "linear"}.get(name[0], "conditional_softmax")
    gate = (
        "none"
        if name in ("B1", "S0", "L0")
        else ("fixed" if name == "DF" else "learned")
    )
    return MoE(c, p, n, kind, gate)
