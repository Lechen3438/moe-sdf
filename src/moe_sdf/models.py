"""Coordinate MLP, conditional experts and separable fields."""

import math
from pathlib import Path

import torch
import yaml
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import (
    FrozenField,
    aggregate,
    cached,
    key_terms,
    make_omega,
    query_terms,
)
from .modulation import ModulatedAttention

# Routers from configs/attention, in units of the median anchor spacing r_K.
# Values are a preset file and options applied on top of it.
MODULATED = {
    "MI": ("modulated_iso", {}),
    "MF": ("modulated_iso_fixed", {}),
    "MP": ("modulated_isope", {}),
    "MA": ("modulated_aniso", {}),
    "MAP": ("modulated_aniso", {"per_expert": True}),
    "MM": ("modulated_iso", {"mode": "mono_mlp"}),
    "MK": ("modulated_iso_topk16", {}),
    # Zero-training reference: fixed Gaussian blend of tangent planes (IMLS).
    "I0": ("modulated_iso_fixed", {}),
}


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
        self.gate_mode = c.get("gate_mode", "shared")
        self.gate_kernel = c.get("gate_kernel", "gaussian")
        self.gate_power = float(c.get("gate_power", 1.0))
        self.feature_type = c.get("feature_type", "iid")
        modulation = c.get("modulation")
        # The planes-only reference drops the content score and the residual.
        self.planes_only = bool(c.get("planes_only", False))
        if modulation is not None and (kind != "conditional_softmax" or gate != "none"):
            raise ValueError(
                "Pluggable routers support exact conditional experts without "
                "a second built-in gate"
            )
        if self.planes_only and modulation is None:
            raise ValueError("The planes-only reference requires a distance router")
        if (
            self.tau <= 0
            or not 0 < self.floor < c["ell"]
            or not 0 < self.eps < 1
            or self.gate_mode not in ("shared", "per_expert", "adaptive")
            or self.gate_kernel not in ("gaussian", "cauchy")
            or self.gate_power <= 0
        ):
            raise ValueError("Invalid temperature, distance scale or denominator floor")
        if kind == "linear" and gate != "none" and self.gate_kernel != "gaussian":
            raise ValueError("Linear attention cache requires a Gaussian distance gate")
        self.per_expert_gate = gate != "none" and self.gate_mode in (
            "per_expert",
            "adaptive",
        )
        if self.feature_type == "landmark" and (
            kind == "conditional_softmax"
            or gate == "none"
            or self.per_expert_gate
            or self.gate_kernel != "gaussian"
        ):
            raise ValueError("Spatial landmarks require one shared Gaussian bandwidth")
        d, w = c["query"], c["width"]
        self.query = network(3, w, 2, d)
        self.keys = nn.Parameter(torch.randn(len(p), d) * 0.05)
        self.router = None
        if modulation is not None:
            self.router = ModulatedAttention(d, **modulation)
            self.router.set_experts(self.p, self.n)
        if gate == "none":
            self.rho = None
        elif self.gate_mode == "shared":
            self.rho = nn.Parameter(
                torch.tensor(math.log(math.expm1(c["ell"] - self.floor))),
                requires_grad=gate == "learned",
            )
        elif self.gate_mode == "per_expert" or len(p) <= 1:
            init_val = math.log(math.expm1(c["ell"] - self.floor))
            self.rho = nn.Parameter(
                torch.full((len(p),), init_val, dtype=self.p.dtype),
                requires_grad=gate == "learned",
            )
        else:
            with torch.no_grad():
                dists = torch.cdist(self.p.double(), self.p.double())
                dists.fill_diagonal_(float("inf"))
                k_nn = min(3, len(self.p) - 1)
                nn_dist = dists.topk(k_nn, largest=False).values.mean(dim=1)
                low = max(0.08, float(self.floor) + 1e-3, 2.0 * float(self.floor))
                init_ell = (float(c.get("ell_knn_scale", 1.0)) * nn_dist).clamp(
                    min=low, max=0.8
                )
                delta = (init_ell - self.floor).clamp_min(1e-6)
                rho_init = torch.where(
                    delta > 20.0, delta, torch.log(torch.expm1(delta))
                )
            self.rho = nn.Parameter(
                rho_init.to(self.p.dtype),
                requires_grad=gate == "learned",
            )
        if kind == "conditional_softmax":
            self.embedding = nn.Parameter(torch.randn(len(p), c["embedding"]) * 0.05)
            self.residual = network(12 + c["embedding"], w, 3, 1)
        else:
            self.basis = network(3, w, 3, c["basis"])
            self.u = nn.Parameter(torch.randn(len(p), c["basis"]) * 0.05)
            spatial_dim = 0 if gate == "none" else (4 if self.per_expert_gate else 3)
            self.register_buffer(
                "omega",
                make_omega(
                    c["rank"], d + spatial_dim, c["projection"], self.feature_type
                ),
            )
            if c.get("model") == "L4":
                # Learn only the positions, with exactly the same starting field as L3.
                self.centers = nn.Parameter(self.omega[:, -3:].clone().contiguous())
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
            self.gate_mode,
            self.gate_kernel,
            self.gate_power,
            self.feature_type,
            self.per_expert_gate,
            tuple(
                (id(t), t._version, t.device, t.dtype)
                for t in (*self.parameters(), *self.buffers())
            ),
        )

    def build_cache(self, differentiable=False):
        if self.kind == "conditional_softmax":
            raise ValueError("Conditional residuals cannot be pre-aggregated")
        if self.ell is not None and self.gate_kernel != "gaussian":
            raise ValueError("Non-Gaussian distance gates cannot be pre-aggregated")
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
            if self.ell is not None and self.gate_kernel != "gaussian":
                raise ValueError("Kernel path requires a Gaussian distance gate")
            keys, offset = key_terms(self)
            raw = query_terms(self, x, offset) @ keys.T
            denom = raw.sum(1, keepdim=True)
            a = raw / denom.clamp_min(self.eps)
        elif self.router is not None:
            q = self.query(x)
            a = self.router(x, q * 0 if self.planes_only else q, self.keys, self.tau)
        else:
            logits = self.query(x) @ self.keys.T / self.tau
            if self.ell is not None:
                dist_sq = (x[:, None] - self.p).square().sum(-1)
                if self.gate_kernel == "gaussian":
                    logits = logits - dist_sq / (2 * self.ell.square())
                else:
                    beta = self.gate_power
                    logits = logits - beta * torch.log1p(
                        dist_sq / (2 * beta * self.ell.square())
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
                if self.planes_only:
                    residual = residual * 0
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


def model_config(c):
    """Resolve named model variants before logging, training or restoring them."""
    cfg = dict(c)
    name = cfg["model"]
    if "model_lrs" in cfg:
        cfg["lr"] = cfg["model_lrs"][name]
    cfg.setdefault("match_model", "D0")
    cfg.setdefault("box_bound", False)
    if name == "BM":
        # Count the actual reference architecture, without consuming training RNG.
        with torch.random.fork_rng(devices=[]):
            p = torch.zeros(cfg["k"], 3)
            reference = make(dict(cfg, model=cfg.get("match_model", "D0")), p, p)
            target = sum(t.numel() for t in reference.parameters())
        depth = cfg["regular_depth"]
        cfg["regular_width"] = min(
            range(4, 1025),
            key=lambda w: abs(5 * w + 1 + (depth - 1) * w * (w + 1) - target),
        )
    if name in MODULATED:
        # Read the preset once. Resolved settings restore from any directory.
        if "planes_only" not in cfg:
            preset, extra = MODULATED[name]
            options = yaml.safe_load(
                Path("configs/attention", preset + ".yaml").read_text()
            )
            cfg["modulation"] = {**options, **extra, **(cfg.get("modulation") or {})}
            cfg["planes_only"] = name == "I0"
    else:
        # Router options in a mixed experiment apply to the router models only.
        cfg.pop("modulation", None)
        cfg.pop("planes_only", None)
    if name in ("B1", "D0", "D1", "DC", "DF", "SR", *MODULATED):
        cfg["sampler"] = "random"
    elif name in ("P0", "SF"):
        cfg["sampler"] = "fps"
    elif name == "P1":
        cfg["sampler"] = "geometry"
    if name == "SNoPlane":
        cfg["tangent"] = False
    if name == "S3":
        # Same independent scales and optimizer as S2, initialized equally.
        cfg["gate_mode"] = "per_expert"
    if name in ("D1", "DC", "S2", "S3", "L2", "L2I"):
        if cfg.get("gate_mode", "shared") == "shared":
            cfg["gate_mode"] = "adaptive"
        if cfg.get("gate_lr_scale", 1.0) == 1.0:
            cfg["gate_lr_scale"] = 5.0
    if name == "DC":
        cfg["gate_kernel"] = "cauchy"
    if name in ("L2", "L1O"):
        cfg["feature_type"] = "orf"
    if name == "L2I":
        cfg["feature_type"] = "iid"
    if name in ("L3", "L4"):
        cfg["feature_type"] = "landmark"
    return cfg


def make(c, p=None, n=None):
    name = c["model"]
    if name in ("B0", "BM", "regular"):
        return Regular(c)
    valid = (
        "B1",
        "D0",
        "D1",
        "DC",
        "DF",
        "P0",
        "P1",
        "S0",
        "S1",
        "S2",
        "S3",
        "SFix",
        "SNoPlane",
        "SR",
        "SF",
        "L0",
        "L1",
        "L2",
        "L1O",
        "L2I",
        "L3",
        "L4",
        *MODULATED,
    )
    if name not in valid:
        raise ValueError(f"Unknown model ID: {name}")
    cfg = model_config(c)
    kind = {"S": "separable_softmax", "L": "linear"}.get(name[0], "conditional_softmax")
    gate = (
        "none"
        if name in ("B1", "S0", "L0", *MODULATED)
        else ("fixed" if name in ("DF", "SFix") else "learned")
    )
    return MoE(cfg, p, n, kind, gate)
