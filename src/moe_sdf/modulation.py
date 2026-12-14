"""Distance-modulated routing with pluggable gate shapes, masks and diagnostics.

Implements the A-REQ module specification. Requirement IDs in docstrings refer to
that document. Length options are given in units of r_K, the median distance from
an anchor to its nearest neighbor, and converted to coordinates in ``set_experts``.

Shapes: ``x [B,3]``, ``q [B,d]``, ``keys [K,d]``, ``p`` and ``n`` ``[K,3]``.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

MODES = ("none", "iso", "iso_per_expert", "aniso", "mono_mlp")
MASK_VALUE = -1e9
FAR_RADIUS = 3.0  # in units of r_K
DEAD_UTILIZATION = 1e-4


def expert_spacing(p: Tensor) -> tuple[Tensor, Tensor]:
    """FR-06: nearest-neighbor distance per anchor ``[K]`` and its median (scalar)."""
    if len(p) == 1:
        one = torch.ones((), dtype=p.dtype, device=p.device)
        return one.expand(1).clone(), one
    distances = torch.cdist(p, p)
    distances.fill_diagonal_(float("inf"))
    r_j = distances.amin(1)
    return r_j, r_j.median()


def weight_diagnostics(weights: Tensor, d2: Tensor, r_k: Tensor) -> dict[str, Tensor]:
    """EXP-02 fields that depend only on weights ``[B,K]`` and squared distances."""
    entropy = -(weights * (weights + 1e-12).log()).sum(1)
    out = {"entropy": entropy, "n_eff": entropy.exp()}
    order = d2.argsort(1)
    nearest_mass = weights.gather(1, order).cumsum(1)
    for k in (1, 4, 16):
        out[f"locality_at_{k}"] = nearest_mass[:, min(k, weights.size(1)) - 1]
    out["far_leakage"] = (weights * (d2 > (FAR_RADIUS * r_k) ** 2)).sum(1)
    out["utilization"] = weights.mean(0)
    return out


def _gini(values: Tensor) -> float:
    v = values.flatten().sort().values
    count, total = len(v), float(v.sum())
    if count < 2 or total <= 0:
        return 0.0
    rank = torch.arange(1, count + 1, dtype=v.dtype, device=v.device)
    return float(((2 * rank - count - 1) * v).sum() / (count * total))


def summarize(diag: dict[str, Tensor]) -> dict[str, float]:
    """EXP-02 / EXP-03: reduce diagnostic tensors to named scalars."""
    out = {}
    for name, value in diag.items():
        value = value.detach().double()
        if name in ("entropy", "n_eff"):
            out[name + "_mean"] = float(value.mean())
            out[name + "_p50"] = float(value.quantile(0.5))
            out[name + "_p90"] = float(value.quantile(0.9))
        elif name.startswith("locality_at_"):
            out[name + "_mean"] = float(value.mean())
            out[name + "_p10"] = float(value.quantile(0.1))
        elif name == "far_leakage":
            out[name + "_mean"] = float(value.mean())
            out[name + "_p90"] = float(value.quantile(0.9))
        elif name == "utilization":
            out["utilization_gini"] = _gini(value)
            out["dead_experts"] = int((value < DEAD_UTILIZATION).sum())
        elif value.numel() == 1:
            out[name] = float(value)
        else:
            out[name + "_mean"] = float(value.mean())
            out[name + "_min"] = float(value.min())
            out[name + "_max"] = float(value.max())
    return out


class _Monotone(nn.Module):
    """g: distance -> penalty, 1 -> H -> 1. FR-03: nondecreasing by construction."""

    def __init__(self, hidden: int):
        super().__init__()
        self.w1 = nn.Parameter(torch.linspace(-1.0, 1.0, hidden))
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.w2 = nn.Parameter(torch.zeros(hidden))

    def forward(self, d: Tensor) -> Tensor:
        """``[...]`` -> ``[...]``. Softplus keeps both weight layers nonnegative."""
        hidden = F.softplus(d.unsqueeze(-1) * F.softplus(self.w1) + self.b1)
        return (hidden * F.softplus(self.w2)).sum(-1)


def _inverse_softplus(y: Tensor) -> Tensor:
    return y + torch.log(-torch.expm1(-y))


class ModulatedAttention(nn.Module):
    """FR-01: ``softmax_j(q.k_j / tau - phi_j(x) + mask_j)`` with learned length scales."""

    def __init__(
        self,
        d_key: int,
        mode: str = "iso",
        *,
        ell_init: float | str = "auto",
        learn_ell: bool = True,
        ell_min: float = 0.1,
        ell_max: float | None = None,
        per_expert: bool = False,
        truncate_radius: float | None = None,
        topk: int | None = None,
        mono_hidden: int = 16,
    ) -> None:
        """IF-01 / IF-03: validate options. Lengths are in units of r_K."""
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, received {mode!r}")
        if ell_init != "auto" and not (
            isinstance(ell_init, (int, float))
            and not isinstance(ell_init, bool)
            and ell_init > 0
        ):
            raise ValueError(
                f"ell_init must be 'auto' or positive, received {ell_init!r}"
            )
        if not ell_min > 0:
            raise ValueError(f"ell_min must be positive, received {ell_min!r}")
        if ell_max is not None and not ell_max > ell_min:
            raise ValueError(
                f"ell_max must exceed ell_min={ell_min!r}, received {ell_max!r}"
            )
        if truncate_radius is not None and topk is not None:
            raise ValueError(
                "truncate_radius and topk are mutually exclusive, received "
                f"truncate_radius={truncate_radius!r} and topk={topk!r}"
            )
        if truncate_radius is not None and not truncate_radius > 0:
            raise ValueError(
                f"truncate_radius must be positive, received {truncate_radius!r}"
            )
        if topk is not None and (type(topk) is not int or topk < 1):
            raise ValueError(f"topk must be an integer >= 1, received {topk!r}")
        if type(mono_hidden) is not int or mono_hidden < 1:
            raise ValueError(
                f"mono_hidden must be an integer >= 1, received {mono_hidden!r}"
            )
        self.d_key, self.mode = d_key, mode
        self.ell_init, self.learn_ell = ell_init, bool(learn_ell)
        self.ell_min, self.ell_max = float(ell_min), ell_max
        self.per_expert = bool(per_expert) and mode == "aniso"
        self.truncate_radius, self.topk = truncate_radius, topk
        if mode == "mono_mlp":
            self.mono = _Monotone(mono_hidden)
        for name in ("p", "n", "p_sq", "r_j", "r_k"):
            self.register_buffer(name, None)
        for name in ("ell_min_abs", "ell_max_abs", "trunc_abs"):
            self.register_buffer(name, None)

    # ------------------------------------------------------------------ state

    @property
    def _scale_names(self) -> tuple[str, ...]:
        if self.mode in ("iso", "iso_per_expert"):
            return ("rho",)
        return ("rho_t", "rho_n") if self.mode == "aniso" else ()

    def _per_expert_scales(self) -> bool:
        return self.mode == "iso_per_expert" or self.per_expert

    def _allocate(self, count: int, like: Tensor) -> None:
        shape = (count,) if self._per_expert_scales() else ()
        for name in self._scale_names:
            setattr(
                self,
                name,
                nn.Parameter(
                    torch.zeros(shape, dtype=like.dtype, device=like.device),
                    requires_grad=self.learn_ell,
                ),
            )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # IF-04: a new instance must load without a prior set_experts call.
        saved = state_dict.get(prefix + "p")
        if self.p is None and saved is not None:
            for name in self._buffers:
                value = state_dict.get(prefix + name)
                if value is not None:
                    self._buffers[name] = torch.empty_like(value)
            self._allocate(len(saved), saved)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def set_experts(self, p: Tensor, n: Tensor, *, reinit: bool = False) -> None:
        """IF-02 / FR-05 / FR-06: register anchors ``[K,3]`` and initialize scales."""
        if p.ndim != 2 or p.shape[1] != 3 or p.shape != n.shape or len(p) < 1:
            raise ValueError(
                f"Expected matching [K,3] anchors and normals, received "
                f"{tuple(p.shape)} and {tuple(n.shape)}"
            )
        if not (torch.isfinite(p).all() and torch.isfinite(n).all()):
            raise ValueError("Anchors and normals must be finite")
        if ((n.norm(dim=1) - 1).abs() > 1e-4).any():
            raise ValueError("Normals must have unit length within 1e-4")
        first = self.p is None
        p, n = p.detach().clone(), n.detach().clone()
        r_j, r_k = expert_spacing(p)
        if not r_k > 0:
            raise ValueError("Median anchor spacing is zero. Remove repeated anchors.")
        self.p, self.n, self.p_sq = p, n, p.square().sum(1)
        self.r_j, self.r_k = r_j, r_k
        self.ell_min_abs = self.ell_min * r_k
        self.ell_max_abs = None if self.ell_max is None else self.ell_max * r_k
        self.trunc_abs = (
            None if self.truncate_radius is None else self.truncate_radius * r_k
        )
        if first:
            self._allocate(len(p), p)
        if first or reinit:
            self._initialize()

    @torch.no_grad()
    def _initialize(self) -> None:
        r_k, lo, hi = self.r_k, self.ell_min_abs, self.ell_max_abs
        if self.mode == "mono_mlp":
            # FR-05: scale the output layer so that g(r_K) - g(0) is 0.5.
            self.mono.w2.zero_()
            rise = self.mono(r_k) - self.mono(torch.zeros_like(r_k))
            self.mono.w2.copy_(_inverse_softplus(F.softplus(self.mono.w2) * 0.5 / rise))
            return
        if not self._scale_names:
            return
        if self.ell_init != "auto":
            target = float(self.ell_init) * r_k
        elif self._per_expert_scales():
            target = self.r_j.clamp(0.5 * r_k, 2 * r_k)
        else:
            target = r_k
        if (target <= lo).any() or (hi is not None and (target >= hi).any()):
            raise ValueError(
                "Initial length scale outside its bounds: "
                f"ell_init={float(target.min())}..{float(target.max())}, "
                f"ell_min={float(lo)}, ell_max={None if hi is None else float(hi)}"
            )
        if hi is None:
            raw = _inverse_softplus(target - lo)
        else:
            raw = torch.logit((target - lo) / (hi - lo))
        for name in self._scale_names:
            getattr(self, name).copy_(raw.expand_as(getattr(self, name)))

    def _ready(self) -> None:
        if self.p is None:
            raise RuntimeError("Call set_experts before routing")

    def _ell(self, rho: Tensor) -> Tensor:
        """FR-04: map a raw parameter into (ell_min, ell_max)."""
        if self.ell_max_abs is None:
            return self.ell_min_abs + F.softplus(rho)
        return self.ell_min_abs + (self.ell_max_abs - self.ell_min_abs) * rho.sigmoid()

    def length_scales(self) -> dict[str, Tensor]:
        """Current scales in coordinates, keyed ``ell`` or ``ell_t`` and ``ell_n``."""
        self._ready()
        return {
            name.replace("rho", "ell"): self._ell(getattr(self, name))
            for name in self._scale_names
        }

    # --------------------------------------------------------------- geometry

    def _dist_sq(self, x: Tensor) -> Tensor:
        """NFR-03: ``[B,K]`` squared distances without a ``[B,K,3]`` intermediate."""
        return (
            x.square().sum(1, keepdim=True) - 2.0 * x @ self.p.T + self.p_sq
        ).clamp_min(0.0)

    def _phi(self, x: Tensor, d2: Tensor) -> Tensor:
        if self.mode == "none":
            return torch.zeros_like(d2)
        if self.mode in ("iso", "iso_per_expert"):
            return d2 / (2.0 * self._ell(self.rho).square())
        if self.mode == "aniso":
            h = x @ self.n.T - (self.p * self.n).sum(1)
            h2 = h.square()
            return (d2 - h2).clamp_min(0.0) / (
                2.0 * self._ell(self.rho_t).square()
            ) + h2 / (2.0 * self._ell(self.rho_n).square())
        # Smooth at the anchor with a finite gradient, and exactly zero there.
        d = (d2 + 1e-12).sqrt() - 1e-6
        return self.mono(d) - self.mono(torch.zeros((), dtype=d.dtype, device=d.device))

    def phi(self, x: Tensor) -> Tensor:
        """FR-02 / FR-03: nonnegative penalty ``[B,K]``, zero at the anchor."""
        self._ready()
        return self._phi(x, self._dist_sq(x))

    def _mask(self, d2: Tensor) -> Tensor | None:
        """FR-07: boolean ``[B,K]``, true where an expert is excluded."""
        if self.trunc_abs is not None:
            mask = d2 > self.trunc_abs.square()
        elif self.topk is not None:
            keep = min(self.topk, d2.size(1))
            mask = d2 > d2.topk(keep, dim=1, largest=False).values[:, -1:]
        else:
            return None
        mask[torch.arange(len(d2), device=d2.device), d2.argmin(1)] = False
        return mask

    # ---------------------------------------------------------------- routing

    def _check(self, q: Tensor, keys: Tensor, tau) -> None:
        self._ready()
        if q.shape[-1] != self.d_key or keys.shape[-1] != self.d_key:
            raise ValueError(
                f"Expected query and key width {self.d_key}, received "
                f"{q.shape[-1]} and {keys.shape[-1]}"
            )
        if not float(tau) > 0:
            raise ValueError(f"tau must be positive, received {tau!r}")

    def logits(self, x: Tensor, q: Tensor, keys: Tensor, tau) -> Tensor:
        """FR-01: masked logits ``[B,K]`` in the input precision."""
        self._check(q, keys, tau)
        d2 = self._dist_sq(x)
        scores = q @ keys.T / tau - self._phi(x, d2)
        mask = self._mask(d2)
        return scores if mask is None else scores.masked_fill(mask, MASK_VALUE)

    def forward(self, x: Tensor, q: Tensor, keys: Tensor, tau) -> Tensor:
        """IF-02: weights ``[B,K]``. Every row sums to one."""
        return self.logits(x, q, keys, tau).softmax(1)

    # ----------------------------------------------------------- augmentation

    def _augmentable(self) -> None:
        self._ready()
        if self.mode == "mono_mlp":
            raise NotImplementedError(
                "A general monotone gate has no finite inner-product form"
            )

    def augment_query(self, x: Tensor, q: Tensor, tau) -> Tensor:
        """IF-05 / FR-08: ``[B,d']``. Masks never enter the augmented tensors."""
        self._augmentable()
        base = q / math.sqrt(tau)
        if self.mode == "none":
            return base
        if self.mode == "iso":
            return torch.cat((base, x / self._ell(self.rho)), 1)
        if self.mode == "iso_per_expert":
            return torch.cat((base, x, x.square().sum(1, keepdim=True)), 1)
        outer = (x[:, :, None] * x[:, None, :]).reshape(len(x), 9)
        return torch.cat((base, x, outer), 1)

    def augment_keys(self, keys: Tensor, tau) -> tuple[Tensor, Tensor]:
        """IF-06 / FR-08: ``(k_tilde [K,d'], log_c [K])``."""
        self._augmentable()
        base = keys / math.sqrt(tau)
        p = self.p
        if self.mode == "none":
            return base, torch.zeros_like(self.p_sq)
        if self.mode == "iso":
            ell = self._ell(self.rho)
            return torch.cat((base, p / ell), 1), -self.p_sq / (2.0 * ell.square())
        if self.mode == "iso_per_expert":
            inv2 = 1.0 / (2.0 * self._ell(self.rho).square())
            return (
                torch.cat((base, p * (2.0 * inv2)[:, None], -inv2[:, None]), 1),
                -self.p_sq * inv2,
            )
        normal = self.n[:, :, None] * self.n[:, None, :]
        eye = torch.eye(3, dtype=p.dtype, device=p.device)
        ell_t, ell_n = self._ell(self.rho_t), self._ell(self.rho_n)
        if self.per_expert:
            ell_t, ell_n = ell_t.view(-1, 1, 1), ell_n.view(-1, 1, 1)
        metric = (eye - normal) / (2.0 * ell_t.square()) + normal / (
            2.0 * ell_n.square()
        )
        mp = (metric @ p[:, :, None]).squeeze(-1)
        return (
            torch.cat((base, 2.0 * mp, -metric.reshape(len(p), 9)), 1),
            -(p * mp).sum(1),
        )

    # ------------------------------------------------------------ diagnostics

    @torch.no_grad()
    def diagnose_weights(self, x: Tensor, weights: Tensor) -> dict[str, Tensor]:
        """FR-09: EXP-02 fields for weights ``[B,K]`` already computed at ``x``."""
        self._ready()
        d2 = self._dist_sq(x)
        out = weight_diagnostics(weights, d2, self.r_k)
        scales = self.length_scales()
        if "ell" in scales:
            out["ell_over_rk"] = scales["ell"] / self.r_k
        if "ell_t" in scales:
            out["ell_t_over_rk"] = scales["ell_t"] / self.r_k
            out["ell_n_over_rk"] = scales["ell_n"] / self.r_k
            out["ell_n_over_ell_t"] = scales["ell_n"] / scales["ell_t"]
        out["phi_mean"] = self._phi(x, d2).mean()
        return out

    @torch.no_grad()
    def diagnostics(self, x: Tensor, q: Tensor, keys: Tensor, tau) -> dict[str, Tensor]:
        """IF-02 / FR-09: EXP-02 fields for one batch."""
        return self.diagnose_weights(x, self.forward(x, q, keys, tau))

    summarize = staticmethod(summarize)
