"""Per-object fitting with validation-only selection and restartable checkpoints."""

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cosine_similarity

from .data import AUDITED_DATASETS, digest, save_json
from .models import make, model_config
from .sampling import audit_sampling


def environment():
    return dict(
        platform=platform.platform(),
        cpu=platform.processor(),
        python=platform.python_version(),
        cuda=torch.cuda.is_available(),
        mps=torch.backends.mps.is_available(),
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        versions={
            k: importlib.metadata.version(k)
            for k in ["numpy", "torch", "trimesh", "scipy", "scikit-image"]
        },
        threads=torch.get_num_threads(),
    )


def get_data(c):
    with np.load(Path("data/processed") / c["dataset"] / (c["id"] + ".npz")) as f:
        a = dict(f)
    a["meta"] = json.loads(str(a["meta"]))
    if a["meta"]["settings"] != c["data"]:
        raise ValueError("Prepared query settings differ from the run configuration")
    if a["meta"]["id"] != c["id"]:
        raise ValueError("Prepared shape ID differs from the run configuration")
    if c["dataset"] in AUDITED_DATASETS and not a["meta"].get("sign_audit"):
        raise ValueError(
            "The confirmation cohort requires audited signs. Prepare data again."
        )
    if (
        c["dataset"] != "synthetic"
        and digest(Path("manifests") / (c["dataset"] + ".json"))
        != a["meta"]["manifest"]
    ):
        raise ValueError("Manifest changed. Prepare data again.")
    return a


def anchors(c, a):
    model = c["model"]
    if model in ("B0", "regular", "BM"):
        return np.array([], dtype=int), {}
    method = model_config(c)["sampler"]
    if method is None:
        raise ValueError("First freeze the development sampler")
    sampler_tag = (method, "normal48_cvt_v3")
    key = hashlib.sha256(
        str(
            (
                a["meta"]["sha256"],
                c["data"],
                sampler_tag,
                c["k"],
                c["seed"],
                c["alpha"],
            )
        ).encode()
    ).hexdigest()
    path = Path("data/anchors") / (key + ".json")
    if not path.exists():
        ids, stats = audit_sampling(
            a["p"], a["n"], a["audit"], c["k"], method, c["seed"], c["alpha"]
        )
        save_json(path, dict(ids=ids.tolist(), stats=dict(method=method, **stats)))
    record = json.loads(path.read_text())
    return np.array(record["ids"]), record["stats"]


def gradient(y, x, graph=False):
    return torch.autograd.grad(y.sum(), x, create_graph=graph)[0]


def loss(model, x, y, p, n, c, rng, surface_rng=None):
    sdf, eik, surf, normal = c["weights"]

    def draw(count):
        return torch.randint(len(x), (count,), generator=rng, device=x.device)

    idx = draw(c["batch"])
    value = sdf * (model(x[idx]) - y[idx]).abs().mean()
    if eik:
        z = torch.rand((c["eik_points"], 3), generator=rng, device=x.device) * 2 - 1
        z.requires_grad_()
        value = (
            value + eik * (gradient(model(z), z, True).norm(dim=1) - 1).square().mean()
        )
    if surf or normal:
        # Auxiliary supervision must not change any subsequent SDF or Eikonal draw.
        if surface_rng is None:
            raise ValueError("Surface supervision needs its own random generator")
        i = torch.randint(
            len(p), (c["eik_points"],), generator=surface_rng, device=x.device
        )
        z = p[i].requires_grad_(True)
        out = model(z)
        value = value + surf * out.abs().mean()
        if normal:
            value = (
                value
                + normal * (1 - cosine_similarity(gradient(out, z, True), n[i])).mean()
            )
    return value


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    elif str(device) == "mps":
        torch.mps.synchronize()


def save_pt(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def restore(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    c = state["config"]
    w = state["weights"]
    m = make(c, w.get("p"), w.get("n"))
    m.load_state_dict(w)
    return m.to(device).eval().requires_grad_(False), c


def elapsed_update(optimizer, c, elapsed):
    """Apply a shared cosine decay by elapsed budget fraction, preserving group scales."""
    ratio = min(1.0, elapsed / c["seconds"])
    floor = float(c["eta_min"])
    for group in optimizer.param_groups:
        group["lr"] = (
            floor + (group["initial_lr"] - floor) * (1 + math.cos(math.pi * ratio)) / 2
        )


def fit(c: dict, directory: Path, resume=True):
    c = model_config(c)
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(c["threads"])
    torch.manual_seed(c["seed"])
    device = c["device"]
    a = get_data(c)
    ids, stats = anchors(c, a)
    model = make(c, torch.from_numpy(a["p"][ids]), torch.from_numpy(a["n"][ids])).to(
        device
    )
    rng = torch.Generator(device=device).manual_seed(c["seed"] + 1000)
    surface_rng = (
        torch.Generator(device=device).manual_seed(c["seed"] + 2000)
        if any(c["weights"][2:])
        else None
    )
    x, y, p, n = [torch.from_numpy(a[k]).to(device) for k in ("x", "y", "p", "n")]
    train, val = [torch.from_numpy(a["split"] == i).to(device) for i in (0, 1)]
    vx, vy = x[val], y[val]
    x, y = x[train], y[train]
    lr_scale = float(c.get("gate_lr_scale", 1.0))
    # Built-in gates keep their scale in rho. Routers hold one or two scales.
    scale_names = {"rho", "router.rho", "router.rho_t", "router.rho_n"}
    scales = [
        param
        for name, param in model.named_parameters()
        if name in scale_names and param.requires_grad
    ]
    if lr_scale != 1.0 and scales:
        base_params = [
            param
            for name, param in model.named_parameters()
            if name not in scale_names or not param.requires_grad
        ]
        optimizer = torch.optim.Adam(
            [
                {"params": base_params, "lr": c["lr"]},
                {"params": scales, "lr": c["lr"] * lr_scale},
            ]
        )
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=c["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, c["steps"], eta_min=float(c.get("eta_min", 0.0))
    )
    last = directory / "last.pt"
    best = directory / "best.pt"
    elapsed, step, curve, best_mae = 0.0, 0, [], float("inf")
    if last.exists() and resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if (
            model_config(state["config"]) != c
            or state["source"] != a["meta"]["sha256"]
            or state.get("manifest", a["meta"]["manifest"]) != a["meta"]["manifest"]
        ):
            raise ValueError("Resume inputs differ. Use a new experiment name.")
        if not best.exists():
            raise ValueError(
                "Resume requires both last.pt and the validation-selected best.pt"
            )
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        rng.set_state(state["rng"])
        if surface_rng is not None:
            if "surface_rng" not in state:
                raise ValueError("Missing the auxiliary surface sampling state")
            surface_rng.set_state(state["surface_rng"])
        torch.set_rng_state(state["cpu_rng"])
        curve = state["curve"]
        step, elapsed, best_mae = state["step"], state["elapsed"], state["best_mae"]
    code = hashlib.sha256(
        b"".join(f.read_bytes() for f in sorted(Path(__file__).parent.glob("*.py")))
    ).hexdigest()
    save_json(
        directory / "run.json",
        dict(
            config=c,
            environment=environment(),
            command=sys.argv,
            code=code,
            data=a["meta"],
            sampling=stats,
        ),
    )
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    sync(device)
    start = perf_counter() - elapsed
    by_time = c.get("lr_schedule") == "elapsed"
    if by_time:
        period = c["seconds"] / math.ceil(c["steps"] / c["validate"])
        next_check = (math.floor(elapsed / period) + 1) * period
    while step < c["steps"] and (c["seconds"] is None or elapsed < c["seconds"]):
        if by_time:
            elapsed_update(optimizer, c, elapsed)
        optimizer.zero_grad(set_to_none=True)
        value = loss(model, x, y, p, n, c, rng, surface_rng)
        value.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float("inf"), error_if_nonfinite=True
        )
        optimizer.step()
        if not by_time:
            schedule.step()
        step += 1
        if c["seconds"] is not None:
            sync(device)
            elapsed = perf_counter() - start
        due = elapsed >= next_check if by_time else step % c["validate"] == 0
        if (
            not due
            and step < c["steps"]
            and (c["seconds"] is None or elapsed < c["seconds"])
        ):
            continue
        with torch.no_grad():
            mae = float(
                torch.cat(
                    [
                        (model(z) - t).abs()
                        for z, t in zip(vx.split(c["chunk"]), vy.split(c["chunk"]))
                    ]
                ).mean()
            )
            if not np.isfinite(mae):
                raise FloatingPointError("Nonfinite validation error")
            ell = (
                float(model.ell.mean())
                if getattr(model, "ell", None) is not None
                else None
            )
        sync(device)
        elapsed = perf_counter() - start
        if by_time:
            next_check = (math.floor(elapsed / period) + 1) * period
        curve.append(
            dict(
                step=step, seconds=elapsed, loss=float(value.detach()), mae=mae, ell=ell
            )
        )
        entry = dict(
            config=c,
            weights=model.state_dict(),
            step=step,
            source=a["meta"]["sha256"],
            manifest=a["meta"]["manifest"],
        )
        if mae < best_mae:
            best_mae = mae
            save_pt(entry, best)
        save_pt(
            dict(
                **entry,
                optimizer=optimizer.state_dict(),
                scheduler=schedule.state_dict(),
                rng=rng.get_state(),
                **(
                    {"surface_rng": surface_rng.get_state()}
                    if surface_rng is not None
                    else {}
                ),
                cpu_rng=torch.get_rng_state(),
                elapsed=elapsed,
                curve=curve,
                best_mae=best_mae,
            ),
            last,
        )
        save_json(directory / "curve.json", curve)
    return dict(
        source_sha256=a["meta"]["sha256"],
        manifest_sha256=a["meta"]["manifest"],
        best_step=min(curve, key=lambda row: row["mae"])["step"],
        train_s=elapsed,
        steps=step,
        val_mae=best_mae,
        threshold_s=next(
            (r["seconds"] for r in curve if r["mae"] <= c["threshold"]), None
        ),
        train_peak_cuda=torch.cuda.max_memory_allocated()
        if device.startswith("cuda")
        else None,
        sampling=stats,
    )
