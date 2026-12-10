"""Per-object fitting with validation-only selection and restartable checkpoints."""

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cosine_similarity

from .data import digest, save_json
from .models import make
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
        if model == "BM":
            w, k, d, e = c["width"], c["k"], c["query"], c["embedding"]
            target = (
                4 * w
                + (w + 1) * w
                + (w + 1) * d
                + k * (d + e)
                + (13 + e) * w
                + 2 * (w + 1) * w
                + w
                + 2
            )
            c["regular_width"] = min(
                range(4, 1025),
                key=lambda z: abs(
                    5 * z + 1 + (c["regular_depth"] - 1) * z * (z + 1) - target
                ),
            )
        return np.array([], dtype=int), {}
    method = {
        "B1": "random",
        "D0": "random",
        "D1": "random",
        "DC": "random",
        "DF": "random",
        "P0": "fps",
        "P1": "geometry",
    }.get(model, c["sampler"])
    if method is None:
        raise ValueError("First freeze the development sampler")
    sampler_tag = "geometry_cvt_v3" if method == "geometry" else method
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


def loss(model, x, y, p, n, c, rng):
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
        i = torch.randint(len(p), (c["eik_points"],), generator=rng, device=x.device)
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


def fit(c: dict, directory: Path, resume=True):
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
    x, y, p, n = [torch.from_numpy(a[k]).to(device) for k in ("x", "y", "p", "n")]
    train, val = [torch.from_numpy(a["split"] == i).to(device) for i in (0, 1)]
    vx, vy = x[val], y[val]
    x, y = x[train], y[train]
    lr_scale = (
        5.0
        if (
            c["model"] in ("D1", "DC", "S2", "L2")
            and c.get("gate_lr_scale", 1.0) == 1.0
        )
        else float(c.get("gate_lr_scale", 1.0))
    )
    if (
        lr_scale != 1.0
        and getattr(model, "rho", None) is not None
        and model.rho.requires_grad
    ):
        base_params = [
            param for name, param in model.named_parameters() if name != "rho"
        ]
        optimizer = torch.optim.Adam(
            [
                {"params": base_params, "lr": c["lr"]},
                {"params": [model.rho], "lr": c["lr"] * lr_scale},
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
        if state["config"] != c or state["source"] != a["meta"]["sha256"]:
            raise ValueError("Resume inputs differ. Use a new experiment name.")
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        rng.set_state(state["rng"])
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
    while step < c["steps"] and (c["seconds"] is None or elapsed < c["seconds"]):
        optimizer.zero_grad(set_to_none=True)
        value = loss(model, x, y, p, n, c, rng)
        value.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float("inf"), error_if_nonfinite=True
        )
        optimizer.step()
        schedule.step()
        step += 1
        if c["seconds"] is not None:
            sync(device)
            elapsed = perf_counter() - start
        if (
            step % c["validate"]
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
        curve.append(
            dict(
                step=step, seconds=elapsed, loss=float(value.detach()), mae=mae, ell=ell
            )
        )
        entry = dict(
            config=c, weights=model.state_dict(), step=step, source=a["meta"]["sha256"]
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
                cpu_rng=torch.get_rng_state(),
                elapsed=elapsed,
                curve=curve,
                best_mae=best_mae,
            ),
            last,
        )
        save_json(directory / "curve.json", curve)
    return dict(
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
