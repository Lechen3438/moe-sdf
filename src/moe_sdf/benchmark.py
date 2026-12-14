"""Measure frozen query and derivative costs separately from construction."""

import gc
import io
import threading
import time
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

from .attention import PackedKernel, make_omega, pack_kernel, pack_softmax
from .data import save_json
from .diagnostics import inference_model
from .models import make, model_config
from .training import environment, gradient, restore, sync


def measure(fn, c):
    device = c["device"]
    gpu = device.startswith("cuda")
    for _ in range(c["warmup"]):
        fn()
    sync(device)
    elapsed = []
    for _ in range(c["repeats"]):
        sync(device)
        start = perf_counter()
        fn()
        sync(device)
        elapsed.append(perf_counter() - start)
    proc = psutil.Process()
    baseline = proc.memory_info().rss
    samples = [baseline]
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            samples.append(proc.memory_info().rss)
            time.sleep(0.0005)

    if gpu:
        torch.cuda.reset_peak_memory_stats()
        reserved = torch.cuda.memory_allocated()
    watcher = threading.Thread(target=monitor)
    watcher.start()
    try:
        fn()
        sync(device)
    finally:
        stop.set()
        watcher.join()
    return dict(
        median_s=float(np.median(elapsed)),
        p95_s=float(np.quantile(elapsed, 0.95)),
        rss_peak=max(samples),
        rss_delta=max(samples) - baseline,
        peak_cuda=torch.cuda.max_memory_allocated() if gpu else None,
        delta_cuda=torch.cuda.max_memory_allocated() - reserved if gpu else None,
    )


def batch_query(hot, x, grad, chunk):
    """Use the same chunks, input coordinates and output assembly for each method."""
    chunks = x.split(chunk) if len(x) > chunk else (x,)
    if grad:
        values = [gradient(hot(z), z) for z in chunks]
    else:
        with torch.no_grad():
            values = [hot(z) for z in chunks]
    return values[0] if len(values) == 1 else torch.cat(values)


def crossover(cache, exact):
    """Break-even batch count under the same sampling and training setup."""
    gain = exact["median_s"] - cache["median_s"]
    if gain <= 0:
        return None
    return max(0.0, cache["build_s"] - exact["build_s"]) / gain


def benchmark(c, name):
    torch.set_num_threads(c["threads"])
    device = c["device"]
    # Archived benchmark configs inherit an unfiltered list of training models.
    # Explicitly configured inference studies benchmark their named variants.
    models = list(c["models"])
    if any(m[0] not in ("B", "S", "L") or m == "B1" for m in models):
        models = ["S1", "L1"]
    queries = {
        b: (
            torch.rand((b, 3), generator=torch.Generator().manual_seed(207 + b)) * 2 - 1
        ).to(device)
        for b in c["batches"]
    }
    rows = []
    report = dict(
        config=c,
        models=models,
        environment=environment(),
        dtype="float32",
        inputs="Shared uniform cube queries and unit normals on radius-0.9 spheres.",
        rows=rows,
    )
    target = Path("results") / f"{name}.json"
    for index, k in enumerate(c["counts"]):
        n = torch.nn.functional.normalize(
            torch.randn((k, 3), generator=torch.Generator().manual_seed(19))
        )
        # Rotate evaluation order to avoid systematically timing one family first.
        start = index % len(models)
        for mid in models[start:] + models[:start]:
            regular = mid in ("B0", "BM")
            if regular and k != c["k"]:
                continue
            torch.manual_seed(0)
            # L3P is a second deployment of exactly the same initialized L3 field.
            packed_kernel = mid == "L3P"
            cfg = model_config(dict(c, model="L3" if packed_kernel else mid, k=k))
            model = make(cfg, 0.9 * n, n).to(device).eval().requires_grad_(False)
            freeze = PackedKernel if packed_kernel else inference_model
            if regular:
                build = 0.0
                cold = 0.0
            else:
                if packed_kernel:
                    build_fn = lambda m=model: pack_kernel(m)
                elif model.kind == "linear":
                    build_fn = model.build_cache
                else:
                    build_fn = lambda m=model: pack_softmax(m)
                build = measure(build_fn, c)["median_s"]
                cold = measure(lambda m=model: freeze(m), c)["median_s"]
            hot = freeze(model)
            stream = io.BytesIO()
            torch.save(hot, stream)
            blob = stream.getvalue()

            # Only deserialize the in-memory bytes just produced by this process.
            def load_snapshot(data=blob):
                return torch.load(
                    io.BytesIO(data), map_location=device, weights_only=False
                )

            load = measure(load_snapshot, c)["median_s"]
            for b in c["batches"]:
                for grad in (False, True):
                    row = dict(
                        k=k,
                        batch=b,
                        model=mid,
                        gradient=grad,
                        build_s=build,
                        freeze_s=cold,
                        load_s=load,
                        snapshot_bytes=len(blob),
                        full_bytes=sum(t.nbytes for t in model.state_dict().values()),
                        hot_bytes=sum(t.nbytes for t in hot.state_dict().values()),
                    )
                    try:
                        x = queries[b].detach().requires_grad_(grad)
                        row.update(
                            measure(
                                lambda h=hot, z=x, g=grad: batch_query(
                                    h, z, g, c["chunk"]
                                ),
                                c,
                            )
                        )
                        row["points_s"] = b / row["median_s"]
                    except (MemoryError, torch.OutOfMemoryError) as exc:
                        row["error"] = str(exc)
                    rows.append(row)
                    print(k, b, mid, grad, row.get("median_s"), flush=True)
            save_json(target, report)
            del hot, model
            gc.collect()
    timings = {
        (r["model"], r["k"], r["batch"], r["gradient"]): r
        for r in rows
        if "error" not in r
    }
    for row in rows:
        if not row["model"].startswith("L") or "error" in row:
            continue
        base = {"L0": "S0", "L2": "S2", "L2I": "S2"}.get(row["model"], "S1")
        ref = timings.get((base, row["k"], row["batch"], row["gradient"]))
        if ref:
            row["reference"] = base
            row["speedup"] = ref["median_s"] / row["median_s"]
            row["break_even_batches"] = crossover(row, ref)
    save_json(target, report)
    return rows


@torch.no_grad()
def approximation(path):
    model, _ = restore(path)
    torch.set_num_threads(1)
    x = torch.rand((512, 3), generator=torch.Generator().manual_seed(123)) * 2 - 1
    rows = []
    for ell in [0.1, 0.2, 0.4, 0.8]:
        model.rho.fill_(float(np.log(np.expm1(ell - model.floor))))
        y, a = model(x, True, "softmax")
        for r in [32, 64, 128, 256]:
            for seed in range(5):
                model.omega = make_omega(
                    r,
                    model.omega.size(1),
                    seed,
                    getattr(model, "feature_type", "iid"),
                ).to(model.omega.dtype)
                out, aux = model(x, True, "explicit_kernel")
                den = aux["denominator"]
                rows.append(
                    dict(
                        rank=r,
                        seed=seed,
                        ell=ell,
                        mae=float((y - out).abs().mean()),
                        tv=float(
                            (a["weights"] - aux["weights"]).abs().sum(1).mean() / 2
                        ),
                        cache_max=float(
                            (out - model(x, path="cached_kernel")).abs().max()
                        ),
                        den_min=float(den.min()),
                        den_median=float(den.median()),
                        den_max=float(den.max()),
                        invalid=float((~torch.isfinite(den)).float().mean()),
                        clamped=float((den < model.eps).float().mean()),
                    )
                )
    save_json(Path("results/approximation.json"), dict(checkpoint=str(path), rows=rows))
