"""Measure frozen query and derivative costs separately from construction."""

import gc
import threading
import time
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

from .attention import FrozenField, make_omega
from .data import save_json
from .models import make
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


def benchmark(c, name):
    torch.set_num_threads(c["threads"])
    torch.manual_seed(0)
    device = c["device"]
    rows = []
    report = dict(config=c, environment=environment(), rows=rows)
    for k in c["counts"]:
        n = torch.nn.functional.normalize(torch.randn(k, 3))
        for mid in ["L1", "S1"]:
            model = (
                make(dict(c, model=mid), 0.9 * n, n)
                .to(device)
                .eval()
                .requires_grad_(False)
            )
            build = 0.0
            hot = model
            if mid == "L1":
                build = measure(model.build_cache, c)["median_s"]
                hot = FrozenField(model)
            for b in c["batches"]:
                for grad in (False, True):
                    row = dict(
                        k=k,
                        batch=b,
                        model=mid,
                        gradient=grad,
                        build_s=build,
                        full_bytes=sum(t.nbytes for t in model.state_dict().values()),
                        hot_bytes=sum(t.nbytes for t in hot.state_dict().values()),
                    )
                    try:
                        x = torch.rand(b, 3, device=device) * 2 - 1

                        def query(x=x, grad=grad, hot=hot):
                            if grad:
                                return torch.cat(
                                    [
                                        gradient(hot(z), z)
                                        for z in x.requires_grad_().split(c["chunk"])
                                    ]
                                )
                            with torch.no_grad():
                                return hot(x)

                        row.update(measure(query, c))
                        row["points_s"] = b / row["median_s"]
                    except (MemoryError, torch.OutOfMemoryError) as exc:
                        row["error"] = str(exc)
                    rows.append(row)
                    print(k, b, mid, grad, row.get("median_s"), flush=True)
                    save_json(Path("results") / f"{name}.json", report)
            gc.collect()
    for row in rows:
        if row["model"] != "L1" or "error" in row:
            continue
        match = next(
            r
            for r in rows
            if r["k"] == row["k"]
            and r["batch"] == row["batch"]
            and r["gradient"] == row["gradient"]
            and r["model"] == "S1"
        )
        if "error" not in match:
            gain = match["median_s"] - row["median_s"]
            row["break_even_batches"] = row["build_s"] / gain if gain > 0 else None
    save_json(Path("results") / f"{name}.json", report)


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
