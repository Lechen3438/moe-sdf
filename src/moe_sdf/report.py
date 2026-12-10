"""Build tables and plots from per-run JSON and selected local checkpoints."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import save_json

BLUE = "#1d5377"
TEAL = "#008b81"
ORANGE = "#ce582d"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "figure.dpi": 140,
    }
)


def read(root, name):
    path = root / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def group(rows, field):
    return {
        s: [r for r in rows if r[field] == s]
        for s in dict.fromkeys(r[field] for r in rows)
    }


def avg(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(values)) if values else None


def summary(rows, category=False):
    output = []
    fields = [
        "mae",
        "rmse",
        "near_mae",
        "far_mae",
        "sign",
        "iou",
        "chamfer",
        "f005",
        "f01",
        "oriented",
        "absolute",
        "parameters",
        "train_s",
        "steps",
        "latency_us",
        "state_bytes",
        "mesh_s",
        "export_bytes",
    ]
    for dataset, data in group(rows, "dataset").items():
        for label, items in (
            group(data, "category") if category else {"all": data}
        ).items():
            for mid, runs in group(items, "model").items():
                valid = [r for r in runs if r["status"] == "complete"]
                shapes = group(valid, "id")
                row = dict(
                    dataset=dataset,
                    category=label,
                    model=mid,
                    shapes=len(shapes),
                    runs=len(valid),
                    failed=sum(r["status"] == "failed" for r in runs),
                    pending=sum(r["status"] == "pending" for r in runs),
                    mesh_failed=sum("mesh_failure" in r for r in valid),
                )
                for key in fields:
                    values = [avg(v, key) for v in shapes.values()]
                    values = [v for v in values if v is not None]
                    row[key] = float(np.mean(values)) if values else None
                    row[key + "_sd"] = (
                        float(np.std(values, ddof=1)) if len(values) > 1 else None
                    )
                output.append(row)
    return output


def paired(rows):
    rng = np.random.default_rng(41)
    results = []
    for ds, items in group(rows, "dataset").items():
        by_model = group(items, "model")
        for mid, runs in by_model.items():
            if mid == "B0" or "B0" not in by_model:
                continue
            ref = group(by_model["B0"], "id")
            diffs = [
                avg(v, "mae") - avg(ref[s], "mae")
                for s, v in group(runs, "id").items()
                if s in ref
            ]
            if not diffs:
                continue
            lo, hi = np.quantile(
                rng.choice(diffs, (5000, len(diffs))).mean(1), [0.025, 0.975]
            )
            results.append(
                dict(
                    dataset=ds,
                    model=mid,
                    shapes=len(diffs),
                    delta=np.mean(diffs),
                    low=lo,
                    high=hi,
                )
            )
    return results


def save(fig, path):
    fig.tight_layout(pad=1.6)
    fig.savefig(path, bbox_inches="tight", dpi=155)
    plt.close(fig)


def scale_plot(rows, folder):
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6))
    for mid, color in [("L1", TEAL), ("S1", BLUE)]:
        data = [
            r
            for r in rows
            if r["model"] == mid and not r["gradient"] and "error" not in r
        ]
        for ax, (batch, key, factor, title) in zip(
            axes.flat,
            [
                (1, "median_s", 1e6, "Single query (microseconds)"),
                (1024, "points_s", 1e-6, "Batch of 1,024 (million points/s)"),
                (1, "build_s", 1e3, "Cache build (ms)"),
                (1024, "rss_peak", 1e-6, "Process peak RSS (MB)"),
            ],
        ):
            v = [r for r in data if r["batch"] == batch]
            if key == "build_s" and mid == "S1":
                continue
            ax.plot(
                [r["k"] for r in v],
                [r[key] * factor for r in v],
                "o-",
                ms=4,
                label=mid,
                color=color,
            )
            ax.set(xscale="log", xlabel="Experts K", title=title)
            ax.grid(alpha=0.18)
            ax.legend(frameon=False)
    save(fig, folder / "scaling.png")


def tradeoffs(table, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, key, xlabel in zip(
        axes,
        ["latency_us", "state_bytes"],
        ["Single query (microseconds)", "Full state (kB)"],
    ):
        points = sorted(
            (r[key] / (1000 if key == "state_bytes" else 1), r["mae"], r["model"])
            for r in table
        )
        front = []
        for x, y, mid in points:
            if not front or (x > front[-1][0] and y < front[-1][1]):
                front.append((x, y))
            ax.scatter(x, y, color=TEAL if mid.startswith("L") else BLUE, s=26)
            ax.annotate(
                mid,
                (x, y),
                xytext={
                    "S1": (-18, -7),
                    "L1": (-18, 4),
                    "P1": (6, 3),
                    "D0": (6, -9),
                    "P0": (6, -5),
                }.get(mid, (5, 4)),
                textcoords="offset points",
                fontsize=8,
            )
        ax.plot(*zip(*front), color=ORANGE, lw=1, linestyle="--")
        ax.set(
            xlabel=xlabel,
            ylabel="Held-out MAE",
            title="Latency and error" if key == "latency_us" else "Storage and error",
        )
        ax.margins(0.13, 0.2)
    save(fig, folder / "tradeoffs.png")


def diagnostics(rows, abl, folder):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for mid, col in zip(["B1", "D0", "P0", "P1"], [BLUE, ORANGE, TEAL, "#785da7"]):
        r = [x for x in rows if x["model"] == mid]
        if not r:
            continue
        masses = [
            avg([x["routing"] for x in r], b + "_mass") for b in ["near", "mid", "far"]
        ]
        axes[0].plot(
            ["0 to .2", ".2 to .5", "> .5"], masses, "o-", label=mid, color=col
        )
        if mid in ("B1", "D0"):
            ell = avg([x["routing"] for x in r], "ell")
            d = np.linspace(0, 1, 100)
            axes[1].plot(
                d,
                np.exp(-0.5 * (d / ell) ** 2) if ell else np.ones_like(d),
                label=mid,
                color=col,
            )
    axes[0].set(
        title="Routing mass",
        xlabel="Query to anchor distance",
        ylabel="Mean weight sum",
    )
    axes[1].set(title="Gate at the mean scale", xlabel="Distance", ylabel="Gate value")
    for ax in axes[:2]:
        ax.legend(frameon=False, fontsize=8)
    for sid, items in group([r for r in abl if r["model"] == "P0"], "id").items():
        items = sorted(items, key=lambda r: r["config"]["k"])
        axes[2].plot(
            [r["config"]["k"] for r in items],
            [r["mae"] for r in items],
            "o-",
            label=sid,
        )
    axes[2].set(
        title="FPS on development shapes", xlabel="Experts K", ylabel="Validation MAE"
    )
    if abl:
        axes[2].legend(frameon=False)
    save(fig, folder / "diagnostics.png")


def geometry(rows, folder):
    import torch
    import trimesh

    from .data import oracle
    from .training import get_data, gradient, restore

    torch.set_num_threads(1)
    chosen = [r for r in rows if r["seed"] == 0]
    worst = max([r for r in chosen if r["model"] == "L1"], key=lambda r: r["mae"])["id"]
    for sid in dict.fromkeys(["37620", "37275", worst]):
        items = {r["model"]: Path(r["output"]) for r in chosen if r["id"] == sid}
        if not all(
            mid in items and (items[mid] / "best.pt").exists()
            for mid in ["B0", "D0", "L1", "P0", "P1", "B1"]
        ):
            continue
        _, c = restore(items["B0"] / "best.pt")
        a = get_data(c)
        gt = trimesh.Trimesh(a["vertices"], a["faces"], process=False)
        span = np.linspace(-1, 1, 96)
        xy = np.stack(np.meshgrid(span, span), -1).reshape(-1, 2)
        x = torch.tensor(
            np.c_[xy, np.zeros(len(xy))], dtype=torch.float32, requires_grad=True
        )
        truth = oracle(gt, x.detach().numpy(), sid).reshape(96, 96)
        fig = plt.figure(figsize=(10, 8.1))
        for j, mid in enumerate(["Reference", "B0", "D0", "L1"]):
            ax = fig.add_subplot(4, 4, j + 1, projection="3d")
            mesh = (
                gt
                if not j
                else trimesh.load_mesh(items[mid] / "mesh.ply")
                if (items[mid] / "mesh.ply").exists()
                else None
            )
            if mesh is not None:
                ax.plot_trisurf(
                    *mesh.vertices.T,
                    triangles=mesh.faces,
                    color="#66b6b0",
                    linewidth=0,
                    antialiased=False,
                )
            ax.set(
                xlim=(-1, 1),
                ylim=(-1, 1),
                zlim=(-1, 1),
                title=mid if mesh is not None else mid + " failed",
            )
            ax.set_box_aspect([1, 1, 1], zoom=1.25)
            ax.set_axis_off()
            if j:
                model, _ = restore(items[mid] / "best.pt")
                y = model(x)
                g = gradient(y, x).norm(dim=1).numpy().reshape(96, 96)
                pred = y.detach().numpy().reshape(96, 96)
            else:
                pred = truth
                h = 1e-3
                delta = np.eye(3) * h
                xx = x.detach().numpy()
                g = np.linalg.norm(
                    np.stack(
                        [
                            (oracle(gt, xx + d, sid) - oracle(gt, xx - d, sid))
                            / (2 * h)
                            for d in delta
                        ]
                    ),
                    axis=0,
                ).reshape(96, 96)
            for i, (image, cmap, low, high, label) in enumerate(
                [
                    (pred, "RdBu_r", -0.4, 0.4, "Signed distance"),
                    (abs(pred - truth), "magma", 0, 0.18, "Absolute error"),
                    (g, "viridis", 0, 2, "Gradient norm"),
                ]
            ):
                ax = fig.add_subplot(4, 4, 5 + 4 * i + j)
                im = ax.imshow(image, origin="lower", cmap=cmap, vmin=low, vmax=high)
                if i == 0 and pred.min() < 0 < pred.max():
                    ax.contour(pred, levels=[0], colors="black", linewidths=0.65)
                ax.set(xticks=[], yticks=[])
                if not j:
                    ax.set_ylabel(label)
                if j == 3:
                    fig.colorbar(im, ax=ax, shrink=0.74)
        save(fig, folder / f"field-{sid}.png")
        if sid == "37275":
            fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
            for ax, mid, title in zip(
                axes, ["D0", "P0", "P1"], ["Random", "FPS", "Geometry-aware FPS"]
            ):
                m, _ = restore(items[mid] / "best.pt")
                ax.scatter(*a["audit"][:, :2].T, s=0.15, color=BLUE, alpha=0.18)
                weight = (
                    m(torch.tensor([[0.3, 0.2, 0.0]]), True)[1]["weights"]
                    .numpy()
                    .ravel()
                )
                ax.scatter(
                    *m.p[:, :2].numpy().T, s=14 + 440 * weight, color=ORANGE, alpha=0.85
                )
                ax.scatter(0.3, 0.2, marker="x", color="black")
                ax.set(title=title, aspect="equal", xlim=(-1, 1), ylim=(-1, 1))
            save(fig, folder / "anchors.png")
    return worst


def converged_plots(conv_rows, multi_rows, folder):
    table = {r["model"]: r for r in summary(conv_rows)}
    order = [
        m
        for m in [
            "B0",
            "B1",
            "DF",
            "D0",
            "D1",
            "DC",
            "P0",
            "P1",
            "S1",
            "S2",
            "L1",
            "L2",
        ]
        if m in table
    ]
    if not order:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    colors = [
        "#555555"
        if m == "B0"
        else (
            ORANGE if m in ("D1", "DC") else (TEAL if m in ("P1", "S2", "L2") else BLUE)
        )
        for m in order
    ]
    axes[0].bar(order, [table[m]["mae"] for m in order], color=colors)
    axes[0].axhline(
        table["B0"]["mae"], color="#555555", ls="--", lw=0.9, label="B0 baseline"
    )
    axes[0].set(title="Held-out SDF MAE (lower is better)", ylabel="MAE")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].bar(order, [table[m]["iou"] for m in order], color=colors)
    axes[1].axhline(table["B0"]["iou"], color="#555555", ls="--", lw=0.9)
    axes[1].set(
        title="Volumetric occupancy IoU (higher is better)",
        ylabel="IoU",
        ylim=(0.45, 0.88),
    )
    axes[1].tick_params(axis="x", rotation=35)

    # Panel 3: Distance modulation & ORF routing locality (far mass vs learned scale spread)
    mod_models = [
        m
        for m in ["B1", "DF", "D0", "D1", "P0", "P1", "S1", "S2", "L1", "L2"]
        if m in table
    ]
    far_vals = [
        avg(
            [r["routing"] for r in conv_rows if r["model"] == m and "routing" in r],
            "far_mass",
        )
        for m in mod_models
    ]
    bar_cols = [TEAL if m in ("D1", "P1", "S2", "L2") else BLUE for m in mod_models]
    axes[2].bar(mod_models, far_vals, color=bar_cols)
    axes[2].set(
        title="Distant expert mass (> 0.5, lower is more local)",
        ylabel="Attention mass beyond d = 0.5",
    )
    axes[2].tick_params(axis="x", rotation=35)
    save(fig, folder / "converged_improvements.png")

    # Render converged field slice & mesh comparison on complex object 37275 if checkpoints exist
    items = {
        r["model"]: Path(r["output"])
        for r in conv_rows
        if r["id"] == "37275" and r["seed"] == 0
    }
    lineup = ["B0", "D1", "P1", "S2", "L2"]
    if all(m in items and (items[m] / "best.pt").exists() for m in lineup):
        import torch
        import trimesh

        from .data import oracle
        from .training import get_data, restore

        torch.set_num_threads(1)
        _, c = restore(items["B0"] / "best.pt")
        a = get_data(c)
        gt = trimesh.Trimesh(a["vertices"], a["faces"], process=False)
        span = np.linspace(-1, 1, 96)
        xy = np.stack(np.meshgrid(span, span), -1).reshape(-1, 2)
        x = torch.tensor(np.c_[xy, np.zeros(len(xy))], dtype=torch.float32)
        truth = oracle(gt, x.numpy(), "37275").reshape(96, 96)
        cols = ["Reference", *lineup]
        fig = plt.figure(figsize=(13.2, 6.2))
        for j, mid in enumerate(cols):
            ax = fig.add_subplot(3, len(cols), j + 1, projection="3d")
            mesh = (
                gt
                if j == 0
                else (
                    trimesh.load_mesh(items[mid] / "mesh.ply")
                    if (items[mid] / "mesh.ply").exists()
                    else None
                )
            )
            if mesh is not None:
                ax.plot_trisurf(
                    *mesh.vertices.T,
                    triangles=mesh.faces,
                    color="#66b6b0",
                    linewidth=0,
                    antialiased=False,
                )
            ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1), title=mid)
            ax.set_box_aspect([1, 1, 1], zoom=1.25)
            ax.set_axis_off()
            if j == 0:
                pred = truth
            else:
                with torch.no_grad():
                    model, _ = restore(items[mid] / "best.pt")
                    pred = model(x).numpy().reshape(96, 96)
            for i, (img, cmap, lo, hi, lbl) in enumerate(
                [
                    (pred, "RdBu_r", -0.4, 0.4, "Signed distance"),
                    (abs(pred - truth), "magma", 0.0, 0.12, "Absolute error"),
                ]
            ):
                ax2 = fig.add_subplot(3, len(cols), (i + 1) * len(cols) + j + 1)
                im = ax2.imshow(img, origin="lower", cmap=cmap, vmin=lo, vmax=hi)
                if i == 0 and pred.min() < 0 < pred.max():
                    ax2.contour(pred, levels=[0], colors="black", linewidths=0.65)
                ax2.set(xticks=[], yticks=[])
                if j == 0:
                    ax2.set_ylabel(lbl)
                if j == len(cols) - 1:
                    fig.colorbar(im, ax=ax2, shrink=0.75)
        save(fig, folder / "converged_field-37275.png")


def summarize(root: Path, output: Path):
    folder = output / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for name in [
        "reduced",
        "smoke",
        "timed",
        "development",
        "main",
        "converged_dev",
        "converged",
        "converged_multi",
    ]:
        runs = read(root, name).get("runs", [])
        if name == "main":
            # Combine the two matched cohorts without pooling their statistics.
            runs = read(root, "reduced").get("runs", []) + runs
        if not runs:
            continue
        table = summary(runs)
        write_csv(root / f"{name}_summary.csv", table)
        if name == "converged_multi":
            rows = [r for r in runs if r["status"] == "complete"]
            if rows:
                write_csv(root / "converged_paired.csv", paired(rows))
        if name == "reduced":
            write_csv(root / "by_category.csv", summary(runs, True))
            rows = [r for r in runs if r["status"] == "complete"]
            write_csv(root / "paired.csv", paired(rows))
            if rows and len(rows) == len(runs):
                tradeoffs(table, folder)
                abl = [
                    r
                    for r in read(root, "ablation").get("runs", [])
                    if r["status"] == "complete"
                ]
                diagnostics(rows, abl, folder)
                if Path(rows[0]["output"]).is_dir():
                    worst = geometry(rows, folder)
                    save_json(root / "examples.json", dict(worst_l1=worst))
    conv_rows = [
        r for r in read(root, "converged").get("runs", []) if r["status"] == "complete"
    ]
    multi_rows = [
        r
        for r in read(root, "converged_multi").get("runs", [])
        if r["status"] == "complete"
    ]
    if conv_rows:
        converged_plots(conv_rows, multi_rows, folder)
    export_tables(root, output)
    bench = read(root, "cpu_benchmark").get("rows", [])
    if bench:
        scale_plot(bench, folder)


def export_tables(root, output):
    """Render measured tables separately so a rerun preserves the written discussion."""
    text = [
        "# Measured results",
        "",
        "Each row averages seeds inside each shape before averaging shapes. SD denotes the sample standard deviation across shapes.",
        "",
    ]
    for label, name in [
        ("Thingi10K, converged 1,000-step comparison (12 models)", "converged"),
        (
            "Thingi10K, converged 3-seed comparison (separable and linear)",
            "converged_multi",
        ),
        ("Thingi10K, converged development selection", "converged_dev"),
        ("Thingi10K, fixed steps (300-step baseline)", "reduced"),
        ("ShapeNet, fixed steps", "main"),
        ("Thingi10K, nominal two seconds", "timed"),
        ("Analytic controls", "smoke"),
    ]:
        runs = read(root, name).get("runs", [])
        if not runs:
            continue
        text.extend(
            [
                "## " + label,
                "",
                "| Model | Shapes | Runs | Failed runs / meshes | MAE ± SD | IoU | Chamfer | F at 1% | Parameters | Seconds | Query µs |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in summary(runs):

            def fmt(key, row=r):
                return f"{row[key]:.5f}" if row.get(key) is not None else "NA"

            text.append(
                f"| {r['model']} | {r['shapes']} | {r['runs']} | {r['failed']} / {r['mesh_failed']} | {fmt('mae')} ± {fmt('mae_sd')} | {fmt('iou')} | {fmt('chamfer')} | {fmt('f01')} | {fmt('parameters').split('.')[0]} | {fmt('train_s')} | {fmt('latency_us')} |"
            )
        text.append("")
    ablation = read(root, "ablation").get("runs", [])
    if ablation:
        text.extend(
            [
                "## Development ablations",
                "",
                "| Run | Validation MAE | Chamfer | Train seconds |",
                "|---|---:|---:|---:|",
            ]
        )
        for r in ablation:
            if r["status"] == "complete":
                text.append(
                    f"| {r['key']} | {r['mae']:.5f} | {r.get('chamfer', 'NA')} | {r['train_s']:.2f} |"
                )
            else:
                text.append(f"| {r['key']} | {r['status']} | NA | NA |")
    (output / "tables.md").write_text("\n".join(text) + "\n")
    pilot = read(root, "cost").get("runs", [])
    if pilot:
        seconds = {
            r["model"]: r["train_s"] / r["steps"]
            for r in pilot
            if r["status"] == "complete"
        }
        plan = dict(
            hardware=read(root, "cpu_benchmark").get("environment"),
            max_total_gpu_hours=None,
            pilot_shape="37322",
            seconds_per_step_including_validation=seconds,
            fixed_steps=read(root, "reduced").get("config", {}).get("steps"),
            cohorts={"thingi10k": "reduced", "shapenet": "main"},
            blocked_datasets=read(root, "main").get("blocked", []),
            assumptions="The cost probe used eight steps with one validation under concurrent load. The course comparison uses equal fixed-step budgets.",
            status={
                name: dict(
                    total=len(rows),
                    completed=sum(r["status"] == "complete" for r in rows),
                    failed=sum(r["status"] == "failed" for r in rows),
                    pending=sum(r["status"] == "pending" for r in rows),
                )
                for name in [
                    "development",
                    "cost",
                    "reduced",
                    "timed",
                    "ablation",
                    "smoke",
                    "main",
                    "converged_dev",
                    "converged",
                    "converged_multi",
                ]
                if (rows := read(root, name).get("runs"))
            },
            shapenet="See main.json for admitted shapes and access status.",
        )
        save_json(root / "run_plan.json", plan)
