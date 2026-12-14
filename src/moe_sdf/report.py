"""Build tables and plots from per-run JSON and selected local checkpoints."""

import csv
import io
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import save_json
from .evidence import (
    CENTER_CLOCK_CONTRASTS,
    CENTER_CONTRASTS,
    CONTRASTS,
    CONTROL_CONTRASTS,
    REPLICATION_CONTRASTS,
    ROW_CONTRASTS,
    SUBSET_CONTRASTS,
    TIME_CONTRASTS,
    anchor_tables,
    as_bounded,
    avg,
    center_export_tables,
    center_labels,
    comparisons,
    deployment_fits,
    deployment_table,
    fitted_summary,
    grid_contrasts,
    grid_summary,
    group,
    inference_summary,
    learning_summary,
    matched_fits,
    packed_summary,
    rank_tables,
    routing_summary,
    row_budget_controls,
    sampler_summary,
    scale_summary,
    scaling_summary,
    selection_tables,
    sensitivity_table,
    subset_rows,
    summary,
    surface_contrasts,
    sweep_summary,
)
from .tuning import (
    ARMS,
    TUNED_CONTRASTS,
    design_sensitivity,
    normal_effect,
    tuning_table,
)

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
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    content = buf.getvalue()
    if not path.exists() or path.read_text(encoding="utf-8") != content:
        path.write_text(content, encoding="utf-8", newline="\n")


def paired(rows):
    rng = np.random.default_rng(41)
    results = []
    for ds, items in group(rows, "dataset").items():
        by_model = group(items, "model")
        for mid, runs in by_model.items():
            if mid == "B0" or "B0" not in by_model:
                continue
            matched = {}
            for a, b in matched_fits(items, mid, "B0"):
                if a.get("mae") is not None and b.get("mae") is not None:
                    matched.setdefault(a["id"], []).append((a["mae"], b["mae"]))
            # Preserve the archived operation and object order on the common seeds.
            diffs = [
                np.mean([a for a, _ in matched[sid]])
                - np.mean([b for _, b in matched[sid]])
                for sid in group(runs, "id")
                if sid in matched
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


STUDIES = [
    ("main", "Independent designs at 1,000 updates"),
    ("controls", "Follow-up controls on the 50 primary designs"),
    ("replication", "Replication on 20 new designs"),
    ("tuned_distance", "Distance supervision on 30 additional designs"),
    ("tuned_normal", "Distance and normal supervision on the same 30 designs"),
    ("centers", "Fixed and learned spatial centers on 20 additional designs"),
    ("row_budget", "Exact control at 128 query rows on the same 20 designs"),
    ("clock_distance", "Five seconds with tuned distance supervision"),
    ("clock_normal", "Five seconds with tuned normal supervision"),
    ("clock_centers", "Five-second fits at 512 anchors on the landmark subset"),
    ("subset", "Conditional experts and controls on the same ten designs"),
    ("matched_time", "Five-second fits on the ten-design subset"),
    ("kernel_dev", "Feature selection on the five development objects"),
    ("centers_dev", "Learned centers on the five development objects"),
    ("converged_multi", "Archive · 1,000 updates, three seeds"),
    ("converged", "Archive · 1,000 updates, seed 0"),
    ("converged_dev", "Archive · 1,000 updates, development sampler selection"),
    ("reduced", "Archive · 300 updates"),
    ("timed", "Archive · nominal two-second fits"),
    ("development", "Archive · 300 updates, development sampler selection"),
    ("smoke", "Analytic controls"),
]

PAIRS = {
    "main": CONTRASTS,
    "matched_time": TIME_CONTRASTS,
    "controls": CONTROL_CONTRASTS,
    "replication": REPLICATION_CONTRASTS,
    "tuned_distance": TUNED_CONTRASTS,
    "tuned_normal": TUNED_CONTRASTS,
    "clock_distance": TUNED_CONTRASTS,
    "clock_normal": TUNED_CONTRASTS,
    "centers": CENTER_CONTRASTS,
    "row_budget": ROW_CONTRASTS,
    "clock_centers": CENTER_CLOCK_CONTRASTS,
    "subset": SUBSET_CONTRASTS,
}


def summarize(root: Path, output: Path, *, archive_plots=False, examples=False):
    from .figures import design_plot, plot_study

    folder = output / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    names = [name for name, _ in STUDIES] + [
        "cost",
        "ablation",
        "dev_scale",
        "higher_k",
        "rank_budget",
        "sensitivity",
        "tuning_distance",
        "tuning_normal",
        "rates_distance",
        "rates_normal",
    ]
    data = {name: read(root, name) for name in names}
    all_rows = {name: d.get("runs", []) for name, d in data.items()}
    tables = {}
    primary = all_rows["main"]
    for name, _ in STUDIES:
        runs = all_rows[name]
        if not runs:
            continue
        if name == "subset":
            runs = subset_rows(primary, runs)
        if name == "centers":
            runs = center_labels(runs)
        if name == "row_budget":
            runs = row_budget_controls(all_rows["centers"], runs)
        table = summary(runs, extended=name in PAIRS or name == "kernel_dev")
        tables[name] = table
        write_csv(root / f"{name}_summary.csv", table)
        if name in ("reduced", "converged_multi"):
            completed = [r for r in runs if r["status"] == "complete"]
            file = "paired.csv" if name == "reduced" else "converged_paired.csv"
            write_csv(root / file, paired(completed))
        if name in PAIRS:
            comparison = comparisons(
                subset_rows(primary, runs) if name == "controls" else runs,
                PAIRS[name],
                projected=name in ("main", "subset", "matched_time"),
            )
            tables[name + "_paired"] = comparison
            write_csv(root / f"{name}_paired.csv", comparison)
    if primary:
        selection = selection_tables(primary + all_rows["replication"])
        for name, table in selection.items():
            write_csv(root / f"{name}.csv", table)
        tables.update(selection)
        tables.update(
            bounded=summary([as_bounded(r) for r in primary], extended=True),
            main_by_category=summary(primary, category=True, extended=True),
            sampling=sampler_summary(primary),
            routing=routing_summary(primary),
        )
        for key in ("bounded", "main_by_category", "sampling", "routing"):
            write_csv(root / f"{key}.csv", tables[key])
        write_csv(
            root / "main_by_design.csv",
            [
                dict(
                    id=sid,
                    **{
                        key: row[key]
                        for key in (
                            "model",
                            "runs",
                            "mesh_failed",
                            "mae",
                            "near_mae",
                            "far_mae",
                            "iou",
                            "chamfer",
                            "f01",
                            "closed",
                            "train_s",
                        )
                    },
                )
                for sid, items in group(primary, "id").items()
                for row in summary(items, extended=True)
            ],
        )
    if all_rows["reduced"]:
        write_csv(root / "by_category.csv", summary(all_rows["reduced"], True))
    if all_rows["dev_scale"]:
        tables["scale"] = scale_summary(all_rows["kernel_dev"], all_rows["dev_scale"])
        write_csv(root / "dev_scale_summary.csv", tables["scale"])
    if all_rows["sensitivity"]:
        tables["sensitivity"] = sensitivity_table(
            all_rows["sensitivity"], data["sensitivity"]["config"]
        )
        write_csv(root / "sensitivity_summary.csv", tables["sensitivity"])
    if all(all_rows[prefix + arm] for prefix in ("tuning_", "rates_") for arm in ARMS):
        development = {
            arm: all_rows["tuning_" + arm] + all_rows["rates_" + arm] for arm in ARMS
        }
        tables["tuning"] = tuning_table(development)
        write_csv(root / "tuning.csv", tables["tuning"])
        mapping = read(Path("manifests"), "thingi10k_confirm")["previous_designs"]
        write_csv(
            root / "tuning_by_design.csv", design_sensitivity(development, mapping)
        )
    if all(all_rows["tuned_" + arm] for arm in ARMS):
        tables["normal_effect"] = normal_effect(
            all_rows["tuned_distance"], all_rows["tuned_normal"]
        )
        write_csv(root / "normal_effect.csv", tables["normal_effect"])
    if all(all_rows["clock_" + arm] for arm in ARMS):
        tables["clock_effect"] = normal_effect(
            all_rows["clock_distance"], all_rows["clock_normal"]
        )
        write_csv(root / "clock_effect.csv", tables["clock_effect"])
    if all_rows["controls"]:
        tables["controls_bounded"] = summary(
            [as_bounded(r) for r in all_rows["controls"]], extended=True
        )
        tables["controls_routing"] = routing_summary(all_rows["controls"])
        for key in ("controls_bounded", "controls_routing"):
            write_csv(root / f"{key}.csv", tables[key])
    packed = read(root, "packed_export").get("rows")
    if packed:
        tables["packed_export"] = packed_summary(packed)
        tables["packed_metrics"] = summary(packed)[0]
        write_csv(root / "packed_export_summary.csv", tables["packed_export"])
    center_exports = read(root, "centers_export").get("rows")
    if center_exports:
        for name, rows in center_export_tables(center_exports).items():
            tables[name] = rows
            write_csv(root / f"{name}.csv", rows)
    if all_rows["higher_k"]:
        extra = anchor_tables(primary, all_rows["higher_k"])
        if all_rows["rank_budget"]:
            extra.update(rank_tables(all_rows["higher_k"], all_rows["rank_budget"]))
        for name, rows in extra.items():
            tables[name.removesuffix("_summary")] = rows
            write_csv(root / f"{name}.csv", rows)
    for key, aggregate in (
        ("resolution", grid_summary),
        ("normal_resolution", grid_summary),
        ("centers_resolution", grid_summary),
        ("box_grid", grid_summary),
        ("frozen_features", sweep_summary),
    ):
        rows = read(root, key).get("rows", [])
        if rows:
            tables[key] = aggregate(rows)
            write_csv(root / f"{key}_summary.csv", tables[key])
            if key in ("resolution", "normal_resolution", "centers_resolution"):
                write_csv(root / f"{key}_paired.csv", grid_contrasts(rows))
            if key in ("normal_resolution", "centers_resolution"):
                pairs = (
                    TUNED_CONTRASTS
                    if key == "normal_resolution"
                    else CENTER_CLOCK_CONTRASTS
                )
                write_csv(root / f"{key}_models.csv", surface_contrasts(rows, pairs))
    histories = read(root, "training_history")
    if histories and all_rows["matched_time"]:
        tables["learning"] = learning_summary(
            primary, all_rows["matched_time"], histories, all_rows["controls"]
        )
        write_csv(root / "learning.csv", tables["learning"])
    timings = read(root, "inference")
    dense = read(root, "dense_inference")
    capacities = [read(root, f"rank{rank}") for rank in (256, 512)]
    if timings and all(capacities):
        timings_by_rank = [
            dict(rank=study["config"]["rank"], **row)
            for study in (timings, *capacities)
            for row in study["rows"]
            if row["k"] == 512 and row["model"] in ("S1", "L3", "L3P")
        ]
        tables["capacity_timings"] = timings_by_rank
        write_csv(
            root / "rank_inference.csv", inference_summary(timings_by_rank, ranked=True)
        )
    if timings:
        tables["timings"] = timings["rows"] + dense.get("rows", [])
        write_csv(root / "inference_summary.csv", inference_summary(tables["timings"]))
        tables["scaling"] = scaling_summary(tables["timings"])
        write_csv(root / "scaling.csv", tables["scaling"])
    fitted = read(root, "fitted_inference")
    if fitted:
        tables["fitted"] = fitted_summary(fitted["rows"])
        write_csv(root / "fitted_inference_summary.csv", tables["fitted"])
        if all_rows["centers"] and center_exports:
            tables["deployment"] = deployment_table(
                deployment_fits(all_rows["centers"], all_rows["row_budget"]),
                center_exports,
                tables["fitted"],
            )
            write_csv(root / "deployment.csv", tables["deployment"])
    plot_study(tables, folder)
    if primary:
        design_plot(primary, folder / "designs.png")
    if examples and primary:
        from .examples import render_examples

        render_examples(primary, root, folder)
    if archive_plots:
        render_archives(root, all_rows, tables, folder)
    export_tables(output, tables, all_rows["ablation"])
    if primary:
        plan = ledger(data, all_rows, timings, dense)
        if fitted:
            plan["timing_rows"]["fitted_inference"] = len(fitted["rows"])
        for bench in capacities:
            if bench:
                plan["timing_rows"][f"rank{bench['config']['rank']}"] = len(
                    bench["rows"]
                )
        plan["frozen_evaluations"] = {
            name: dict(
                rows=len(items),
                extraction_failures=sum("mesh_failure" in r for r in items),
            )
            for name in (
                "resolution",
                "normal_resolution",
                "centers_resolution",
                "box_grid",
                "frozen_features",
                "packed_export",
                "centers_export",
            )
            if (items := read(root, name).get("rows"))
        }
        save_json(root / "run_plan.json", plan)
    return tables


def render_archives(root, all_rows, tables, folder):
    rows = all_rows["reduced"]
    if rows and all(r["status"] == "complete" for r in rows):
        tradeoffs(tables["reduced"], folder)
        diagnostics(
            rows, [r for r in all_rows["ablation"] if r["status"] == "complete"], folder
        )
        if Path(rows[0]["output"]).is_dir():
            worst = geometry(rows, folder)
            save_json(root / "examples.json", dict(worst_l1=worst))
    conv = [r for r in all_rows["converged"] if r["status"] == "complete"]
    multi = [r for r in all_rows["converged_multi"] if r["status"] == "complete"]
    if conv:
        converged_plots(conv, multi, folder)
    bench = read(root, "cpu_benchmark").get("rows", [])
    if bench:
        scale_plot(bench, folder)


def ledger(data, all_rows, timings, dense):
    plan = dict(
        hardware=timings.get("environment"),
        max_total_gpu_hours=data["main"]["config"].get("max_total_gpu_hours"),
        primary=dict(
            dataset="thingi10k_confirm",
            source="main",
            steps=data["main"]["config"]["steps"],
            design="One file per Thing ID. Each band has ten designs. Average seeds within design.",
            role="Test queries on independently fitted objects.",
        ),
        subset="The first two entries of each confirmation band, paired to the same main rows.",
        cost_probe=dict(
            shape="37322",
            scope="Archived eight-step probe with one validation under concurrent load.",
            seconds_per_step={
                r["model"]: r["train_s"] / r["steps"]
                for r in all_rows["cost"]
                if r["status"] == "complete"
            },
        ),
        status={},
        timing_rows={
            name: len(obj.get("rows", []))
            for name, obj in (("inference", timings), ("dense_inference", dense))
        },
    )
    for name, rows in all_rows.items():
        if not rows:
            continue
        valid = [r for r in rows if r["status"] == "complete"]
        plan["status"][name] = dict(
            total=len(rows),
            completed=len(valid),
            failed=sum(r["status"] == "failed" for r in rows),
            pending=sum(r["status"] == "pending" for r in rows),
            mesh_failures=sum("mesh_failure" in r for r in valid),
            shapes=len({r["id"] for r in valid}),
            seeds=sorted({r["seed"] for r in valid}),
            steps=sorted({r["steps"] for r in valid}),
            summed_training_seconds=sum(r["train_s"] for r in valid),
        )
    return plan


def fmt(value, digits=5):
    return "—" if value is None else f"{value:.{digits}f}"


def export_tables(output, tables, ablation):
    """Write measured tables without modifying the research discussion."""
    text = [
        "# Measured results",
        "",
        "Each design receives equal weight after averaging its seeds. SD is the sample standard deviation across designs or, for the archives, files. Distances use normalized coordinates. A dash marks an unavailable value.",
        "",
        "Extraction failures count toward the closed-surface denominator. Chamfer and F-score use successful extractions. Training times include validation and may reflect parallel load. Use the dedicated inference benchmark for latency.",
        "",
    ]
    for name, label in [
        STUDIES[0],
        ("bounded", "Same fits with a box lower bound"),
        *STUDIES[1:],
    ]:
        runs = tables.get(name)
        if not runs:
            continue
        text.extend(["## " + label, ""])
        if name == "subset":
            text.extend(
                [
                    "Shared models reuse the corresponding primary rows. Only the five additional models required extra training.",
                    "",
                ]
            )
        if name == "bounded":
            text.extend(
                [
                    "The projection uses three input half-extents per object. It adds no optimizer steps.",
                    "",
                ]
            )
        if name == "controls":
            text.extend(
                [
                    "The three new controls share the primary budget. Their contrasts reuse the corresponding original S0, S1 and S2 fits.",
                    "",
                ]
            )
        if name == "replication":
            text.extend(
                [
                    "The separate replication excludes all preceding design IDs. These estimates are never pooled with the first 50.",
                    "",
                ]
            )
        if name == "centers":
            text.extend(
                [
                    "The number after @ is the anchor count. L3 keeps its spatial centers fixed. L4 starts identically and fits the center coordinates. Each cache has 128 rows. B0 has no anchors and is shared by both comparisons.",
                    "",
                ]
            )
        if name == "row_budget":
            text.extend(
                [
                    "This post hoc comparison adds only S3 at 128 anchors. The two 512-anchor caches also evaluate 128 rows. Other results reuse the landmark cohort. The number after @ denotes surface anchors.",
                    "",
                ]
            )
        if name in ("tuned_distance", "tuned_normal"):
            text.extend(
                [
                    "These fits use rates selected by development validation for each model and loss. The normal arm adds 64 oriented surface samples per update. Both arms have the same distance and Eikonal draws.",
                    "",
                ]
            )
        if name == "converged_multi":
            text.extend(
                [
                    "The historical main split has ten files from three designs. Its seed-0 records overlap the single-seed study. These archives are separate from the independent-design comparison.",
                    "",
                ]
            )
        text.extend(
            [
                "| Model | Objects | Fits | Failed fits / extractions | Closed | MAE ± SD | IoU | Chamfer | F at 1% | Parameters | Train s |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in runs:
            text.append(
                f"| {r['model']} | {r['shapes']} | {r['runs']} | {r['failed']} / {r['mesh_failed']} | {r.get('closed', '—')} | "
                f"{fmt(r['mae'])} ± {fmt(r['mae_sd'])} | {fmt(r['iou'], 4)} | {fmt(r['chamfer'])} | {fmt(r['f01'], 4)} | {fmt(r['parameters'], 0)} | {fmt(r['train_s'], 2)} |"
            )
        text.append("")
        if name in PAIRS:
            text.extend(
                [
                    "### Paired changes in raw MAE",
                    "",
                    "Differences are model minus reference. Lower values favor the model. The intervals use 5,000 paired bootstrap draws within face-count bands. Wins, ties and losses count seed-averaged designs.",
                    "",
                    "| Model | Reference | Pairs | Designs | Difference | 95% interval | W / T / L |",
                    "|---|---|---:|---:|---:|---:|---:|",
                ]
            )
            for r in tables.get(name + "_paired", []):
                if r["variant"] == "raw" and r["metric"] == "mae":
                    text.append(
                        f"| {r['model']} | {r['reference']} | {r['pairs']} | {r['shapes']} | {r['delta']:+.6f} | [{r['low']:+.6f}, {r['high']:+.6f}] | {r['wins']} / {r['ties']} / {r['losses']} |"
                    )
            text.append("")
        if name == "replication" and tables.get("selection_summary"):
            text.extend(
                [
                    "### Validation choice between two fitted models",
                    "",
                    "For each seed, keep the lower validation MAE of S1 or S2 and evaluate that checkpoint. Training time sums both fits. This exploratory rule is separate from the single-fit comparisons.",
                    "",
                    "| Designs | Chose S1 / S2 | Test MAE ± SD | IoU | Chamfer | Closed | Train s |",
                    "|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for r in tables["selection_summary"]:
                text.append(
                    f"| {r['designs']} | {r['selected_s1']} / {r['selected_s2']} | {fmt(r['mae'])} ± {fmt(r['mae_sd'])} | {fmt(r['iou'], 4)} | {fmt(r['chamfer'])} | {r['closed']} / {r['decisions']} | {fmt(r['train_s'], 2)} |"
                )
            text.append("")
        if name == "tuned_normal" and "normal_effect" in tables:
            text.extend(
                [
                    "### Paired effect of normal supervision with retuning",
                    "",
                    "Differences are normal supervision minus distance supervision for the same model, design and seed.",
                    "",
                    "| Model | Matched fits | MAE difference | 95% interval | Wins |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for r in tables["normal_effect"]:
                if r["metric"] == "mae":
                    text.append(
                        f"| {r['model'].split('@')[0]} | {r['pairs']} | {r['delta']:+.6f} | [{r['low']:+.6f}, {r['high']:+.6f}] | {r['wins']} |"
                    )
            text.append("")
    if "sensitivity" in tables:
        text.extend(
            [
                "## Development sensitivity with the normal objective",
                "",
                "Every row uses the same five development files and three seeds. Differences use the refitted default for the same model, file and seed. Lower validation MAE is better. The zero-weight sampler returns unrelaxed farthest points.",
                "",
                "| Model | Factor | Setting | Validation MAE ± SD | Mean change | Wins / ties | Failed meshes |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in tables["sensitivity"]:
            setting = "—" if r["setting"] is None else str(r["setting"])
            text.append(
                f"| {r['model']} | {r['factor']} | {setting} | {r['val_mae']:.6f} ± {r['val_mae_sd']:.6f} | {r['delta']:+.6f} | {r['wins']} / {r['ties']} | {r['mesh_failures']} |"
            )
        text.append("")
    if "tuning" in tables:
        text.extend(
            [
                "## Development selection for the 30-design comparison",
                "",
                "All 48 cells use five development files and three seeds. The selected rate minimizes the mean validation MAE within its model and supervision arm.",
                "",
                "| Supervision | Model | Base rate | Validation MAE ± SD | Failed extractions | Selected |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for r in tables["tuning"]:
            text.append(
                f"| {r['arm']} | {r['model']} | {r['lr']:.3f} | {r['val_mae']:.6f} ± {r['val_mae_sd']:.6f} | {r['mesh_failed']} | {'Yes' if r['selected'] else ''} |"
            )
        text.append("")
    if "packed_export" in tables:
        text.extend(
            [
                "## Packed L3 deployment",
                "",
                "Values and derivatives compare two ways to execute each of the same 150 L3 fits. The last two rows compare the packed path with the explicit finite kernel in FP64.",
                "",
                "| Comparison | Components | Mean absolute difference | Maximum | Outside tolerance |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for r in tables["packed_export"]:
            text.append(
                f"| {r['comparison']} | {r['count']} | {r['mean']:.3g} | {r['maximum']:.3g} | {r['misses']} |"
            )
        text.append("")
    if "centers_export_summary" in tables:
        text.extend(
            [
                "## Landmark deployment on the final 20 designs",
                "",
                "Displacement is the mean Euclidean distance from the original Sobol locations. Occupancy counts compare the packed and reference predictions on the same uniform probes.",
                "",
                "| Packed field | Anchors | Feature rows | Fits | Hot state (B) | MAE | Displacement | Occupancy changes |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in tables["centers_export_summary"]:
            text.append(
                f"| {r['model']} | {r['k']} | {r['rank']} | {r['fits']} | {r['hot_bytes']} | {fmt(r['packed_mae'])} | {fmt(r['mean_displacement'])} | {r['volume_flips']} |"
            )
        text.append("")
    if "fitted" in tables:
        text.extend(
            [
                "## Timing trained fields on the same test coordinates",
                "",
                "Each entry is the median across 20 designs for a seed-0 checkpoint. Speedup is the median of paired S3 latency divided by packed latency at the same anchor count. The last column counts designs with lower latency than S3.",
                "",
                "| Field | Batch | Gradient | Preparation (µs) | Median (µs) | P95 (µs) | M points/s | Speedup | Faster |",
                "|---|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in tables["fitted"]:
            text.append(
                f"| {r['model']} | {r['batch']} | {'Yes' if r['gradient'] else 'No'} | {r['build_s'] * 1e6:.1f} | {r['median_s'] * 1e6:.1f} | {r['p95_s'] * 1e6:.1f} | {r['points_s'] / 1e6:.3f} | {fmt(r['paired_speedup'], 2)} | {fmt(r['faster'], 0)} |"
            )
        text.append("")
    if "box_grid" in tables:
        text.extend(
            [
                "## Padded grid on all primary fits",
                "",
                "This exploratory extraction uses the box bound with the same number of samples, changing the spacing along each axis. The field scores are identical to those of the box projection.",
                "",
                "| Model | Fits | Failed | Closed | Chamfer | F at 1% | Oriented normals |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in tables["box_grid"]:
            text.append(
                f"| {r['model']} | {r['runs']} | {r['failed']} | {r['closed']} | {fmt(r['chamfer'])} | {fmt(r['f01'], 4)} | {fmt(r['oriented'], 4)} |"
            )
        text.append("")
    if "higher_k" in tables:
        text.extend(
            [
                "## Larger expert sets on the same ten designs",
                "",
                "The suffix gives the number of anchors. The 64-anchor rows reuse the primary fits. Hot state counts the tensors required by each packed or cached query.",
                "",
                "| Model | Fits | MAE ± SD | IoU | Chamfer | Train s | Full state (B) | Hot state (B) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in tables["higher_k"]:
            text.append(
                f"| {r['model']} | {r['runs']} | {fmt(r['mae'])} ± {fmt(r['mae_sd'])} | {fmt(r['iou'], 4)} | {fmt(r['chamfer'])} | {fmt(r['train_s'], 2)} | {fmt(r['state_bytes'], 0)} | {fmt(r['packed_bytes'] or r['export_bytes'], 0)} |"
            )
        text.append("")
    if "rank_budget" in tables:
        text.extend(
            [
                "## Larger feature maps at 512 anchors",
                "",
                "Here the suffix after L3 is the feature rank. S1 uses exact softmax. Each row has the same ten designs and three seeds. Each new rank has its own training runs. The separate timing study repeats the S1 reference alongside each rank.",
                "",
                "| Model | Fits | MAE ± SD | IoU | Chamfer | Train s | Hot state (B) |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in tables["rank_budget"]:
            text.append(
                f"| {r['model']} | {r['runs']} | {fmt(r['mae'])} ± {fmt(r['mae_sd'])} | {fmt(r['iou'], 4)} | {fmt(r['chamfer'])} | {fmt(r['train_s'], 2)} | {fmt(r['packed_bytes'] or r['export_bytes'], 0)} |"
            )
        text.append("")
    for key, label in (
        ("resolution", "Surface resolution on the ten primary designs"),
        (
            "normal_resolution",
            "Surface resolution on the 30 normal-supervision designs",
        ),
        ("centers_resolution", "Surface resolution on the 20 landmark designs"),
    ):
        if key not in tables:
            continue
        text.extend(
            [
                "## " + label,
                "",
                "| Model | Field | Grid | Samples per surface | Fits | Failed | Closed | Chamfer | F at 1% |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in tables[key]:
            text.append(
                f"| {r['model']} | {r['variant']} | {r['resolution']}³ | {r['samples']} | {r['runs']} | {r['failed']} | {r['closed']} | {fmt(r['chamfer'])} | {fmt(r['f01'], 4)} |"
            )
        text.append("")
    if ablation:
        text += [
            "## Archive · development ablations",
            "",
            "| Run | Validation MAE | Chamfer | Train s |",
            "|---|---:|---:|---:|",
        ]
        for r in ablation:
            text.append(
                f"| {r['key']} | {fmt(r.get('mae')) if r['status'] == 'complete' else r['status']} | {fmt(r.get('chamfer'))} | {fmt(r.get('train_s'), 2)} |"
            )
    (output / "tables.md").write_text(
        "\n".join(text).rstrip() + "\n", encoding="utf-8", newline="\n"
    )
