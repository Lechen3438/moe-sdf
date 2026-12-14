"""Plots derived solely from the published design-level evidence."""

from contextlib import contextmanager

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

INK = "#142D41"
BLUE = "#265B91"
TEAL = "#007A6D"
GOLD = "#BF571F"
MUTE = "#536A79"
PALE = "#DDE7EB"
VIOLET = "#784A93"
FAMILY = {
    "B0": INK,
    "BM": MUTE,
    "S1": BLUE,
    "S2": VIOLET,
    "S3": "#BB425A",
    "SF": "#798D38",
    "L2": GOLD,
    "L3": TEAL,
    "L3P": "#693A89",
    "L4": VIOLET,
}
NAMES = {
    "B0": "Regular MLP",
    "BM": "Matched MLP",
    "S0": "Content only",
    "SNoPlane": "No tangent",
    "SFix": "Fixed scale",
    "SR": "Random anchors",
    "SF": "Farthest points",
    "S1": "Shared scale",
    "S2": "Spacing start",
    "S3": "Equal start",
    "L1": "IID features",
    "L1O": "Orthogonal",
    "L2I": "Local + IID",
    "L2": "Local + orthogonal",
    "L3": "Spatial landmarks",
}


def color(mid):
    return FAMILY.get(mid, BLUE if mid[0] == "S" else GOLD)


@contextmanager
def sheet(path, rows, cols, size, **kw):
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.4,
            "axes.labelcolor": MUTE,
            "xtick.color": MUTE,
            "ytick.color": INK,
            "text.color": INK,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.axisbelow": True,
            "axes.titlepad": 11,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    ):
        fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False, **kw)
        yield fig, axes.ravel()
        fig.savefig(
            path, dpi=170, bbox_inches="tight", pad_inches=0.16, facecolor="white"
        )
        plt.close(fig)


def tidy(ax, title, horizontal=False):
    ax.set_title(title, fontsize=11)
    ax.grid(axis="x" if horizontal else "y", color=PALE, lw=0.8)
    if horizontal:
        ax.xaxis.set_major_locator(MaxNLocator(5))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(5))


def common_key(fig, handles, columns=3, y=1.02):
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        frameon=False,
        ncol=columns,
        fontsize=9.5,
        columnspacing=1.8,
        handletextpad=0.55,
    )


def headline(tables, path):
    rows = {
        r["model"]: r for r in tables["main"] + tables.get("controls", []) if r["runs"]
    }
    box = {
        r["model"]: r
        for r in tables["bounded"] + tables.get("controls_bounded", [])
        if r["runs"]
    }
    models = [m for m in NAMES if m in rows and m in box]
    if not models:
        return
    with sheet(path, 1, 3, (10.7, 5.9), sharey=True) as (fig, axes):
        fig.subplots_adjust(wspace=0.21, left=0.14, right=0.98, bottom=0.1, top=0.87)
        y = np.arange(len(models))[::-1]
        for idx, (ax, key, mul, title) in enumerate(
            zip(
                axes,
                ["mae", "iou", "closed_rate"],
                [1000, 100, 100],
                [
                    "Distance MAE × 1,000  ↓",
                    "Volume IoU (%)  ↑",
                    "Closed meshes (%)  ↑",
                ],
            )
        ):
            tidy(ax, title, True)
            for j, mid in zip(y, models):
                a, b = rows[mid][key] * mul, box[mid][key] * mul
                if mid in ("L3", "S3"):
                    ax.axhspan(
                        j - 0.39,
                        j + 0.39,
                        color="#E6F3F0" if mid == "L3" else "#ECF2FB",
                        zorder=-2,
                    )
                ax.plot((a, b), (j, j), c="#A0B4BD", lw=1.6, zorder=1)
                ax.scatter(
                    a,
                    j,
                    color={"B": INK, "S": BLUE, "L": GOLD}[mid[0]]
                    if mid != "L3"
                    else TEAL,
                    s=41,
                    zorder=3,
                    edgecolor="white",
                    linewidth=0.65,
                )
                ax.scatter(b, j, s=40, marker="|", linewidth=1.65, color=INK, zorder=4)
            ax.set_ylim(-0.7, len(models) - 0.3)
            ax.margins(x=0.09)
            if idx == 2:
                ax.set_xlim(-3, 104)
                ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_yticks(y, [f"{m}   {NAMES[m]}" for m in models], ha="right")
        common_key(
            fig,
            [
                Line2D([], [], ls="", marker="o", color=INK, label="Regular field"),
                Line2D([], [], ls="", marker="o", color=BLUE, label="Exact attention"),
                Line2D([], [], ls="", marker="o", color=GOLD, label="Random features"),
                Line2D([], [], ls="", marker="o", color=TEAL, label="Landmarks"),
                Line2D(
                    [],
                    [],
                    ls="",
                    marker="|",
                    ms=9,
                    mew=1.6,
                    color=INK,
                    label="With box bound",
                ),
            ],
            5,
            0.97,
        )


def forest(tables, path):
    labels = [
        ("S1", "B0", "Exact vs regular"),
        ("S2", "S1", "Adaptive vs shared"),
        ("S1", "S0", "Distance gate"),
        ("SF", "SR", "Farthest vs random"),
        ("S1", "SF", "Medoid relaxation"),
        ("L1O", "L1", "Orthogonal, shared"),
        ("L2", "L2I", "Orthogonal, adaptive"),
        ("L3", "L1O", "Spatial landmarks"),
        ("L3", "L2", "Two cache designs"),
        ("L3", "S1", "Landmarks vs exact"),
    ]
    rows = {
        (r["model"], r["reference"], r["metric"]): r
        for r in tables["main_paired"]
        if r["variant"] == "raw"
    }
    labels = [
        (a, b, k)
        for a, b, k in labels
        if (a, b, "mae") in rows and (a, b, "iou") in rows
    ]
    if not labels:
        return
    with sheet(path, 1, 2, (10.3, 4.9), sharey=True) as (fig, axes):
        fig.subplots_adjust(wspace=0.15, left=0.28, right=0.98, bottom=0.14, top=0.9)
        y = np.arange(len(labels))[::-1]
        for ax, key, mul, title, xlabel in zip(
            axes,
            ["mae", "iou"],
            [1000, 100],
            ["Change in MAE × 1,000", "Change in volume IoU (points)"],
            ["← Lower favors first model", "Higher favors first model →"],
        ):
            tidy(ax, title, True)
            ax.axvline(0, lw=1.2, color=INK, zorder=1)
            for j, (a, b, _) in zip(y, labels):
                r = rows[a, b, key]
                c = (
                    MUTE
                    if r["low"] <= 0 <= r["high"]
                    else TEAL
                    if ((r["delta"] < 0) == (key == "mae"))
                    else GOLD
                )
                ax.plot(
                    [mul * r["low"], mul * r["high"]],
                    [j, j],
                    color=c,
                    lw=2.1,
                    solid_capstyle="round",
                )
                ax.scatter(
                    mul * r["delta"],
                    j,
                    color=c,
                    s=41,
                    zorder=3,
                    edgecolor="white",
                    lw=0.75,
                )
            ax.set_yticks(y, [f"{k}    {a} − {b}" for a, b, k in labels])
            ax.set_ylim(-0.7, len(labels) - 0.3)
            ax.set_xlabel(xlabel, labelpad=8)
        common_key(
            fig,
            [
                Line2D([], [], marker="o", color=c, label=txt)
                for txt, c in (
                    ("Improvement", TEAL),
                    ("Interval includes zero", MUTE),
                    ("Regression", GOLD),
                )
            ],
            3,
            0.99,
        )


def feature_plot(rows, path):
    with sheet(path, 1, 3, (11, 3.7)) as (fig, axes):
        fig.subplots_adjust(wspace=0.3, top=0.87)
        for ax, key, title in zip(
            axes,
            ["mae", "tv", "grad_l2"],
            ["Field gap (MAE)", "Attention total variation", "Mean gradient L2 gap"],
        ):
            tidy(ax, title)
            for kind, txt, c, line in (
                ("iid", "IID", INK, "o-"),
                ("orf", "Orthogonal", GOLD, "s--"),
                ("landmark", "Spatial landmarks", TEAL, "D-"),
            ):
                cell = sorted(
                    [r for r in rows if r["feature"] == kind], key=lambda r: r["rank"]
                )
                ax.plot(
                    [r["rank"] for r in cell],
                    [r[key] for r in cell],
                    line,
                    c=c,
                    label=txt,
                    ms=4,
                    lw=1.8,
                )
            log_ticks(ax, [32, 64, 128, 256, 512], "Feature rank R")
        common_key(fig, axes[0].get_legend_handles_labels()[0])


def log_ticks(ax, ticks, label):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, [f"{x:,}" for x in ticks])
    ax.set_xlabel(label, labelpad=6)
    ax.tick_params(axis="x", labelsize=8.5)


def selection_plot(tables, path):
    sample = {r["model"]: r for r in tables["sampling"]}
    routing = {r["model"]: r for r in tables["routing"]}
    raw = {r["model"]: r for r in tables["main"]}
    sel = ["SR", "SF", "S1"]
    if not all(m in sample for m in sel):
        return
    with sheet(path, 1, 3, (11, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.25]}) as (
        fig,
        axes,
    ):
        fig.subplots_adjust(wspace=0.32)
        x = np.arange(len(sel))
        for ax in axes[:2]:
            ax.set_xticks(x, ["Random", "FPS", "CVT"])
        tidy(axes[0], "Distance to nearest anchor")
        for k, shift, c, label in [
            ("mean", -0.18, BLUE, "Mean"),
            ("p95", 0.18, "#80B9BC", "95th percentile"),
        ]:
            axes[0].bar(
                x + shift, [sample[m][k] for m in sel], width=0.34, color=c, label=label
            )
        axes[0].set_ylim(0, max(sample[m]["p95"] for m in sel) * 1.32)
        axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
        tidy(axes[1], "Test MAE × 1,000")
        for j, mid in enumerate(sel):
            v = raw[mid]["mae"] * 1000
            axes[1].bar(j, v, width=0.62, color=[MUTE, BLUE, TEAL][j])
            axes[1].text(j, v * 1.035, f"{v:.2f}", ha="center", fontsize=9)
        axes[1].set_ylim(0, max(raw[m]["mae"] for m in sel) * 1190)
        ax = axes[2]
        tidy(ax, "Expert mass by distance", True)
        order = [m for m in ("S0", "S1", "S2", "L1", "L1O", "L2", "L3") if m in routing]
        y = np.arange(len(order))[::-1]
        bottom = np.zeros(len(order))
        for k, c, label in [
            ("near_mass", TEAL, "≤ 0.2"),
            ("mid_mass", "#96C1D3", "0.2–0.5"),
            ("far_mass", GOLD, "> 0.5"),
        ]:
            v = np.array([routing[m][k] for m in order]) * 100
            ax.barh(y, v, left=bottom, color=c, height=0.66, label=label)
            bottom += v
        ax.set_yticks(y, order)
        ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.set_xlim(0, 100)
        ax.legend(
            ncol=3,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.09),
            fontsize=8.2,
            handlelength=1.0,
            columnspacing=0.8,
            frameon=False,
        )


def scale_plot(rows, path):
    with sheet(path, 1, 3, (11, 3.5)) as (fig, axes):
        fig.subplots_adjust(wspace=0.3, top=0.87)
        for ax, key, title, mul in zip(
            axes,
            ["mae", "train_s", "state_bytes"],
            ["Validation MAE × 1,000", "Training time (s)", "Full field state (kB)"],
            [1000, 1, 0.001],
        ):
            tidy(ax, title)
            for mid, label in (("S1", "Exact S1"), ("L3", "Cached L3")):
                cell = [r for r in rows if r["model"] == mid]
                ax.plot(
                    [r["k"] for r in cell],
                    [r[key] * mul for r in cell],
                    "o-" if mid == "S1" else "s--",
                    color=color(mid),
                    label=label,
                    lw=1.8,
                    ms=4,
                )
            log_ticks(ax, [32, 64, 128, 256, 512], "Anchor count K")
            if key == "state_bytes":
                export = [r for r in rows if r["model"] == "L3"]
                ax.plot(
                    [r["k"] for r in export],
                    [r["export_bytes"] * 0.001 for r in export],
                    ":",
                    label="L3 export",
                    c=INK,
                    lw=2,
                )
        common_key(fig, axes[-1].get_legend_handles_labels()[0])


def timing_plot(rows, path):
    panels = [
        ("median_s", 1, False, 1e6, "One query (µs)"),
        ("points_s", 1024, False, 1e-6, "1,024 queries (M points/s)"),
        ("points_s", 65536, False, 1e-6, "65,536 queries (M points/s)"),
        ("build_s", 1, False, 1e3, "Prepare keys or cache (ms)"),
        ("points_s", 1024, True, 1e-6, "Spatial gradients (M points/s)"),
        ("hot_bytes", 1, False, 0.001, "Frozen tensor state (kB)"),
        ("rss_peak", 1024, False, 1e-6, "Process peak RSS (MB)"),
        ("rss_delta", 1024, False, 1e-6, "Sampled extra RSS (MB)"),
        ("load_s", 1, False, 1e3, "Snapshot load (ms)"),
    ]
    with sheet(path, 3, 3, (11.8, 8.9)) as (fig, axes):
        fig.subplots_adjust(wspace=0.3, hspace=0.62, top=0.94)
        for ax, (metric, batch, gradient, mul, title) in zip(axes, panels):
            tidy(ax, title)
            for mid, marker in [
                ("S1", "o-"),
                ("S3", "s--"),
                ("L3", "D-"),
                ("L3P", "^--"),
            ]:
                cell = sorted(
                    [
                        r
                        for r in rows
                        if "error" not in r
                        and r["batch"] == batch
                        and r["model"] == mid
                        and r["gradient"] == gradient
                    ],
                    key=lambda r: r["k"],
                )
                if not cell:
                    continue
                ax.plot(
                    [r["k"] for r in cell],
                    [r[metric] * mul for r in cell],
                    marker,
                    c=color(mid),
                    label=mid,
                    lw=1.7,
                    ms=4,
                )
            log_ticks(ax, [32, 128, 512, 2048], "Anchor count K")
            ax.set_ylim(bottom=0)
        common_key(fig, axes[0].get_legend_handles_labels()[0], 4, 0.99)


def tradeoff_plot(tables, path):
    raw = {r["model"]: r for r in tables["main"] + tables.get("controls", [])}
    if "packed_metrics" in tables:
        raw["L3P"] = tables["packed_metrics"]
    cells = [
        r
        for r in tables["timings"]
        if not r["gradient"]
        and r["batch"] == 1024
        and r["k"] == 64
        and r["model"] in raw
        and "error" not in r
    ]
    if not cells:
        return
    with sheet(path, 1, 3, (11.6, 3.8), sharey=True) as (fig, axes):
        fig.subplots_adjust(wspace=0.18, top=0.85)
        for ax, metric, title in zip(
            axes,
            ["median_s", "hot_bytes", "full_bytes"],
            ["1,024 queries (ms)", "Frozen state (kB)", "Full state (kB)"],
        ):
            tidy(ax, title)
            points = sorted(
                (
                    r[metric] * (1000 if metric == "median_s" else 0.001),
                    raw[r["model"]]["mae"] * 1000,
                    r["model"],
                )
                for r in cells
            )
            front = []
            for x, y, mid in points:
                if not front or y < front[-1][1]:
                    front.append((x, y))
                ax.scatter(
                    x,
                    y,
                    color=color(mid),
                    marker=("^" if mid == "L3P" else "o" if mid[0] != "L" else "D"),
                    s=54,
                    lw=0.75,
                    edgecolor="white",
                    zorder=3,
                    label=mid,
                )
            ax.plot(*zip(*front), color=MUTE, lw=1.2, ls="--")
            ax.margins(x=0.12, y=0.15)
        axes[0].set_ylabel("Test MAE × 1,000")
        handles, _ = axes[0].get_legend_handles_labels()
        handles.append(Line2D([], [], ls="--", c=MUTE, label="Pareto frontier"))
        common_key(fig, handles, len(handles), 0.98)


def replication_plot(tables, path):
    """Show every planned replication contrast on a common, signed scale."""
    comparisons = [
        ("S3", "S2", "Initialization"),
        ("S3", "S1", "Independent scales"),
        ("S2", "S1", "Spacing initialization"),
        ("S1", "B0", "Exact field"),
        ("S3", "B0", "Equal start"),
        ("L3", "B0", "Cached field"),
        ("L3", "L2", "Cache design"),
        ("L3", "S1", "Finite features"),
        ("Select", "S1", "Two fits"),
        ("Select", "S2", "Two fits"),
    ]
    cohorts = ("thingi10k_confirm", "thingi10k_replication")
    panels = (
        tables["main_paired"] + tables["controls_paired"],
        tables["replication_paired"],
    )
    intervals = []
    for ds, pairs in zip(cohorts, panels):
        policy = [r for r in tables["selection_paired"] if r["dataset"] == ds]
        intervals.append(
            {
                (r["model"], r["reference"]): r
                for r in pairs + policy
                if r["variant"] == "raw" and r["metric"] == "mae"
            }
        )
    pairs = [
        (a, b, s)
        for a, b, s in comparisons
        if all((a, b) in panel for panel in intervals)
    ]
    if not pairs:
        return
    with sheet(path, 1, 2, (10.7, 4.5), sharex=True, sharey=True) as (fig, axes):
        fig.subplots_adjust(wspace=0.16, left=0.35, right=0.98, top=0.86, bottom=0.14)
        y = np.arange(len(pairs))[::-1]
        axes[0].set_yticks(y, [f"{s}     {a} − {b}" for a, b, s in pairs])
        for ax, index, title, col in zip(
            axes, intervals, ("Initial 50 designs", "20 new designs"), (BLUE, TEAL)
        ):
            tidy(ax, title, True)
            ax.set_xlabel("MAE difference × 1,000")
            ax.axvline(0, color=INK, lw=1)
            for j, (a, b, _) in zip(y, pairs):
                if a == "Select":
                    ax.axhspan(j - 0.5, j + 0.5, color="#F2F5F8", zorder=-3)
                r = index[a, b]
                ax.plot(
                    [r["low"] * 1000, r["high"] * 1000],
                    [j, j],
                    color=col,
                    solid_capstyle="round",
                    lw=2,
                )
                ax.scatter(
                    r["delta"] * 1000,
                    j,
                    marker="D" if a == "Select" else "o",
                    zorder=3,
                    color=col,
                    edgecolor="white",
                    s=44,
                    lw=0.85,
                )
            ax.set_ylim(-0.6, len(pairs) - 0.4)
            ax.margins(x=0.08)


def learning_plot(rows, path):
    """Compare validation histories at matched update counts and elapsed time."""
    panels = (("B0", "BM", "SF", "S1"), ("S1", "S2", "S3", "L2", "L3"))
    with sheet(path, 2, 2, (10.5, 6.0), sharey="row") as (fig, axes):
        fig.subplots_adjust(hspace=0.5, wspace=0.15, top=0.89)
        for i, (model_ids, title) in enumerate(
            zip(panels, ("Regular and exact fields", "Gates and caches"))
        ):
            for j, (study, column, xlabel) in enumerate(
                (
                    ("main", "mean_step", "Optimizer updates"),
                    ("matched_time", "mean_seconds", "Elapsed training time (s)"),
                )
            ):
                ax = axes[2 * i + j]
                tidy(ax, title + ("  ·  fixed steps" if j == 0 else "  ·  fixed time"))
                for mid, marker in zip(model_ids, ("o-", "s--", "D-", "^-", "x--")):
                    cell = [
                        v for v in rows if v["study"] == study and v["model"] == mid
                    ]
                    if not cell:
                        continue
                    ax.plot(
                        [x[column] for x in cell],
                        [x["val_mae"] * 1000 for x in cell],
                        marker,
                        c=color(mid),
                        ms=4,
                        lw=1.7,
                        label=mid,
                    )
                ax.set_xlabel(xlabel)
                if j == 0:
                    ax.set_ylabel("Validation MAE × 1,000")
                    ax.set_xticks([200, 400, 600, 800, 1000])
                else:
                    ax.legend(
                        frameon=False,
                        ncol=3,
                        fontsize=8.1,
                        columnspacing=1.4,
                        handlelength=1.75,
                    )


def capacity_plot(tables, path):
    """Show accuracy and resource use as the landmark rank changes at K=512."""
    scores = {v["model"]: v for v in tables["rank_budget"]}
    timings = {
        (v["model"], v["rank"]): v
        for v in tables["capacity_timings"]
        if not v["gradient"] and v["batch"] == 1024 and "error" not in v
    }
    ranks = (128, 256, 512)
    methods = (("S1", "o-"), ("L3", "D--"), ("L3P", "^-"))
    if any((m, r) not in timings for m, _ in methods for r in ranks):
        return
    with sheet(path, 1, 3, (11.4, 3.55)) as (fig, axes):
        fig.subplots_adjust(wspace=0.3, top=0.86, bottom=0.16)
        for ax, key, title, scale in zip(
            axes,
            ("mae", "hot_bytes", "median_s"),
            ("Test MAE × 1,000", "Frozen tensor state (kB)", "1,024 queries (ms)"),
            (1000, 0.001, 1000),
        ):
            tidy(ax, title)
            for mid, fmt in methods:
                if key == "mae":
                    if mid == "L3P":
                        continue
                    ys = [
                        scores["S1" if mid == "S1" else f"L3-R{r}"][key] * scale
                        for r in ranks
                    ]
                else:
                    ys = [timings[mid, r][key] * scale for r in ranks]
                ax.plot(ranks, ys, fmt, c=color(mid), label=mid, lw=1.9, ms=5)
            log_ticks(ax, ranks, "Feature rank R")
            ax.margins(x=0.13, y=0.13)
        common_key(fig, axes[-1].get_legend_handles_labels()[0])


def normal_plot(tables, path):
    """Display the rate selection and both held-out arms without sharing scales."""
    models = ["B0", "S1", "S3", "L3"]
    arms = [
        ("distance", "Distance + Eikonal", MUTE, "o"),
        ("normal", "Add surface normals", GOLD, "D"),
    ]
    with sheet(path, 1, 3, (11.8, 3.8)) as (fig, axes):
        fig.subplots_adjust(wspace=0.37, top=0.85, bottom=0.15)
        for arm, title, col, marker in arms:
            ax = axes[0] if arm == "distance" else axes[1]
            tidy(
                ax, "A   Distance loss" if arm == "distance" else "B   With normal loss"
            )
            for mid, line in zip(models, ["o-", "s--", "^-", "D-"]):
                vals = [
                    r for r in tables["tuning"] if r["arm"] == arm and r["model"] == mid
                ]
                ax.plot(
                    [r["lr"] * 1000 for r in vals],
                    [r["val_mae"] * 1000 for r in vals],
                    line,
                    color=color(mid),
                    ms=4.7,
                    label=mid,
                    lw=1.5,
                )
                best = next(r for r in vals if r["selected"])
                ax.scatter(
                    best["lr"] * 1000,
                    best["val_mae"] * 1000,
                    s=104,
                    facecolor="none",
                    edgecolor=color(mid),
                )
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ticks = [3, 4, 6, 9, 15, 25]
            ax.set_yticks(ticks, labels=[str(t) for t in ticks])
            ax.minorticks_off()
            ax.set_xticks([1, 2, 4, 6, 8, 16], labels=["1", "2", "4", "6", "8", "16"])
            ax.set_xlabel("Initial learning rate × 1,000")
            ax.margins(x=0.09, y=0.12)
        lo = min(ax.get_ylim()[0] for ax in axes[:2])
        hi = max(ax.get_ylim()[1] for ax in axes[:2])
        for ax in axes[:2]:
            ax.set_ylim(lo, hi)
            ax.set_ylabel("Validation MAE × 1,000")
        ax = axes[-1]
        tidy(ax, "C   Test on 30 designs")
        scores = [
            {r["model"]: 1000 * r["mae"] for r in tables[f"tuned_{arm}"]}
            for arm, *_ in arms
        ]
        for j, mid in enumerate(models):
            ax.plot([j - 0.10, j + 0.10], [s[mid] for s in scores], color=MUTE, lw=1.3)
        for side, (arm, title, col, marker) in enumerate(arms):
            ax.scatter(
                np.arange(4) + (side - 0.5) * 0.20,
                [scores[side][mid] for mid in models],
                color=col,
                marker=marker,
                s=44,
                edgecolor="white",
                lw=0.65,
                zorder=3,
                label=title,
            )
        ax.set_xticks(np.arange(4), models)
        ax.set_ylabel("Test MAE × 1,000")
        ax.set_xlabel("Field")
        ax.margins(x=0.16, y=0.12)
        common_key(
            fig,
            axes[0].get_legend_handles_labels()[0] + ax.get_legend_handles_labels()[0],
            6,
            1.0,
        )


def center_plot(tables, path):
    """Compare the two anchor budgets without treating B0 as two observations."""
    scores = {r["model"]: r for r in tables["centers"]}
    packed = {
        (r["model"], r["k"]): r["hot_bytes"] for r in tables["centers_export_summary"]
    }
    models = ["S3", "L3", "L4"]
    markers = ["^", "D", "o"]
    names = ["Exact, local scales", "Fixed centers", "Learned centers"]
    with sheet(path, 1, 3, (11.9, 3.6)) as (fig, axes):
        fig.subplots_adjust(wspace=0.42, top=0.87, bottom=0.15)
        for ax, metric, value, title, unit in [
            (axes[0], "mae", 1000, "Distance error", "Test MAE × 1,000"),
            (axes[1], "iou", 1, "Occupancy", "Volume IoU"),
        ]:
            tidy(ax, title)
            ax.axhline(
                scores["B0"][metric] * value,
                color=INK,
                ls="--",
                lw=1.2,
                label="B0   Regular",
            )
            for i, m in enumerate(models):
                series = [scores[f"{m}@{k}"][metric] * value for k in [64, 512]]
                ax.plot(
                    [0, 1],
                    series,
                    color=color(m),
                    marker=markers[i],
                    markersize=7.0,
                    markeredgecolor="white",
                    label=f"{m}   {names[i]}",
                )
            ax.set(
                xticks=[0, 1],
                xticklabels=["64", "512"],
                ylabel=unit,
                xlabel="Surface anchors",
            )
            ax.set_xlim(-0.15, 1.15)
            ax.margins(y=0.18)
        ax = axes[2]
        tidy(ax, "Storage at inference", horizontal=True)
        for j, m in enumerate(models):
            for i, k in enumerate((64, 512)):
                size = (
                    scores[f"{m}@{k}"]["packed_bytes"]
                    if m == "S3"
                    else packed[(m + "P", k)]
                ) / 1024
                y = 2 - j + (0.18 if i == 0 else -0.18)
                ax.barh(
                    y,
                    size,
                    color=color(m),
                    alpha=(0.45 if i == 0 else 1.0),
                    height=0.30,
                )
                ax.text(
                    size + 3, y, f"{size:.1f}", va="center", color=INK, fontsize=8.5
                )
        ax.set(yticks=[2, 1, 0], yticklabels=models, xlabel="Packed tensors (KiB)")
        ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
        ax.text(
            0,
            -0.29,
            "Light   64 anchors      Dark   512 anchors",
            transform=ax.transAxes,
            color=MUTE,
            fontsize=8.8,
        )
        common_key(fig, axes[0].get_legend_handles_labels()[0], 4, 1.0)


def deployment_plot(rows, path):
    """Pareto comparisons for actual seed-0 models, including packed predictions."""
    with sheet(path, 1, 3, (12.2, 3.65), sharey=True) as (fig, axes):
        fig.subplots_adjust(top=0.86, wspace=0.13)
        for ax, key, title, unit in zip(
            axes,
            ["batch_ms", "gradient_ms", "hot_bytes"],
            ["A   Distance values", "B   Spatial gradients", "C   Inference storage"],
            ["1,024 points (ms)", "1,024 points (ms)", "Packed tensors (KiB)"],
        ):
            tidy(ax, title)
            scale = 1024 if key == "hot_bytes" else 1.0
            edge = sorted(
                (r[key] / scale, r["mae"] * 1000) for r in rows if r["pareto_" + key]
            )
            ax.plot(*zip(*edge), color=MUTE, lw=1.1, ls="--", zorder=1)
            for r in rows:
                mid, _, k = r["model"].partition("@")
                col = color(mid.removesuffix("P"))
                marker = {"B0": "X", "S3": "^", "L3P": "D", "L4P": "o"}[mid]
                if k == "128":
                    marker = "s"
                # The row-matched S3 and L4 points may almost coincide.
                fill = "none" if k == "128" else "white" if k == "64" else col
                ax.scatter(
                    r[key] / scale,
                    1000 * r["mae"],
                    marker=marker,
                    facecolor=fill,
                    edgecolor=col,
                    s=126 if k == "128" else 44,
                    lw=1.25,
                    zorder=3,
                )
            ax.set_xlabel(unit)
            ax.margins(x=0.13, y=0.16)
        axes[0].set_ylabel("Seed-0 test MAE × 1,000")
        key = [
            Line2D(
                [],
                [],
                marker=marker,
                ls="none",
                c=color(mid.removesuffix("P")),
                label=mid,
            )
            for mid, marker in zip(["B0", "S3", "L3P", "L4P"], ["X", "^", "D", "o"])
        ]
        key.extend(
            [
                Line2D(
                    [],
                    [],
                    marker="o",
                    mfc="white",
                    c=MUTE,
                    ls="none",
                    label="64 anchors",
                ),
                Line2D([], [], marker="o", c=MUTE, ls="none", label="512 anchors"),
                Line2D(
                    [],
                    [],
                    marker="s",
                    mfc="none",
                    c=color("S3"),
                    ls="none",
                    label="S3 at 128",
                ),
                Line2D([], [], ls="--", c=MUTE, label="Pareto frontier"),
            ]
        )
        common_key(fig, key, 4, 0.97)


def plot_study(tables, folder):
    if "deployment" in tables:
        deployment_plot(tables["deployment"], folder / "deployment.png")
    if "centers" in tables and "centers_export_summary" in tables:
        center_plot(tables, folder / "centers.png")
    if "capacity_timings" in tables and "rank_budget" in tables:
        capacity_plot(tables, folder / "capacity.png")
    if "bounded" in tables:
        headline(tables, folder / "quality.png")
        forest(tables, folder / "paired.png")
        selection_plot(tables, folder / "sampling.png")
    if "frozen_features" in tables:
        feature_plot(tables["frozen_features"], folder / "kernel.png")
    if "scale" in tables:
        scale_plot(tables["scale"], folder / "anchor_count.png")
    if tables.get("learning"):
        learning_plot(tables["learning"], folder / "training.png")
    if all(key in tables for key in ("tuning", "tuned_distance", "tuned_normal")):
        normal_plot(tables, folder / "normal_control.png")
    if all(
        k in tables
        for k in (
            "main_paired",
            "controls_paired",
            "replication_paired",
            "selection_paired",
        )
    ):
        replication_plot(tables, folder / "replication.png")
    if "timings" in tables:
        timing_plot(tables["timings"], folder / "inference.png")
        if "main" in tables:
            tradeoff_plot(tables, folder / "frontier.png")


def design_plot(rows, path):
    """Keep all matched designs visible, including outliers and uneven bands."""
    from .evidence import matched_deltas

    pairs = [("S1", "B0"), ("L3", "B0"), ("L3", "S1")]
    bands = list(dict.fromkeys(r["category"] for r in rows))
    with sheet(path, 1, 3, (11.0, 3.8), sharey=True) as (fig, axes):
        fig.subplots_adjust(wspace=0.22, top=0.86)
        for ax, (mid, ref) in zip(axes, pairs):
            changes = matched_deltas(rows, mid, ref, "mae")
            tidy(ax, f"{mid} − {ref}", True)
            ax.axvline(0, color=MUTE, lw=1.2)
            for i, band in enumerate(bands):
                deltas = sorted(
                    1000 * np.mean(v)
                    for (_, _, label), v in changes.items()
                    if label == band
                )
                if not deltas:
                    continue
                yy = len(bands) - i - 1
                jitter = np.random.default_rng(26 + i).permutation(
                    np.linspace(-0.21, 0.21, len(deltas))
                )
                colors = [TEAL if v < 0 else GOLD for v in deltas]
                ax.scatter(
                    deltas,
                    yy + jitter,
                    color=colors,
                    s=23,
                    alpha=0.75,
                    edgecolor="white",
                    lw=0.45,
                )
                ax.scatter(
                    np.mean(deltas),
                    yy,
                    marker="D",
                    s=35,
                    color=INK,
                    edgecolor="white",
                    lw=0.5,
                    zorder=4,
                )
            ax.set_yticks(
                np.arange(len(bands))[::-1],
                [label.replace("-", "–") for label in bands],
            )
            ax.set_ylim(-0.6, len(bands) - 0.4)
            ax.set_xlabel("Change in MAE × 1,000")
        axes[0].set_ylabel("Reference triangle count", labelpad=8)
        common_key(
            fig,
            [
                Line2D([], [], ls="", marker=mark, color=c, label=label)
                for mark, c, label in (
                    ("o", TEAL, "Lower error"),
                    ("o", GOLD, "Higher error"),
                    ("D", INK, "Band mean"),
                )
            ],
            3,
            0.98,
        )
