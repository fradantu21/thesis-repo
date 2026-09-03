from __future__ import annotations

from numbers import Integral

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .data import add_implementation_columns


IMPLEMENTATION_COLORS = {
    "cuda": "#2CA02C",
    "openmp-clang": "#1F77B4",
    "openmp-nvhpc": "#F2C14E",
    "openmp-gcc": "#D62728",
}
IMPLEMENTATION_LABELS = {
    "cuda": "CUDA",
    "openmp-clang": "OpenMP Clang",
    "openmp-nvhpc": "OpenMP nvc++",
    "openmp-gcc": "OpenMP GCC",
}
UNKNOWN_COLOR = "#7F7F7F"


def _label(key: str) -> str:
    return IMPLEMENTATION_LABELS.get(key, key.replace("-", " ").title())


def _color(key: str) -> str:
    return IMPLEMENTATION_COLORS.get(key, UNKNOWN_COLOR)


def _thread_axes(results: pd.DataFrame) -> tuple[Figure, list[Axes], list[int]]:
    threads = sorted(int(value) for value in results["threads"].unique())
    figure, raw_axes = plt.subplots(
        1, len(threads), figsize=(max(6.5, 5.5 * len(threads)), 5), squeeze=False
    )
    return figure, list(raw_axes[0]), threads


def _finish(
    figure: Figure, axes: list[Axes], title: str, ylabel: str | None = None
) -> Figure:
    for axis in axes:
        if ylabel is not None:
            axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle(title)
    figure.tight_layout()
    return figure


def summary_plot(
    results: pd.DataFrame,
    kernel: str,
    configuration: dict[str, object],
    x_parameter: str,
    metric: str,
    statistic: str,
    trim_percent: float,
    q1q3: bool = False,
) -> Figure:
    labeled = add_implementation_columns(results)
    group_columns = ["threads", x_parameter, "implementation"]
    run_counts = labeled.groupby(group_columns, sort=True)["run_id"].nunique()
    duplicates = run_counts[run_counts > 1]
    if not duplicates.empty:
        points = ", ".join(str(point) for point in duplicates.index.tolist())
        raise ValueError(
            f"Multiple runs map to the same plot point for {kernel}: {points}; "
            "filter compiler versions or other run dimensions"
        )
    grouped = labeled.groupby(group_columns, sort=True)[metric]
    if statistic == "median":
        summary = grouped.median().rename("value")
    elif statistic == "mean":
        summary = grouped.mean().rename("value")
    else:
        raise ValueError(f"Unknown summary statistic: {statistic}")
    summary = summary.reset_index()

    figure, axes, threads = _thread_axes(labeled)
    for axis, thread_count in zip(axes, threads):
        panel = summary[summary["threads"] == thread_count]
        x_values = sorted(panel[x_parameter].unique())
        x_positions = list(range(len(x_values)))
        implementations = sorted(panel["implementation"].unique())
        bar_width = 0.8 / len(implementations)
        for index, implementation in enumerate(implementations):
            series = panel[panel["implementation"] == implementation].set_index(
                x_parameter
            )
            series = series.reindex(x_values)
            values = series["value"].astype(float)
            positions = [
                position - 0.4 + bar_width / 2 + index * bar_width
                for position in x_positions
            ]
            axis.bar(
                positions,
                values.to_numpy(),
                width=bar_width,
                color=_color(implementation),
                label=_label(implementation),
            )
        labels = [
            f"{int(value):,}" if isinstance(value, Integral) else str(value)
            for value in x_values
        ]
        axis.set_xticks(x_positions, labels)
        axis.set_xlabel(x_parameter.replace("_", " ").title())
        axis.set_title(f"{thread_count} threads")
        axis.legend()

    if q1q3:
        trim_label = ", Q1-Q3 samples"
    elif trim_percent:
        trim_label = f", {trim_percent:g}% trimmed"
    else:
        trim_label = ", raw samples"
    config_label = ", ".join(
        f"{name}={value}" for name, value in configuration.items()
    )
    title = f"{kernel}: {statistic.title()} {metric}{trim_label}\n{config_label}"
    return _finish(figure, axes, title, f"{metric} (ms)")


def trace_plot(
    results: pd.DataFrame,
    kernel: str,
    configuration: dict[str, object],
    metric: str,
) -> Figure:
    """Plot every sample in its original within-run order."""
    if results.empty:
        raise ValueError(f"Cannot plot an empty trace for {kernel}")

    labeled = add_implementation_columns(results)
    run_counts = labeled.groupby("implementation", sort=True)["run_id"].nunique()
    duplicates = run_counts[run_counts > 1]
    if not duplicates.empty:
        implementations = ", ".join(duplicates.index.tolist())
        raise ValueError(
            f"Multiple runs map to the same trace for {kernel}: {implementations}; "
            "filter with --compiler-tag or other run dimensions"
        )

    figure, axis = plt.subplots(figsize=(10, 5))
    for implementation in sorted(labeled["implementation"].unique()):
        run = labeled[labeled["implementation"] == implementation].sort_values(
            "sample", kind="stable"
        )
        label = _label(implementation)
        axis.scatter(
            run["sample"].to_numpy(),
            run[metric].to_numpy(),
            color=_color(implementation),
            label=label,
            s=20 if len(run) == 1 else 7,
            alpha=0.85,
        )
        q1 = run[metric].quantile(0.25)
        q3 = run[metric].quantile(0.75)
        q1_q3_mean = run.loc[run[metric].between(q1, q3), metric].mean()
        axis.axhline(
            q1_q3_mean,
            color=_color(implementation),
            linestyle="--",
            linewidth=1.2,
            label=f"{label} Q1-Q3 mean: {q1_q3_mean:.6g} ms",
        )

    axis.set_xlabel("Sample index")
    axis.set_ylabel(f"{metric} (ms)")
    axis.grid(alpha=0.25)
    axis.legend()
    if labeled[metric].eq(0).all():
        axis.set_ylim(-0.05, 0.05)
        axis.text(
            0.99,
            0.05,
            "All values are 0 ms",
            transform=axis.transAxes,
            ha="right",
            va="bottom",
        )

    config_label = ", ".join(
        f"{name}={value}" for name, value in configuration.items()
    )
    figure.suptitle(f"{kernel}: {metric} sample order\n{config_label}")
    figure.tight_layout()
    return figure
