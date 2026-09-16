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
    if results.empty:
        raise ValueError(f"Cannot plot an empty summary for {kernel}")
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

    threads = sorted(int(value) for value in summary["threads"].unique())
    x_values = sorted(summary[x_parameter].unique())
    implementations = sorted(summary["implementation"].unique())
    figure, grid = plt.subplots(
        len(threads), len(x_values),
        figsize=(max(6.5, 4.5 * len(x_values)), 3.8 * len(threads) + 1),
        squeeze=False, sharey="col",
    )
    bar_width = 0.8 / len(implementations)
    for column, x_value in enumerate(x_values):
        size_results = summary[summary[x_parameter] == x_value]
        maximum = float(size_results["value"].max())
        upper_limit = maximum * 1.15 if maximum > 0 else 1.0
        x_label = f"{int(x_value):,}" if isinstance(x_value, Integral) else str(x_value)
        for row, thread_count in enumerate(threads):
            axis = grid[row, column]
            panel = size_results[size_results["threads"] == thread_count]
            for index, implementation in enumerate(implementations):
                values = panel.loc[panel["implementation"] == implementation, "value"]
                if values.empty:
                    continue
                position = -0.4 + bar_width / 2 + index * bar_width
                axis.bar(
                    position, float(values.iloc[0]), width=bar_width,
                    color=_color(implementation),
                    label=f"{_label(implementation)}: {float(values.iloc[0]):.6g} ms",
                )
            axis.set_ylim(0, upper_limit)
            axis.set_xlim(-0.5, 0.5)
            axis.set_xticks([0], [x_label])
            axis.set_xlabel(x_parameter.replace("_", " ").title())
            axis.set_title(f"{thread_count} threads")
            axis.set_axisbelow(True)
            if panel.empty:
                axis.text(0.5, 0.5, "No data", transform=axis.transAxes, ha="center")
            else:
                axis.legend(fontsize="small")

    if q1q3:
        trim_label = ", Q1-Q3 samples"
    elif trim_percent:
        trim_label = f", {trim_percent:g}% trimmed"
    else:
        trim_label = ", raw samples"
    config_label = ", ".join(
        f"{name}={value}" for name, value in configuration.items()
    )
    title = (
        f"{kernel}: {statistic.title()} {metric}{trim_label}\n{config_label}"
        f"\nIndependent scales per {x_parameter} column"
    )
    return _finish(figure, list(grid.flat), title, f"{metric} (ms)")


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
