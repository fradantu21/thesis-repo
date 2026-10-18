from __future__ import annotations

from numbers import Integral

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Patch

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


def _legend_label(key: str, results: pd.DataFrame) -> str:
    label = _label(key)
    if "compiler_version" in results:
        versions = results["compiler_version"].dropna().astype(str)
    elif "compiler_tag" in results:
        versions = results["compiler_tag"].dropna().astype(str).map(
            lambda tag: tag.partition("-")[2]
        )
    else:
        return label
    versions = sorted(version for version in versions.unique() if version)
    return f"{label} {', '.join(versions)}" if versions else label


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
    comparison_versions: list[str] | None = None,
    reference_results: pd.DataFrame | None = None,
    comparison_kernels: list[str] | None = None,
) -> Figure:
    if statistic == "stddev" and (trim_percent or q1q3):
        raise ValueError("Standard deviation requires all samples without trimming or Q1-Q3 filtering")
    reference = results if reference_results is None else reference_results
    if reference.empty:
        raise ValueError(f"Cannot plot an empty summary for {kernel}")
    labeled = add_implementation_columns(results)
    reference = add_implementation_columns(reference)
    if comparison_versions:
        if len(comparison_versions) < 2 or len(set(comparison_versions)) != len(comparison_versions):
            raise ValueError("Comparison requires at least two distinct compiler versions")
        if reference["implementation"].nunique() != 1 or reference["backend"].nunique() != 1:
            raise ValueError("Compare one compiler family and backend per figure")
    if comparison_kernels:
        if len(comparison_kernels) < 2 or len(set(comparison_kernels)) != len(comparison_kernels):
            raise ValueError("Comparison requires at least two distinct kernel names")
        if comparison_versions:
            raise ValueError("Compare kernels or compiler versions separately")
        if reference["compiler_tag"].nunique() != 1 or reference["backend"].nunique() != 1:
            raise ValueError("Compare kernels with one compiler version and backend per figure")
    comparison_keys = comparison_versions or comparison_kernels
    series_column = ("kernel" if comparison_kernels else
                     "compiler_version" if comparison_versions else "implementation")
    group_columns = ["threads", x_parameter, series_column]
    run_counts = reference.groupby(group_columns, sort=True)["run_id"].nunique()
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
    elif statistic == "stddev":
        # Describe the complete recorded run; a singleton has zero deviation.
        summary = grouped.std(ddof=0).rename("value")
    else:
        raise ValueError(f"Unknown summary statistic: {statistic}")
    summary = summary.reset_index()
    unit = "ms"

    threads = sorted(int(value) for value in reference["threads"].unique())
    x_values = sorted(reference[x_parameter].unique())
    series_keys = comparison_keys or sorted(reference["implementation"].unique())
    if comparison_keys:
        family = reference["implementation"].iloc[0]
        base_color = to_rgb(_color(family))
        series_colors = {
            version: tuple(channel + (1 - channel) * 0.5 * index / (len(series_keys) - 1)
                           for channel in base_color)
            for index, version in enumerate(series_keys)
        }
        series_labels = (
            {name: f"{name} — {_legend_label(family, reference)}" for name in series_keys}
            if comparison_kernels else
            {version: f"{_label(family)} {version}" for version in series_keys}
        )
    else:
        series_colors = {key: _color(key) for key in series_keys}
    figure, grid = plt.subplots(
        len(threads), len(x_values),
        figsize=(max(6.5, 4.5 * len(x_values)), 3.8 * len(threads) + 1),
        squeeze=False, sharey="col",
    )
    bar_width = 0.8 / len(series_keys)
    for column, x_value in enumerate(x_values):
        size_results = summary[summary[x_parameter] == x_value]
        maximum = float(size_results["value"].max()) if not size_results.empty else 0.0
        upper_limit = maximum * 1.15 if maximum > 0 else 1.0
        x_label = f"{int(x_value):,}" if isinstance(x_value, Integral) else str(x_value)
        for row, thread_count in enumerate(threads):
            axis = grid[row, column]
            panel = size_results[size_results["threads"] == thread_count]
            handles = []
            for index, key in enumerate(series_keys):
                values = panel.loc[panel[series_column] == key, "value"]
                if comparison_keys:
                    label = series_labels[key]
                else:
                    if values.empty:
                        continue
                    source = reference[
                        (reference["threads"] == thread_count)
                        & (reference[x_parameter] == x_value)
                        & (reference[series_column] == key)
                    ]
                    label = _legend_label(key, source)
                if values.empty:
                    handles.append(Patch(facecolor=series_colors[key], label=f"{label}: no data"))
                    continue
                position = -0.4 + bar_width / 2 + index * bar_width
                bars = axis.bar(
                    position, float(values.iloc[0]), width=bar_width,
                    color=series_colors[key],
                    label=f"{label}: {float(values.iloc[0]):.6g} {unit}",
                )
                handles.append(bars)
            axis.set_ylim(0, upper_limit)
            axis.set_xlim(-0.5, 0.5)
            axis.set_xticks([])
            if row == 0:
                axis.set_title(f"{x_parameter.replace('_', ' ').title()} = {x_label}")
            if column == 0:
                axis.annotate(
                    f"{thread_count} threads", xy=(0, 0.5), xycoords="axes fraction",
                    xytext=(-70, 0), textcoords="offset points",
                    rotation=90, ha="center", va="center", fontweight="bold",
                )
            axis.set_axisbelow(True)
            if panel.empty:
                axis.text(0.5, 0.5, "No data", transform=axis.transAxes, ha="center")
            if handles:
                axis.legend(handles=handles, fontsize="small")

    if q1q3:
        trim_label = ", Q1-Q3 samples"
    elif trim_percent:
        trim_label = f", {trim_percent:g}% trimmed"
    else:
        trim_label = ", all samples (population standard deviation, divisor N)" if statistic == "stddev" else ", raw samples"
    config_label = ", ".join(
        f"{name}={value}" for name, value in configuration.items()
    )
    title = (
        f"{kernel}: {'Kernel comparison, ' if comparison_kernels else 'Compiler version comparison, ' if comparison_versions else ''}"
        f"{'Standard deviation' if statistic == 'stddev' else statistic.title()} {metric}{trim_label}\n{config_label}"
        f"\nIndependent scales per {x_parameter} column"
    )
    ylabel = f"Standard deviation of {metric} ({unit})" if statistic == "stddev" else f"{metric} ({unit})"
    return _finish(figure, list(grid.flat), title, ylabel)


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
        label = _legend_label(implementation, run)
        q1 = run[metric].quantile(0.25)
        q3 = run[metric].quantile(0.75)
        q1_q3_mean = run.loc[run[metric].between(q1, q3), metric].mean()
        axis.scatter(
            run["sample"].to_numpy(),
            run[metric].to_numpy(),
            color=_color(implementation),
            label=f"{label} — Q1-Q3 mean: {q1_q3_mean:.6g} ms",
            s=20 if len(run) == 1 else 7,
            alpha=0.85,
        )
        axis.axhline(
            q1_q3_mean,
            color=_color(implementation),
            linestyle="--",
            linewidth=1.2,
            label="_nolegend_",
        )

    axis.set_xlabel("Sample index")
    axis.grid(alpha=0.25)
    axis.legend(
        loc="lower left", bbox_to_anchor=(0, 1.02, 1, 0),
        mode="expand", ncols=2, borderaxespad=0, fontsize="small",
    )
    timings = labeled[metric]
    if timings.eq(0).all():
        scale_label = "linear scale"
        axis.set_ylim(-0.05, 0.05)
        axis.text(
            0.99,
            0.05,
            "All values are 0 ms",
            transform=axis.transAxes,
            ha="right",
            va="bottom",
        )
    elif timings.eq(0).any():
        threshold = float(timings[timings.gt(0)].min()) / 10
        axis.set_yscale("symlog", base=10, linthresh=threshold, linscale=1)
        scale_label = f"symlog; linear within ±{threshold:.6g} ms"
    else:
        axis.set_yscale("log", base=10)
        scale_label = "log scale, base 10"
    axis.set_ylabel(f"{metric} (ms; {scale_label})")

    config_label = ", ".join(
        f"{name}={value}" for name, value in configuration.items()
    )
    figure.suptitle(f"{kernel}: {metric} sample order\n{config_label}")
    figure.tight_layout()
    return figure
