from __future__ import annotations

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
    results: pd.DataFrame, metric: str, statistic: str, trim_percent: float
) -> Figure:
    labeled = add_implementation_columns(results)
    group_columns = ["threads", "size", "implementation"]
    grouped = labeled.groupby(group_columns, sort=True)[metric]
    if statistic == "median":
        summary = grouped.agg(
            value="median",
            lower=lambda x: x.quantile(0.25),
            upper=lambda x: x.quantile(0.75),
        )
        interval_label = "IQR"
    elif statistic == "mean":
        summary = grouped.agg(
            value="mean",
            lower=lambda x: x.mean() - x.std(),
            upper=lambda x: x.mean() + x.std(),
        )
        interval_label = "standard deviation"
    else:
        raise ValueError(f"Unknown summary statistic: {statistic}")
    summary = summary.reset_index()

    figure, axes, threads = _thread_axes(labeled)
    for axis, thread_count in zip(axes, threads):
        panel = summary[summary["threads"] == thread_count]
        sizes = sorted(panel["size"].unique())
        x_positions = list(range(len(sizes)))
        implementations = sorted(panel["implementation"].unique())
        bar_width = 0.8 / len(implementations)
        for index, implementation in enumerate(implementations):
            series = panel[panel["implementation"] == implementation].set_index("size")
            series = series.reindex(sizes)
            values = series["value"].astype(float)
            positions = [
                position - 0.4 + bar_width / 2 + index * bar_width
                for position in x_positions
            ]
            lower_errors = values - series["lower"].astype(float)
            upper_errors = series["upper"].astype(float) - values
            axis.bar(
                positions,
                values.to_numpy(),
                width=bar_width,
                color=_color(implementation),
                label=_label(implementation),
                yerr=[lower_errors.to_numpy(), upper_errors.to_numpy()],
                capsize=4,
            )
        axis.set_xticks(x_positions, [f"{int(size):,}" for size in sizes])
        axis.set_xlabel("Input size")
        axis.set_title(f"{thread_count} threads")
        axis.legend()

    trim_label = f", {trim_percent:g}% trimmed" if trim_percent else ", raw samples"
    title = f"{statistic.title()} {metric} with {interval_label}{trim_label}"
    return _finish(figure, axes, title, f"{metric} (ms)")
