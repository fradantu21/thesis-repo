from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from .data import (
    METRICS,
    kernel_parameter_columns,
    load_results,
    trim_farthest_from_median,
)

PLOT_CONFIGURATION_COLUMNS = ["architecture", "blocks", "samples", "warmups"]


def _parameter_filter(value: str) -> tuple[str, str]:
    name, separator, expected = value.partition("=")
    if not separator or not name or not expected:
        raise argparse.ArgumentTypeError("parameters must use NAME=VALUE")
    return name, expected


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot benchmark timing results")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--input", type=Path, default=Path("results/raw"))
        subparser.add_argument("--output", type=Path, default=Path("results/plots"))
        subparser.add_argument(
            "--metric",
            choices=METRICS,
            action="append",
            help="metric to plot; repeat as needed (default: all metrics)",
        )
        subparser.add_argument("--trim-percent", type=float, default=0.0)
        subparser.add_argument("--kernel", action="append")
        subparser.add_argument("--backend", action="append")
        subparser.add_argument("--compiler", action="append")
        subparser.add_argument("--architecture", action="append")
        subparser.add_argument("--size", action="append", type=int)
        subparser.add_argument("--blocks", action="append", type=int)
        subparser.add_argument("--threads", action="append", type=int)
        subparser.add_argument("--samples", action="append", type=int)
        subparser.add_argument("--warmups", action="append", type=int)
        subparser.add_argument(
            "--x-parameter",
            help="kernel parameter for the x-axis (default: size or the only parameter)",
        )
        subparser.add_argument(
            "--param",
            action="append",
            type=_parameter_filter,
            default=[],
            metavar="NAME=VALUE",
            help="filter any kernel parameter; repeat as needed",
        )
        subparser.add_argument("--format", choices=["png", "pdf", "svg"], default="png")
        subparser.add_argument("--show", action="store_true")

    summary = subparsers.add_parser("summary", help="Plot run comparisons")
    add_common(summary)
    summary.add_argument("--stat", choices=["median", "mean"], default="mean")

    return parser


def _filter_results(results: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    filters = {
        "kernel": args.kernel,
        "backend": args.backend,
        "compiler": args.compiler,
        "architecture": args.architecture,
        "size": args.size,
        "blocks": args.blocks,
        "threads": args.threads,
        "samples": args.samples,
        "warmups": args.warmups,
    }
    filtered = results
    for column, values in filters.items():
        if values:
            normalized = (
                [value.lower() for value in values]
                if column in {"backend", "compiler"}
                else values
            )
            source = (
                filtered[column].str.lower()
                if column in {"backend", "compiler"}
                else filtered[column]
            )
            filtered = filtered[source.isin(normalized)]
    parameter_filters: dict[str, list[str]] = {}
    for name, value in args.param:
        parameter_filters.setdefault(name, []).append(value)
    for name, values in parameter_filters.items():
        if name not in filtered.columns:
            raise ValueError(f"Unknown kernel parameter: {name}")
        filtered = filtered[filtered[name].astype(str).isin(values)]
    if filtered.empty:
        raise ValueError("No samples match the requested filters")
    return filtered


def _file_part(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-")


def _select_x_parameter(results: pd.DataFrame, requested: str | None) -> str:
    parameters = kernel_parameter_columns(results)
    if requested:
        if requested not in parameters:
            raise ValueError(
                f"Kernel {results['kernel'].iloc[0]} has no parameter {requested!r}; "
                f"available parameters: {parameters}"
            )
        selected = requested
    elif "size" in parameters:
        selected = "size"
    elif len(parameters) == 1:
        selected = parameters[0]
    else:
        raise ValueError(
            f"Cannot choose an x-axis parameter for kernel {results['kernel'].iloc[0]}; "
            f"use --x-parameter with one of {parameters}"
        )

    varying = [
        parameter
        for parameter in parameters
        if parameter != selected and results[parameter].nunique(dropna=True) > 1
    ]
    if varying:
        raise ValueError(
            f"Kernel {results['kernel'].iloc[0]} has additional varying parameters "
            f"{varying}; select values with --param NAME=VALUE"
        )
    return selected


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    try:
        if not args.show:
            import matplotlib

            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from .plots import summary_plot

        results = _filter_results(load_results(args.input), args)
        args.output.mkdir(parents=True, exist_ok=True)
        trim_name = f"trim-{args.trim_percent:g}"
        figures = []
        for kernel in sorted(results["kernel"].unique()):
            kernel_results = results[results["kernel"] == kernel]
            x_parameter = _select_x_parameter(kernel_results, args.x_parameter)
            configurations = kernel_results.groupby(
                PLOT_CONFIGURATION_COLUMNS, sort=True, dropna=False
            )
            for values, configuration_results in configurations:
                configuration = dict(zip(PLOT_CONFIGURATION_COLUMNS, values))
                config_name = "__".join(
                    f"{name}-{value}" for name, value in configuration.items()
                )
                for metric in args.metric or METRICS:
                    metric_results = trim_farthest_from_median(
                        configuration_results, metric, args.trim_percent
                    )
                    figure = summary_plot(
                        metric_results,
                        kernel,
                        configuration,
                        x_parameter,
                        metric,
                        args.stat,
                        args.trim_percent,
                    )
                    figures.append(figure)
                    stem = _file_part(
                        f"{kernel}__{config_name}__x-{x_parameter}__"
                        f"summary__{metric}__{args.stat}__{trim_name}"
                    )
                    figure_path = args.output / f"{stem}.{args.format}"
                    figure.savefig(figure_path, dpi=300, bbox_inches="tight")
                    print(figure_path)
        if args.show:
            plt.show()
        for figure in figures:
            plt.close(figure)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        raise SystemExit(f"error: {error}") from error
