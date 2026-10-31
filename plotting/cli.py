from __future__ import annotations

import argparse
import re
import tempfile
from io import BytesIO
from numbers import Real
from pathlib import Path

import pandas as pd

from .data import (
    METRICS,
    uses_batches,
    require_complete_batches,
    kernel_parameter_columns,
    load_results,
    retain_q1_q3,
    trim_farthest_from_median,
)

PLOT_CONFIGURATION_COLUMNS = ["architecture", "blocks", "samples", "warmups", "batch_size"]
TRACE_CONTROL_COLUMNS = ["blocks", "threads", "samples", "warmups", "batch_size"]


def _parameter_filter(value: str) -> tuple[str, str]:
    name, separator, expected = value.partition("=")
    if not separator or not name or not expected:
        raise argparse.ArgumentTypeError("parameters must use NAME=VALUE")
    return name, expected


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot benchmark timing results")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(
        subparser: argparse.ArgumentParser,
        comparison: bool = False,
        kernel_comparison: bool = False,
    ) -> None:
        subparser.add_argument("--input", type=Path, default=Path("results/raw"))
        subparser.add_argument("--output", type=Path, default=Path("results/plots"))
        subparser.add_argument(
            "--metric",
            choices=METRICS,
            action="append",
            help="metric to plot; repeat as needed (default: all available metrics; enqueue_ms is async-only)",
        )
        if kernel_comparison:
            subparser.add_argument(
                "--kernel", "--kernels", nargs="+", action="extend", required=True,
                help="at least two distinct kernel names, in bar order",
            )
        else:
            subparser.add_argument("--kernel", action="append")
        subparser.add_argument("--backend", action="append")
        subparser.add_argument("--compiler", action="append", required=comparison)
        if comparison:
            subparser.set_defaults(compiler_tag=None)
        else:
            subparser.add_argument("--compiler-tag", action="append")
        subparser.add_argument("--architecture", action="append")
        subparser.add_argument("--size", action="append", type=int)
        subparser.add_argument("--blocks", action="append", type=int)
        subparser.add_argument("--threads", action="append", type=int)
        subparser.add_argument("--samples", action="append", type=int)
        subparser.add_argument("--batch-size", action="append", type=int,
                               help="filter batch size; 0 selects legacy single-run data")
        subparser.add_argument("--warmups", action="append", type=int)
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

    for command, help_text in (
        ("summary", "Plot run comparisons"),
        ("stddev", "Plot standard deviation across all recorded samples in the summary grid"),
        ("compare-versions", "Compare versions of one compiler side by side"),
        ("compare-kernels", "Compare kernels with matching compiler versions"),
    ):
        summary = subparsers.add_parser(command, help=help_text)
        comparison = command == "compare-versions"
        add_common(summary, comparison=comparison,
                   kernel_comparison=command == "compare-kernels")
        if comparison:
            summary.add_argument("--versions", nargs="+", required=True,
                                 help="at least two exact compiler versions, in bar order")
        if command == "stddev":
            summary.set_defaults(stat="stddev", trim_percent=0.0, q1q3=False)
            summary.add_argument(
                "--x-parameter",
                help="kernel parameter for the x-axis (default: size or the only parameter)",
            )
            continue
        selection = summary.add_mutually_exclusive_group()
        selection.add_argument("--trim-percent", type=float, default=0.0)
        selection.add_argument(
            "--q1q3", action="store_true",
            help="use only values between each run's Q1 and Q3, inclusive",
        )
        summary.add_argument(
            "--x-parameter",
            help="kernel parameter for the x-axis (default: size or the only parameter)",
        )
        summary.add_argument("--stat", choices=["median", "mean"], default="mean")

    trace = subparsers.add_parser("trace", help="Plot every sample in run order")
    add_common(trace)

    return parser


def _filter_results(results: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    filters = {
        "kernel": args.kernel,
        "backend": args.backend,
        "compiler": args.compiler,
        "compiler_tag": args.compiler_tag,
        "architecture": args.architecture,
        "size": args.size,
        "blocks": args.blocks,
        "threads": args.threads,
        "samples": args.samples,
        "batch_size": args.batch_size,
        "warmups": args.warmups,
    }
    filtered = results
    for column, values in filters.items():
        if values:
            normalized = (
                [value.lower() for value in values]
                if column in {"backend", "compiler", "compiler_tag"}
                else values
            )
            source = (
                filtered[column].str.lower()
                if column in {"backend", "compiler", "compiler_tag"}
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


def _filter_versions(results: pd.DataFrame, versions: list[str]) -> pd.DataFrame:
    available = set(results["compiler_version"])
    missing = [version for version in versions if version not in available]
    if missing:
        raise ValueError(
            f"No matching data for compiler version(s): {', '.join(missing)}; "
            f"available versions: {', '.join(sorted(available))}"
        )
    return results[results["compiler_version"].isin(versions)]


def _file_part(value: object) -> str:
    if (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and float(value).is_integer()
    ):
        value = int(value)
    return re.sub(r"[^A-Za-z0-9._+\-]+", "-", str(value)).strip("-")


def _joined_values(values: pd.Series) -> str:
    unique = values.drop_duplicates().tolist()
    try:
        unique.sort()
    except TypeError:
        unique.sort(key=str)
    return "+".join(_file_part(value) for value in unique)


def _compiler_signature(results: pd.DataFrame) -> str:
    compiler_tags = set(results["compiler_tag"])
    return "+".join(sorted(_file_part(value) for value in compiler_tags))


def _available_metrics(results: pd.DataFrame, requested: list[str] | None) -> list[str]:
    """Optional metrics are rendered only where measurements actually exist."""
    return [metric for metric in requested or METRICS
            if metric in results and results[metric].notna().any()]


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


def _save_figure(
    figure: object,
    path: Path,
    show: bool,
    figures: list[object],
    pyplot: object,
) -> None:
    # Finish rendering before creating any output directories.
    with BytesIO() as buffer:
        figure.savefig(
            buffer, format=path.suffix.lstrip("."), dpi=300, bbox_inches="tight"
        )
        missing_directories = []
        directory = path.parent
        while not directory.exists():
            missing_directories.append(directory)
            directory = directory.parent
        temporary_path = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
                temporary_path = Path(output.name)
                output.write(buffer.getbuffer())
            temporary_path.replace(path)
        except OSError:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            for directory in missing_directories:
                try:
                    directory.rmdir()
                except OSError:
                    pass
            raise
    print(path)
    if show:
        figures.append(figure)
    else:
        pyplot.close(figure)


def _render_summaries(
    results: pd.DataFrame,
    args: argparse.Namespace,
    summary_plot: object,
    pyplot: object,
) -> list[object]:
    comparison = args.command == "compare-versions"
    if args.q1q3:
        reduction = "q1q3"
    elif args.trim_percent:
        reduction = f"trim{args.trim_percent:g}"
    else:
        reduction = "raw"
    figures: list[object] = []
    for kernel in sorted(results["kernel"].unique()):
        kernel_results = results[results["kernel"] == kernel]
        x_parameter = _select_x_parameter(kernel_results, args.x_parameter)
        parameters = kernel_parameter_columns(kernel_results)
        configuration_columns = [*PLOT_CONFIGURATION_COLUMNS]
        if comparison:
            configuration_columns.append("backend")
        configurations = kernel_results.groupby(configuration_columns, sort=True, dropna=False)
        for values, configuration_results in configurations:
            configuration = dict(zip(configuration_columns, values))
            compilers = _compiler_signature(results if comparison else configuration_results)
            parameter_parts = [
                f"x-{x_parameter}-{_joined_values(configuration_results[x_parameter])}"
            ]
            parameter_parts.extend(
                f"{parameter}-{_joined_values(configuration_results[parameter])}"
                for parameter in parameters
                if parameter != x_parameter
            )
            control_parts = [
                f"b{configuration['blocks']}",
                f"t{_joined_values(configuration_results['threads'])}",
                f"s{configuration['samples']}",
                f"w{configuration['warmups']}",
                f"batch{configuration['batch_size']}",
            ]
            plot_reduction = "batch-medians-iqr" if configuration["batch_size"] else reduction
            plot_statistic = "median" if configuration["batch_size"] else args.stat
            if comparison:
                control_parts.insert(0, f"backend-{_file_part(configuration['backend'])}")
            plot_type = args.command
            plot_name = "_".join(
                [
                    f"{plot_type}-{plot_reduction}-{plot_statistic}",
                    compilers,
                    *parameter_parts,
                    *control_parts,
                ]
            )
            plot_directory = (
                args.output
                / _file_part(configuration["architecture"])
                / _file_part(kernel)
                / plot_name
            )
            for metric in _available_metrics(configuration_results, args.metric):
                if uses_batches(configuration_results):
                    metric_results = configuration_results
                elif args.q1q3:
                    metric_results = retain_q1_q3(configuration_results, metric)
                else:
                    metric_results = trim_farthest_from_median(
                        configuration_results, metric, args.trim_percent
                    )
                comparison_options = (
                    {"comparison_versions": args.versions,
                     "reference_results": configuration_results}
                    if comparison else {}
                )
                figure = summary_plot(
                    metric_results,
                    kernel,
                    configuration,
                    x_parameter,
                    metric,
                    args.stat,
                    args.trim_percent,
                    args.q1q3,
                    **comparison_options,
                )
                _save_figure(
                    figure,
                    plot_directory / f"{metric}.{args.format}",
                    args.show,
                    figures,
                    pyplot,
                )
    return figures


def _render_kernel_comparisons(results, args, summary_plot, pyplot):
    missing = set(args.kernels) - set(results["kernel"])
    if missing:
        raise ValueError(f"No matching data for kernels: {', '.join(sorted(missing))}")
    x_parameter = _select_x_parameter(results, args.x_parameter)
    parameters = kernel_parameter_columns(results)
    reduction = "q1q3" if args.q1q3 else f"trim{args.trim_percent:g}" if args.trim_percent else "raw"
    columns = [*PLOT_CONFIGURATION_COLUMNS, "backend", "compiler_tag"]
    figures = []
    kernel_name = "+".join(args.kernels)
    for values, runs in results.groupby(columns, sort=True, dropna=False):
        configuration = dict(zip(columns, values))
        plot_reduction = "batch-medians-iqr" if configuration["batch_size"] else reduction
        plot_statistic = "median" if configuration["batch_size"] else args.stat
        parts = [f"compare-kernels-{plot_reduction}-{plot_statistic}",
                 _file_part(configuration["compiler_tag"]),
                 f"x-{x_parameter}-{_joined_values(runs[x_parameter])}"]
        parts.extend(f"{parameter}-{_joined_values(runs[parameter])}"
                     for parameter in parameters if parameter != x_parameter)
        parts.extend([f"backend-{configuration['backend']}",
                      f"b{configuration['blocks']}", f"t{_joined_values(runs['threads'])}",
                      f"s{configuration['samples']}", f"w{configuration['warmups']}",
                      f"batch{configuration['batch_size']}"])
        directory = args.output / _file_part(configuration["architecture"]) / _file_part(kernel_name) / "_".join(parts)
        for metric in _available_metrics(runs, args.metric):
            metric_runs = runs[runs[metric].notna()]
            selected = (metric_runs if uses_batches(metric_runs) else
                        retain_q1_q3(metric_runs, metric) if args.q1q3 else
                        trim_farthest_from_median(metric_runs, metric, args.trim_percent))
            figure = summary_plot(selected, kernel_name, configuration, x_parameter,
                                  metric, args.stat, args.trim_percent, args.q1q3,
                                  comparison_kernels=args.kernels, reference_results=runs)
            _save_figure(figure, directory / f"{metric}.{args.format}",
                         args.show, figures, pyplot)
    return figures


def _render_traces(
    results: pd.DataFrame,
    args: argparse.Namespace,
    trace_plot: object,
    pyplot: object,
) -> list[object]:
    figures: list[object] = []
    for kernel in sorted(results["kernel"].unique()):
        kernel_results = results[results["kernel"] == kernel]
        parameters = sorted(kernel_parameter_columns(kernel_results))
        configuration_columns = ["architecture", *parameters, *TRACE_CONTROL_COLUMNS]
        configurations = kernel_results.groupby(
            configuration_columns, sort=True, dropna=False
        )
        for values, configuration_results in configurations:
            configuration = dict(zip(configuration_columns, values))
            compilers = _compiler_signature(configuration_results)
            parameter_parts = [
                f"{parameter}-{_joined_values(configuration_results[parameter])}"
                for parameter in parameters
            ]
            control_parts = [
                f"b{configuration['blocks']}",
                f"t{configuration['threads']}",
                f"s{configuration['samples']}",
                f"w{configuration['warmups']}",
                f"batch{configuration['batch_size']}",
            ]
            plot_name = "_".join(
                ["trace", compilers, *parameter_parts, *control_parts]
            )
            plot_directory = (
                args.output
                / _file_part(configuration["architecture"])
                / _file_part(kernel)
                / plot_name
            )
            for metric in _available_metrics(configuration_results, args.metric):
                figure = trace_plot(
                    configuration_results, kernel, configuration, metric
                )
                _save_figure(
                    figure,
                    plot_directory / f"{metric}.{args.format}",
                    args.show,
                    figures,
                    pyplot,
                )
    return figures


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    try:
        if args.command == "compare-kernels":
            args.kernel = [name.strip() for token in args.kernel
                           for name in token.split(",") if name.strip()]
            if len(args.kernel) < 2 or len(set(args.kernel)) != len(args.kernel):
                raise ValueError("--kernel requires at least two distinct kernel names")
            args.kernels = args.kernel
        if args.command == "compare-versions":
            if len(args.compiler) != 1:
                raise ValueError("compare-versions requires exactly one compiler family")
            if len(args.versions) < 2 or len(set(args.versions)) != len(args.versions):
                raise ValueError("--versions requires at least two distinct compiler versions")
        if not args.show:
            import matplotlib

            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from .plots import summary_plot, trace_plot

        results = _filter_results(load_results(args.input), args)
        if args.command == "compare-versions":
            results = _filter_versions(results, args.versions)
        if args.metric:
            unavailable = set(args.metric) - set(_available_metrics(results, args.metric))
            if unavailable:
                raise ValueError(f"No measurements for requested metrics: {', '.join(sorted(unavailable))}; "
                                 "enqueue_ms is available only for asynchronous mini-apps")
        if args.command != "trace":
            require_complete_batches(results)
            if args.command == "stddev" and uses_batches(results):
                raise ValueError("stddev describes legacy raw runs; use --batch-size 0 for legacy "
                                 "data or summary for median-of-medians with IQR error bars")
            if uses_batches(results) and (args.q1q3 or args.trim_percent or args.stat != "median"):
                import sys
                print("Batched results use the median of batch medians and IQR error bars; "
                      "--stat/--q1q3/--trim-percent apply only to legacy data.", file=sys.stderr)
        if args.command == "compare-kernels":
            figures = _render_kernel_comparisons(results, args, summary_plot, plt)
        elif args.command in {"summary", "stddev", "compare-versions"}:
            figures = _render_summaries(
                results, args, summary_plot, plt
            )
        else:
            figures = _render_traces(results, args, trace_plot, plt)
        if args.show:
            plt.show()
        for figure in figures:
            plt.close(figure)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        raise SystemExit(f"error: {error}") from error
