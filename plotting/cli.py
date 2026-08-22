from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from .data import METRICS, load_results, trim_farthest_from_median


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
        subparser.add_argument("--backend", action="append")
        subparser.add_argument("--compiler", action="append")
        subparser.add_argument("--size", action="append", type=int)
        subparser.add_argument("--threads", action="append", type=int)
        subparser.add_argument("--format", choices=["png", "pdf", "svg"], default="png")
        subparser.add_argument("--show", action="store_true")

    summary = subparsers.add_parser("summary", help="Plot run comparisons")
    add_common(summary)
    summary.add_argument("--stat", choices=["median", "mean"], default="median")

    return parser


def _filter_results(results: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    filters = {
        "backend": args.backend,
        "compiler": args.compiler,
        "size": args.size,
        "threads": args.threads,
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
    if filtered.empty:
        raise ValueError("No samples match the requested filters")
    return filtered


def _file_part(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-")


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
        for metric in args.metric or METRICS:
            metric_results = trim_farthest_from_median(
                results, metric, args.trim_percent
            )
            figure = summary_plot(
                metric_results, metric, args.stat, args.trim_percent
            )
            figures.append(figure)
            stem = _file_part(f"summary__{metric}__{args.stat}__{trim_name}")
            figure_path = args.output / f"{stem}.{args.format}"
            figure.savefig(figure_path, dpi=300, bbox_inches="tight")
            print(figure_path)
        if args.show:
            plt.show()
        for figure in figures:
            plt.close(figure)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        raise SystemExit(f"error: {error}") from error
