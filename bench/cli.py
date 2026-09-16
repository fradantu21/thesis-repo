from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any

import yaml

from .executables import discover_executables, select_executable
from .results import experiment_csv_path, run_experiment


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parameter(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("parameters must use KEY=VALUE")
    key, parameter_value = value.split("=", 1)
    if not key or not parameter_value:
        raise argparse.ArgumentTypeError("parameters must use non-empty KEY=VALUE")
    return key, parameter_value


def _extra_parameters(tokens: list[str]) -> dict[str, str]:
    parameters: dict[str, str] = {}
    index = 0
    while index < len(tokens):
        key = tokens[index]
        if not key.startswith("--") or index + 1 >= len(tokens):
            raise ValueError(f"Kernel options must use --key value: {' '.join(tokens)}")
        parameters[key[2:]] = tokens[index + 1]
        index += 2
    return parameters


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kernel-bench")
    parser.add_argument("--build-root", type=Path, default=PROJECT_ROOT / "build")
    parser.add_argument("--results-root", type=Path, default=PROJECT_ROOT / "results" / "raw")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list", help="list discovered benchmark executables")

    run = subparsers.add_parser("run", help="run one benchmark configuration")
    run.add_argument("--kernel", required=True)
    run.add_argument("--backend", choices=["cuda", "openmp"], required=True)
    run.add_argument("--compiler")
    run.add_argument("--architecture", help="for example sm_75")
    run.add_argument("--blocks", type=int, default=128)
    run.add_argument("--threads", type=int, default=256)
    run.add_argument("--samples", type=int, default=1000)
    run.add_argument("--warmups", type=int, default=10)
    run.add_argument("--param", action="append", type=_parameter, default=[])

    sweep = subparsers.add_parser("sweep", help="run a YAML experiment matrix")
    sweep.add_argument("--config", type=Path, required=True)
    sweep.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip combinations whose destination CSV already exists (contents are not checked)",
    )
    return parser


def _run_single(args: argparse.Namespace, extra: list[str]) -> Path:
    parameters = dict(args.param)
    parameters.update(_extra_parameters(extra))
    executable = select_executable(
        discover_executables(args.build_root),
        args.kernel,
        args.backend,
        args.compiler,
        args.architecture,
    )
    return run_experiment(
        executable,
        PROJECT_ROOT,
        args.results_root,
        args.blocks,
        args.threads,
        args.samples,
        args.warmups,
        parameters,
    )


def _run_sweep(args: argparse.Namespace) -> list[Path]:
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Sweep configuration must be a YAML mapping")

    executables = discover_executables(args.build_root)
    kernel = config["kernel"]
    backends = _as_list(config["backends"])
    blocks_values = _as_list(config.get("blocks", 128))
    threads_values = _as_list(config.get("threads", 256))
    samples = int(config.get("samples", 1000))
    warmups = int(config.get("warmups", 10))
    parameter_matrix = config.get("parameters", {})
    compilers = config.get("compilers", {})
    architectures = config.get("architectures", {})
    if not isinstance(parameter_matrix, dict):
        raise ValueError("parameters must be a YAML mapping")
    if not isinstance(compilers, dict):
        raise ValueError("compilers must be a YAML mapping")
    if not isinstance(architectures, dict):
        raise ValueError("architectures must be a YAML mapping")
    parameter_names = list(parameter_matrix)
    parameter_values = [_as_list(parameter_matrix[name]) for name in parameter_names]

    if not backends or any(backend not in ("cuda", "openmp") for backend in backends):
        raise ValueError("backends must be a non-empty list containing cuda or openmp")
    if not blocks_values or any(int(blocks) <= 0 for blocks in blocks_values):
        raise ValueError("blocks must contain positive integers")
    if not threads_values or any(int(threads) <= 0 for threads in threads_values):
        raise ValueError("threads must contain positive integers")
    if samples <= 0 or warmups < 0:
        raise ValueError("samples must be positive; warmups cannot be negative")
    for name, values in zip(parameter_names, parameter_values):
        if not values:
            raise ValueError(f"parameter {name} must contain at least one value")
    for backend in backends:
        if isinstance(compilers, dict) and backend in compilers and not _as_list(compilers[backend]):
            raise ValueError(f"compilers.{backend} cannot be empty")

    result_paths: list[Path] = []
    for backend in backends:
        backend_compilers = _as_list(compilers.get(backend, None))
        architecture = architectures.get(backend)
        for compiler, blocks, threads, values in itertools.product(
            backend_compilers,
            blocks_values,
            threads_values,
            itertools.product(*parameter_values),
        ):
            parameters = dict(zip(parameter_names, map(str, values)))
            executable = select_executable(
                executables, kernel, backend, compiler, architecture
            )
            if args.skip_existing:
                csv_path = experiment_csv_path(
                    executable,
                    args.results_root,
                    int(blocks),
                    int(threads),
                    samples,
                    warmups,
                    parameters,
                )
                if csv_path.is_file():
                    print(f"Skipping existing result: {csv_path}")
                    continue
            result_paths.append(
                run_experiment(
                    executable,
                    PROJECT_ROOT,
                    args.results_root,
                    int(blocks),
                    int(threads),
                    samples,
                    warmups,
                    parameters,
                )
            )
    return result_paths


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args, extra = parser.parse_known_args(argv)
    try:
        if args.command == "list":
            if extra:
                parser.error(f"unrecognized arguments: {' '.join(extra)}")
            executables = discover_executables(args.build_root)
            if not executables:
                print(f"No benchmark executables found under {args.build_root}")
                return 1
            for executable in executables:
                metadata = executable.metadata
                print(
                    f"{metadata['kernel']:<20} {metadata['backend']:<8} "
                    f"{executable.compiler_tag:<20} {metadata['gpu_architecture']:<6} "
                    f"{executable.path}"
                )
            return 0
        if args.command == "run":
            path = _run_single(args, extra)
            print(f"Results saved to {path}")
            return 0
        if extra:
            parser.error(f"unrecognized arguments: {' '.join(extra)}")
        for path in _run_sweep(args):
            print(f"Results saved to {path}")
        return 0
    except (ValueError, KeyError, OSError, RuntimeError, yaml.YAMLError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
