from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any

import yaml

from .executables import discover_executables, select_executable
from .results import experiment_csv_path, run_experiment, existing_batch_is_complete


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
    run.add_argument("--backend", choices=["cuda", "openmp", "openmp-cpu"], required=True)
    run.add_argument("--compiler")
    run.add_argument("--architecture", help="for example sm_75 or cpu")
    run.add_argument("--blocks", type=int, default=128)
    run.add_argument("--threads", type=int, default=256)
    run.add_argument("--samples", type=int, default=1000)
    run.add_argument("--warmups", type=int, default=10)
    run.add_argument("--batch-size", type=int, default=20)
    run.add_argument("--param", action="append", type=_parameter, default=[])

    sweep = subparsers.add_parser("sweep", help="run a YAML experiment matrix")
    sweep.add_argument("--config", type=Path, required=True)
    sweep.add_argument("--batch-size", type=int, help="samples per invocation (default: config batch_size or 20)")
    sweep.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip complete, validated batch CSVs; resume missing or invalid batches",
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
    if args.samples <= 0 or args.batch_size <= 0 or args.warmups < 0:
        raise ValueError("samples and batch-size must be positive; warmups cannot be negative")
    paths = []
    for batch_index, offset in enumerate(range(0, args.samples, args.batch_size)):
        path = run_experiment(
            executable, PROJECT_ROOT, args.results_root, args.blocks, args.threads,
            min(args.batch_size, args.samples - offset), args.warmups, parameters,
            batch_index=batch_index, batch_size=args.batch_size, total_samples=args.samples,
        )
        paths.append(path)
        print(f"Results saved to {path}", flush=True)
    return paths[-1]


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
    batch_size = int(args.batch_size if args.batch_size is not None else config.get("batch_size", 20))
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

    if not backends or any(backend not in ("cuda", "openmp", "openmp-cpu") for backend in backends):
        raise ValueError("backends must be a non-empty list containing cuda, openmp or openmp-cpu")
    if not blocks_values or any(int(blocks) <= 0 for blocks in blocks_values):
        raise ValueError("blocks must contain positive integers")
    if not threads_values or any(int(threads) <= 0 for threads in threads_values):
        raise ValueError("threads must contain positive integers")
    if samples <= 0 or warmups < 0 or batch_size <= 0:
        raise ValueError("samples and batch_size must be positive; warmups cannot be negative")
    for name, values in zip(parameter_names, parameter_values):
        if not values:
            raise ValueError(f"parameter {name} must contain at least one value")
    for backend in backends:
        if isinstance(compilers, dict) and backend in compilers and not _as_list(compilers[backend]):
            raise ValueError(f"compilers.{backend} cannot be empty")

    # Resolve the compiler rotation first, including CUDA in the same rotation.
    rotation = []
    for backend in backends:
        for compiler in _as_list(compilers.get(backend, None)):
            rotation.append(select_executable(
                executables, kernel, backend, compiler, architectures.get(backend)
            ))
    identities = [(item.metadata["backend"], item.compiler_tag,
                   item.metadata["gpu_architecture"]) for item in rotation]
    if len(set(identities)) != len(identities):
        raise ValueError("Compiler selectors resolve to duplicate executable identities")

    result_paths: list[Path] = []
    for blocks, threads, values in itertools.product(
        blocks_values, threads_values, itertools.product(*parameter_values)
    ):
        parameters = dict(zip(parameter_names, map(str, values)))
        for batch_index, offset in enumerate(range(0, samples, batch_size)):
            batch_samples = min(batch_size, samples - offset)
            for executable in rotation:
                csv_path = experiment_csv_path(
                    executable, args.results_root, int(blocks), int(threads),
                    samples, warmups, parameters, batch_index=batch_index,
                    batch_size=batch_size,
                )
                if args.skip_existing and existing_batch_is_complete(
                    csv_path, batch_samples, executable
                ):
                    print(f"Skipping existing batch: {csv_path}", flush=True)
                    continue
                print(f"Running {executable.metadata['backend']}/{executable.compiler_tag} "
                      f"batch {batch_index + 1}/{(samples + batch_size - 1) // batch_size} "
                      f"({batch_samples} samples): {parameters}, blocks={blocks}, threads={threads}",
                      flush=True)
                path = run_experiment(
                    executable, PROJECT_ROOT, args.results_root, int(blocks), int(threads),
                    batch_samples, warmups, parameters, batch_index=batch_index,
                    batch_size=batch_size, total_samples=samples,
                )
                result_paths.append(path)
                print(f"Results saved to {path}", flush=True)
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
            _run_single(args, extra)
            return 0
        if extra:
            parser.error(f"unrecognized arguments: {' '.join(extra)}")
        _run_sweep(args)
        return 0
    except (ValueError, KeyError, OSError, RuntimeError, yaml.YAMLError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
