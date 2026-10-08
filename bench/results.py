from __future__ import annotations

import csv
import io
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

from .executables import BenchmarkExecutable


CSV_COLUMNS = [
    "benchmark",
    "backend",
    "correct",
    "sample",
    "kernel_ms",
    "htod_ms",
    "dtoh_ms",
    "allocation_ms",
]


def validate_csv(
    output: str, expected_samples: int, expected_kernel: str, expected_backend: str
) -> None:
    reader = csv.DictReader(io.StringIO(output))
    if reader.fieldnames != CSV_COLUMNS:
        raise ValueError(f"Unexpected CSV header: {reader.fieldnames}")
    rows = list(reader)
    if len(rows) != expected_samples:
        raise ValueError(f"Expected {expected_samples} samples, received {len(rows)}")
    for index, row in enumerate(rows):
        if row["benchmark"] != expected_kernel or row["backend"] != expected_backend:
            raise ValueError(
                f"Unexpected benchmark identity at sample {index}: "
                f"{row['benchmark']}/{row['backend']}"
            )
        if row["sample"] != str(index):
            raise ValueError(f"Unexpected sample index {row['sample']} at row {index}")
        if row["correct"] != "true":
            raise ValueError(f"Incorrect result reported at sample {index}")
        for column in CSV_COLUMNS[4:]:
            timing = float(row[column])
            if not math.isfinite(timing) or timing < 0:
                raise ValueError(f"Invalid {column} value at sample {index}: {timing}")


def _filename_part(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-")


def _gnu_runtime_library_dirs(executable: BenchmarkExecutable) -> list[str]:
    compiler = executable.metadata["compiler"]
    if compiler.get("id") != "GNU":
        return []

    compiler_path = compiler.get("path")
    if not compiler_path:
        raise RuntimeError("GCC executable metadata does not contain its compiler path")

    directories: list[str] = []
    for library in (
        "libstdc++.so",
        "libgcc_s.so.1",
        "libgomp.so",
        "libgomp-plugin-nvptx.so",
    ):
        try:
            result = subprocess.run(
                [str(compiler_path), f"-print-file-name={library}"],
                capture_output=True,
                text=True,
                check=True,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError(
                f"Could not locate GCC runtime library {library} using {compiler_path}: {error}"
            ) from error
        resolved = Path(result.stdout.strip())
        if resolved.is_file():
            directory = str(resolved.resolve().parent)
            if directory not in directories:
                directories.append(directory)
    return directories


def _format_csv(output: str) -> str:
    formatted = io.StringIO()
    writer = csv.DictWriter(formatted, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in csv.DictReader(io.StringIO(output)):
        for column in CSV_COLUMNS[4:]:
            row[column] = f"{float(row[column]):.6f}"
        writer.writerow(row)
    return formatted.getvalue()


def experiment_csv_path(
    executable: BenchmarkExecutable,
    results_root: Path,
    blocks: int,
    threads: int,
    samples: int,
    warmups: int,
    kernel_parameters: dict[str, str],
) -> Path:
    """Return the exact result destination without creating directories."""
    architecture = executable.metadata["gpu_architecture"].replace("_", "")
    implementation = f"{executable.metadata['backend']}-{executable.compiler_tag}"
    result_dir = (
        results_root
        / architecture
        / executable.metadata["kernel"]
        / implementation
    )
    parameter_part = "+".join(
        f"{_filename_part(key)}-{_filename_part(value)}"
        for key, value in sorted(kernel_parameters.items())
    )
    name_parts = [
        *([parameter_part] if parameter_part else []),
        f"b{blocks}",
        f"t{threads}",
        f"s{samples}",
        f"w{warmups}",
    ]
    return result_dir / ("_".join(name_parts) + ".csv")


def run_experiment(
    executable: BenchmarkExecutable,
    project_root: Path,
    results_root: Path,
    blocks: int,
    threads: int,
    samples: int,
    warmups: int,
    kernel_parameters: dict[str, str],
) -> Path:
    csv_path = experiment_csv_path(
        executable, results_root, blocks, threads, samples, warmups, kernel_parameters
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        str(executable.path),
        "--blocks", str(blocks),
        "--threads", str(threads),
        "--samples", str(samples),
        "--warmups", str(warmups),
    ]
    for key, value in sorted(kernel_parameters.items()):
        command.extend([f"--{key}", str(value)])

    environment = os.environ.copy()
    if executable.metadata["backend"] == "openmp":
        environment["OMP_TARGET_OFFLOAD"] = "MANDATORY"
        runtime_dirs = _gnu_runtime_library_dirs(executable)
        if runtime_dirs:
            inherited_dirs = environment.get("LD_LIBRARY_PATH", "").split(os.pathsep)
            environment["LD_LIBRARY_PATH"] = os.pathsep.join(
                [*runtime_dirs, *(directory for directory in inherited_dirs if directory)]
            )

    try:
        process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            cwd=project_root,
            env=environment,
        )
    except OSError as error:
        raise RuntimeError(f"Could not start {executable.path}: {error}") from error
    if process.returncode != 0:
        raise RuntimeError(
            f"Benchmark {executable.path.name} exited with {process.returncode}: "
            f"{process.stderr.strip()}"
        )

    validate_csv(
        process.stdout,
        samples,
        executable.metadata["kernel"],
        executable.metadata["backend"],
    )
    # Publish only complete CSVs: a requeued job must not skip a partial write.
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=csv_path.parent,
            prefix=f".{csv_path.name}.", suffix=".tmp", delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(_format_csv(process.stdout))
        temporary_path.replace(csv_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return csv_path
