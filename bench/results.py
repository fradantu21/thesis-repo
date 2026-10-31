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
ASYNC_KERNELS = {"heat_diffusion_async", "heat_diffusion_task"}


def validate_csv(
    output: str, expected_samples: int, expected_kernel: str, expected_backend: str
) -> None:
    reader = csv.DictReader(io.StringIO(output))
    expected_columns = CSV_COLUMNS + (["enqueue_ms"] if expected_kernel in ASYNC_KERNELS else [])
    if reader.fieldnames != expected_columns:
        raise ValueError(f"Unexpected CSV header: {reader.fieldnames}; expected {expected_columns}. "
                         "Rebuild executables after changing timing columns.")
    rows = list(reader)
    if len(rows) != expected_samples:
        raise ValueError(f"Expected {expected_samples} samples, received {len(rows)}")
    for index, row in enumerate(rows):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed CSV row at sample {index}")
        if row["benchmark"] != expected_kernel or row["backend"] != expected_backend:
            raise ValueError(
                f"Unexpected benchmark identity at sample {index}: "
                f"{row['benchmark']}/{row['backend']}"
            )
        if row["sample"] != str(index):
            raise ValueError(f"Unexpected sample index {row['sample']} at row {index}")
        if row["correct"] != "true":
            raise ValueError(f"Incorrect result reported at sample {index}")
        for column in expected_columns[4:]:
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
    libraries = ["libstdc++.so", "libgcc_s.so.1", "libgomp.so"]
    if executable.metadata["backend"] == "openmp":
        libraries.append("libgomp-plugin-nvptx.so")
    for library in libraries:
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
    reader = csv.DictReader(io.StringIO(output))
    columns = reader.fieldnames or CSV_COLUMNS
    writer = csv.DictWriter(formatted, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in reader:
        for column in columns[4:]:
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
    *,
    batch_index: int | None = None,
    batch_size: int = 20,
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
    if batch_index is not None:
        name_parts.extend([f"batch-{batch_index}", f"batchsize-{batch_size}"])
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
    *,
    batch_index: int | None = None,
    batch_size: int = 20,
    total_samples: int | None = None,
) -> Path:
    csv_path = experiment_csv_path(
        executable, results_root, blocks, threads,
        samples if total_samples is None else total_samples, warmups, kernel_parameters,
        batch_index=batch_index, batch_size=batch_size,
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
    backend = executable.metadata["backend"]
    if backend == "openmp" and "host_threads" in kernel_parameters:
        host_workers = int(kernel_parameters["host_threads"])
        if host_workers <= 0:
            raise ValueError("host_threads must be positive")
        allocated = environment.get("SLURM_CPUS_PER_TASK")
        if allocated and host_workers > int(allocated):
            raise ValueError(
                f"GPU task benchmark requests {host_workers} host workers but Slurm "
                f"allocated {allocated} CPUs per task; submit the matching config "
                "with ./submit_node09.sh or request enough CPUs"
            )
    if backend == "openmp":
        environment["OMP_TARGET_OFFLOAD"] = "MANDATORY"
    elif backend == "openmp-cpu":
        environment.pop("OMP_TARGET_OFFLOAD", None)
        environment["OMP_NUM_THREADS"] = str(threads)
        environment["OMP_DYNAMIC"] = "FALSE"
        thread_limit = environment.get("OMP_THREAD_LIMIT")
        if thread_limit and threads > int(thread_limit):
            raise ValueError(
                f"CPU benchmark requests {threads} workers but OMP_THREAD_LIMIT={thread_limit}; "
                "raise or unset that limit before running"
            )
        allocated = environment.get("SLURM_CPUS_PER_TASK")
        if allocated and threads > int(allocated):
            raise ValueError(
                f"CPU benchmark requests {threads} workers but Slurm allocated "
                f"{allocated} CPUs per task; request --cpus-per-task={threads} "
                "or submit the CPU config with ./submit_node09.sh"
            )
    if backend in {"openmp", "openmp-cpu"}:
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


def existing_batch_is_complete(
    path: Path, samples: int, executable: BenchmarkExecutable
) -> bool:
    if not path.is_file():
        return False
    try:
        validate_csv(path.read_text(encoding="utf-8"), samples,
                     executable.metadata["kernel"], executable.metadata["backend"])
    except (ValueError, OSError):
        print(f"Incomplete or invalid batch will be rerun: {path}", flush=True)
        return False
    return True
