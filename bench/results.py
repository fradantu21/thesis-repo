from __future__ import annotations

import csv
import io
import math
import os
import re
import subprocess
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
    architecture = executable.metadata["gpu_architecture"].replace("_", "")
    implementation = f"{executable.metadata['backend']}-{executable.compiler_tag}"
    result_dir = (
        results_root
        / architecture
        / executable.metadata["kernel"]
        / implementation
    )
    result_dir.mkdir(parents=True, exist_ok=True)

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
    csv_path = result_dir / ("_".join(name_parts) + ".csv")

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
    csv_path.write_text(process.stdout, encoding="utf-8")
    return csv_path
