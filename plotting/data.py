from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd


RAW_COLUMNS = [
    "benchmark",
    "backend",
    "correct",
    "sample",
    "kernel_ms",
    "htod_ms",
    "dtoh_ms",
    "allocation_ms",
]
TIMING_COLUMNS = ["htod_ms", "allocation_ms", "dtoh_ms", "kernel_ms"]
METRICS = [*TIMING_COLUMNS]
RUN_CONTROLS = {"blocks", "threads", "samples", "warmups"}
RUN_CONTROL_PREFIXES = {
    "b": "blocks",
    "t": "threads",
    "s": "samples",
    "w": "warmups",
}
RESULT_METADATA_COLUMNS = {
    "kernel",
    "compiler",
    "compiler_version",
    "compiler_tag",
    "architecture",
    "run_id",
    *RUN_CONTROLS,
}


def _parse_filename(path: Path) -> dict[str, object]:
    metadata: dict[str, object] = {}
    sections = path.stem.rsplit("_", 4)
    if len(sections) == 5:
        parameter_parts = sections[0].split("+")
        parts = [*parameter_parts, *sections[1:]]
    elif len(sections) == 4:
        parts = sections
    else:
        raise ValueError(f"Invalid result filename {path.name!r}")

    for part in parts:
        prefix = part[:1]
        if prefix in RUN_CONTROL_PREFIXES and part[1:].isdigit():
            metadata[RUN_CONTROL_PREFIXES[prefix]] = int(part[1:])
            continue
        if "-" not in part:
            raise ValueError(f"Invalid result filename segment {part!r} in {path}")
        name, value = part.split("-", 1)
        if not name or not value:
            raise ValueError(f"Invalid result filename segment {part!r} in {path}")
        if name in RUN_CONTROLS:
            try:
                metadata[name] = int(value)
            except ValueError as error:
                raise ValueError(f"Invalid integer {name}={value!r} in {path}") from error
        else:
            metadata[name] = int(value) if value.isdigit() else value
    missing = RUN_CONTROLS - metadata.keys()
    if missing:
        raise ValueError(f"Missing filename fields {sorted(missing)} in {path}")
    return metadata


def _parse_path(path: Path, input_root: Path) -> dict[str, object]:
    try:
        relative = path.relative_to(input_root)
    except ValueError as error:
        raise ValueError(f"Result {path} is not below input root {input_root}") from error
    if len(relative.parts) != 4:
        raise ValueError(
            "Expected <architecture>/<kernel>/<backend>-<compiler>/<file>, "
            f"got {relative}"
        )
    architecture, kernel, implementation, _ = relative.parts
    backend, separator, compiler_tag = implementation.partition("-")
    if not separator or backend not in {"cuda", "openmp"}:
        raise ValueError(f"Invalid implementation directory {implementation!r} in {path}")
    compiler, separator, compiler_version = compiler_tag.partition("-")
    if not separator:
        compiler_version = ""
    return {
        "kernel": kernel,
        "backend": backend.lower(),
        "compiler": compiler.lower(),
        "compiler_version": compiler_version,
        "compiler_tag": compiler_tag,
        "architecture": architecture,
        "run_id": relative.as_posix(),
        **_parse_filename(path),
    }


def _validate_frame(frame: pd.DataFrame, metadata: dict[str, object], path: Path) -> None:
    if list(frame.columns) != RAW_COLUMNS:
        raise ValueError(f"Unexpected CSV header in {path}: {list(frame.columns)}")
    if len(frame) != metadata["samples"]:
        raise ValueError(
            f"Expected {metadata['samples']} samples in {path}, received {len(frame)}"
        )
    if frame.empty:
        raise ValueError(f"Result file is empty: {path}")
    if not frame["benchmark"].eq(metadata["kernel"]).all():
        raise ValueError(f"Benchmark column does not match path in {path}")
    if not frame["backend"].str.lower().eq(metadata["backend"]).all():
        raise ValueError(f"Backend column does not match path in {path}")
    correct = frame["correct"].astype(str).str.lower()
    if not correct.isin({"true", "1"}).all():
        raise ValueError(f"Incorrect result reported in {path}")

    expected_samples = pd.Series(range(len(frame)), dtype="int64")
    samples = pd.to_numeric(frame["sample"], errors="raise").reset_index(drop=True)
    if not samples.equals(expected_samples):
        raise ValueError(f"Sample indices are not sequential in {path}")

    for column in TIMING_COLUMNS:
        values = pd.to_numeric(frame[column], errors="raise")
        if values.lt(0).any() or not values.map(math.isfinite).all():
            raise ValueError(f"Invalid {column} value in {path}")


def _discover_result_paths(input_root: Path) -> list[Path]:
    paths: list[Path] = []
    legacy_paths: list[Path] = []
    for path in sorted(input_root.glob("**/*.csv")):
        parts = path.relative_to(input_root).parts
        # Legacy: <kernel>/<backend>/<compiler>/<architecture>/<file>.
        if len(parts) == 5 and parts[1] in {"cuda", "openmp"}:
            legacy_paths.append(path)
        else:
            # Keep unrecognized paths so _parse_path reports errors rather than
            # silently ignoring malformed files in the supported layout.
            paths.append(path)

    if legacy_paths:
        example = legacy_paths[0].relative_to(input_root)
        print(
            f"warning: Skipped {len(legacy_paths)} old-layout CSV file(s) below "
            f"{input_root} (e.g. {example}); only "
            "<architecture>/<kernel>/<backend>-<compiler>/<file> is supported.",
            file=sys.stderr,
        )
    if not paths:
        raise ValueError(
            f"No CSV result files in the supported layout below {input_root}; "
            "expected <architecture>/<kernel>/<backend>-<compiler>/<file>"
        )
    return paths


def load_results(input_root: Path) -> pd.DataFrame:
    """Load architecture-first CSVs and path metadata, skipping legacy paths."""
    input_root = input_root.resolve()
    paths = _discover_result_paths(input_root)

    frames: list[pd.DataFrame] = []
    for path in paths:
        metadata = _parse_path(path, input_root)
        frame = pd.read_csv(path)
        _validate_frame(frame, metadata, path)
        for column in ("sample", *TIMING_COLUMNS):
            frame[column] = pd.to_numeric(frame[column])
        frame["correct"] = True
        for name, value in metadata.items():
            frame[name] = value
        frames.append(frame)

    return pd.concat(frames, ignore_index=True, sort=False)


def kernel_parameter_columns(results: pd.DataFrame) -> list[str]:
    """Return filename-derived kernel parameter columns present in a result set."""
    excluded = set(RAW_COLUMNS) | RESULT_METADATA_COLUMNS
    return [
        column
        for column in results.columns
        if column not in excluded and not results[column].isna().all()
    ]


def implementation_key(backend: str, compiler: str) -> str:
    backend = backend.lower()
    compiler = compiler.lower()
    if backend == "cuda":
        return "cuda"
    aliases = {
        "clang": "openmp-clang",
        "gcc": "openmp-gcc",
        "gnu": "openmp-gcc",
        "nvc++": "openmp-nvhpc",
        "nvcpp": "openmp-nvhpc",
        "nvhpc": "openmp-nvhpc",
    }
    return aliases.get(compiler, f"{backend}-{compiler}")


def add_implementation_columns(results: pd.DataFrame) -> pd.DataFrame:
    labeled = results.copy()
    labeled["implementation"] = [
        implementation_key(backend, compiler)
        for backend, compiler in zip(labeled["backend"], labeled["compiler"])
    ]
    return labeled


def trim_farthest_from_median(
    results: pd.DataFrame, metric: str, percent: float
) -> pd.DataFrame:
    """Remove each run's samples farthest from its median for one metric."""
    if metric not in METRICS:
        raise ValueError(f"Unknown metric: {metric}")
    if not 0 <= percent < 100:
        raise ValueError("Trim percent must be at least 0 and less than 100")
    if "run_id" not in results:
        raise ValueError("Results do not contain run_id metadata")

    keep = pd.Series(True, index=results.index)
    for _, group in results.groupby("run_id", sort=True):
        remove_count = math.floor(len(group) * percent / 100)
        median = float(group[metric].median())
        deviations = (group[metric] - median).abs()
        removed_indices = deviations.sort_values(ascending=False, kind="stable").index[
            :remove_count
        ]
        keep.loc[removed_indices] = False
    return results.loc[keep].copy()


def retain_q1_q3(results: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Retain each run's values between its 25th and 75th percentiles."""
    if metric not in METRICS:
        raise ValueError(f"Unknown metric: {metric}")
    if "run_id" not in results:
        raise ValueError("Results do not contain run_id metadata")

    keep = pd.Series(False, index=results.index)
    for _, group in results.groupby("run_id", sort=True):
        q1 = group[metric].quantile(0.25)
        q3 = group[metric].quantile(0.75)
        keep.loc[group.index] = group[metric].between(q1, q3)
    return results.loc[keep].copy()
