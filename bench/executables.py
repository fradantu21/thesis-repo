from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BenchmarkExecutable:
    path: Path
    metadata: dict[str, Any]

    @property
    def compiler_tag(self) -> str:
        compiler = self.metadata["compiler"]
        names = {
            "Clang": "clang",
            "GNU": "gcc",
            "NVHPC": "nvhpc",
            "NVIDIA": "nvcc",
        }
        name = names.get(compiler["id"], compiler["id"].lower())
        return f"{name}-{compiler['version']}"


def discover_executables(build_root: Path) -> list[BenchmarkExecutable]:
    executables: list[BenchmarkExecutable] = []
    if not build_root.exists():
        return executables

    for path in sorted(build_root.glob("*/bin/*")):
        if not path.is_file() or not path.stat().st_mode & 0o111:
            continue
        try:
            result = subprocess.run(
                [str(path.resolve()), "--describe"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            metadata = json.loads(result.stdout)
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
            detail = getattr(error, "stderr", None)
            if isinstance(detail, bytes):
                detail = detail.decode(errors="replace")
            message = f"warning: Could not inspect executable {path}: {error}"
            if detail and detail.strip():
                message += f"\n{detail.strip()}"
            print(message, file=sys.stderr, flush=True)
            continue
        if metadata.get("schema_version") == 1:
            executables.append(BenchmarkExecutable(path.resolve(), metadata))
    return executables


def select_executable(
    executables: list[BenchmarkExecutable],
    kernel: str,
    backend: str,
    compiler: str | None = None,
    architecture: str | None = None,
) -> BenchmarkExecutable:
    matches = [
        executable
        for executable in executables
        if executable.metadata["kernel"] == kernel
        and executable.metadata["backend"] == backend
    ]
    if compiler:
        compiler_lower = compiler.lower()
        matches = [
            executable
            for executable in matches
            if executable.compiler_tag.lower() == compiler_lower
            or executable.compiler_tag.lower().startswith(compiler_lower + "-")
        ]
    if architecture:
        normalized = architecture.lower().replace("sm", "sm_").replace("__", "_")
        matches = [
            executable
            for executable in matches
            if executable.metadata["gpu_architecture"].lower() == normalized
        ]

    # Separate build presets can contain copies of the same benchmark binary
    # identity. The config selects by kernel/backend/compiler/architecture, so
    # prefer the first discovered path when all matches have that same identity.
    identities = {
        (
            executable.compiler_tag.lower(),
            executable.metadata["gpu_architecture"].lower(),
        )
        for executable in matches
    }
    if len(matches) > 1 and len(identities) == 1:
        matches = [min(matches, key=lambda executable: str(executable.path))]

    if not matches:
        raise ValueError(
            f"No executable found for kernel={kernel}, backend={backend}, "
            f"compiler={compiler or '*'}, architecture={architecture or '*'}"
        )
    if len(matches) > 1:
        choices = ", ".join(
            f"{item.compiler_tag}/{item.metadata['gpu_architecture']}" for item in matches
        )
        raise ValueError(f"Selection is ambiguous; specify compiler and architecture: {choices}")
    return matches[0]
