import subprocess
from pathlib import Path

def run_test_kernel(
    backend: str,
    size: int,
    threads: int = 256,
    samples: int = 1000,
    warmups: int = 10,
) -> str:

    executable = Path(f"bin/test_kernel_{backend}")

    command = [
        str(executable),
        "--size", str(size),
        "--threads", str(threads),
        "--samples", str(samples),
        "--warmups", str(warmups),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Benchmark failed with exit code {result.returncode}\n"
            f"{result.stderr}"
        )

    return result.stdout


def write_csv(
    output: str,
    filepath: Path,
) -> None:

    filepath.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    filepath.write_text(output)


def main():

    backend = "omp"
    size = 1 << 20
    threads = 256
    samples = 1000
    warmups = 10

    output = run_test_kernel(
        backend=backend,
        size=size,
        threads=threads,
        samples=samples,
        warmups=warmups,
    )

    filepath = Path(
        f"results/raw/test_kernel/"
        f"{backend}_{samples}_{threads}.csv"
    )

    write_csv(output, filepath)

    print(f"Results saved to {filepath}")


if __name__ == "__main__":
    main()
