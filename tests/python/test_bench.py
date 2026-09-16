import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from bench.cli import main
from bench.executables import BenchmarkExecutable, select_executable
from bench.results import run_experiment, validate_csv


class ResultValidationTests(unittest.TestCase):
    def test_accepts_valid_csv(self):
        output = (
            "benchmark,backend,correct,sample,kernel_ms,htod_ms,dtoh_ms,allocation_ms\n"
            "test_kernel,cuda,true,0,1.0,2.0,3.0,4.0\n"
        )
        validate_csv(output, 1, "test_kernel", "cuda")

    def test_rejects_wrong_sample_count(self):
        output = (
            "benchmark,backend,correct,sample,kernel_ms,htod_ms,dtoh_ms,allocation_ms\n"
        )
        with self.assertRaisesRegex(ValueError, "Expected 1 samples"):
            validate_csv(output, 1, "test_kernel", "cuda")


class ExecutableSelectionTests(unittest.TestCase):
    def test_selects_short_compiler_and_architecture(self):
        executable = BenchmarkExecutable(
            Path("benchmark"),
            {
                "kernel": "test_kernel",
                "backend": "openmp",
                "compiler": {"id": "Clang", "version": "22.1.8"},
                "gpu_architecture": "sm_75",
            },
        )
        selected = select_executable(
            [executable], "test_kernel", "openmp", "clang", "sm_75"
        )
        self.assertEqual(selected, executable)


class ExperimentRunTests(unittest.TestCase):
    def test_writes_compact_architecture_first_path(self):
        executable = BenchmarkExecutable(
            Path("benchmark"),
            {
                "kernel": "test_kernel",
                "backend": "cuda",
                "compiler": {"id": "NVIDIA", "version": "13.3.73"},
                "gpu_architecture": "sm_75",
            },
        )
        output = (
            "benchmark,backend,correct,sample,kernel_ms,htod_ms,dtoh_ms,allocation_ms\n"
            "test_kernel,cuda,true,0,0,2.5,0.123456,1e-6\n"
        )

        with tempfile.TemporaryDirectory() as temporary:
            results_root = Path(temporary)
            with patch("bench.results.subprocess.run") as run:
                run.return_value.returncode = 0
                run.return_value.stdout = output

                path = run_experiment(
                    executable,
                    Path.cwd(),
                    results_root,
                    2,
                    128,
                    1,
                    0,
                    {"size": "1024"},
                )

            self.assertEqual(
                path.relative_to(results_root).as_posix(),
                "sm75/test_kernel/cuda-nvcc-13.3.73/size-1024_b2_t128_s1_w0.csv",
            )
            self.assertEqual(
                path.read_text(encoding="utf-8"),
                "benchmark,backend,correct,sample,kernel_ms,htod_ms,dtoh_ms,allocation_ms\n"
                "test_kernel,cuda,true,0,0.000000,2.500000,0.123456,0.000001\n",
            )

    def test_openmp_failure_uses_mandatory_offload_and_writes_no_csv(self):
        executable = BenchmarkExecutable(
            Path("benchmark"),
            {
                "kernel": "test_kernel",
                "backend": "openmp",
                "compiler": {"id": "Clang", "version": "22.1.8"},
                "gpu_architecture": "sm_75",
            },
        )

        with tempfile.TemporaryDirectory() as temporary:
            results_root = Path(temporary)
            with patch("bench.results.subprocess.run") as run:
                run.return_value.returncode = 1
                run.return_value.stderr = "mandatory offload failed"

                with self.assertRaisesRegex(RuntimeError, "mandatory offload failed"):
                    run_experiment(
                        executable,
                        Path.cwd(),
                        results_root,
                        2,
                        128,
                        1,
                        0,
                        {"size": "1024"},
                    )

            self.assertEqual(
                run.call_args.kwargs["env"]["OMP_TARGET_OFFLOAD"], "MANDATORY"
            )
            self.assertEqual(list(results_root.rglob("*.csv")), [])


class SweepTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.results_root = self.root / "custom-results"
        self.config = self.root / "sweep.yaml"
        self.config.write_text(
            "kernel: test_kernel\n"
            "backends: [cuda]\n"
            "compilers: {cuda: [nvcc]}\n"
            "architectures: {cuda: sm_80}\n"
            "parameters: {size: [1024, 2048]}\n"
            "blocks: [2]\n"
            "threads: [128]\n"
            "samples: 1\n"
            "warmups: 0\n",
            encoding="utf-8",
        )
        self.executable = BenchmarkExecutable(
            self.root / "benchmark",
            {
                "kernel": "test_kernel",
                "backend": "cuda",
                "compiler": {"id": "NVIDIA", "version": "13.3.73"},
                "gpu_architecture": "sm_80",
            },
        )
        self.paths = [
            self.results_root / "sm80/test_kernel/cuda-nvcc-13.3.73" / filename
            for filename in (
                "size-1024_b2_t128_s1_w0.csv",
                "size-2048_b2_t128_s1_w0.csv",
            )
        ]
        self.csv = (
            "benchmark,backend,correct,sample,kernel_ms,htod_ms,dtoh_ms,allocation_ms\n"
            "test_kernel,cuda,true,0,1.000000,2.000000,3.000000,4.000000\n"
        )

    def run_sweep(self, *flags):
        output = io.StringIO()
        with patch("bench.cli.discover_executables", return_value=[self.executable]):
            with patch("bench.results.subprocess.run") as run:
                run.return_value.returncode = 0
                run.return_value.stdout = self.csv
                with redirect_stdout(output):
                    status = main([
                        "--results-root", str(self.results_root),
                        "sweep", "--config", str(self.config), *flags,
                    ])
        self.assertEqual(status, 0)
        return run, output.getvalue().splitlines()

    def test_skip_existing_preserves_file_and_runs_missing_combination(self):
        existing, missing = self.paths
        existing.parent.mkdir(parents=True)
        existing.write_text("existing contents are not validated", encoding="utf-8")

        run, messages = self.run_sweep("--skip-existing")

        run.assert_called_once()
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--size") + 1], "2048")
        self.assertEqual(existing.read_text(), "existing contents are not validated")
        self.assertEqual(missing.read_text(), self.csv)
        self.assertEqual(messages, [
            f"Skipping existing result: {existing}",
            f"Results saved to {missing}",
        ])

    def test_all_existing_files_skip_without_execution(self):
        self.paths[0].parent.mkdir(parents=True)
        for path in self.paths:
            path.touch()

        run, messages = self.run_sweep("--skip-existing")

        run.assert_not_called()
        self.assertEqual(messages, [
            f"Skipping existing result: {path}" for path in self.paths
        ])
        for path in self.paths:
            self.assertEqual(path.read_bytes(), b"")

    def test_skip_existing_runs_all_when_destination_is_missing(self):
        run, messages = self.run_sweep("--skip-existing")

        self.assertEqual(run.call_count, 2)
        self.assertEqual(messages, [f"Results saved to {path}" for path in self.paths])
        for path in self.paths:
            self.assertEqual(path.read_text(), self.csv)

    def test_default_sweep_overwrites_existing_results(self):
        self.paths[0].parent.mkdir(parents=True)
        for path in self.paths:
            path.write_text("old result", encoding="utf-8")

        run, messages = self.run_sweep()

        self.assertEqual(run.call_count, 2)
        self.assertEqual(messages, [f"Results saved to {path}" for path in self.paths])
        for path in self.paths:
            self.assertEqual(path.read_text(), self.csv)


if __name__ == "__main__":
    unittest.main()
