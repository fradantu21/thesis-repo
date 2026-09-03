import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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
            "test_kernel,cuda,true,0,1.0,2.0,3.0,4.0\n"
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
            self.assertEqual(path.read_text(encoding="utf-8"), output)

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


if __name__ == "__main__":
    unittest.main()
