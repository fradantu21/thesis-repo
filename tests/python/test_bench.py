import unittest
from pathlib import Path

from bench.executables import BenchmarkExecutable, select_executable
from bench.results import validate_csv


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


if __name__ == "__main__":
    unittest.main()
