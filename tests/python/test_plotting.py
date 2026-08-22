from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")

    from plotting.cli import main
    from plotting.data import load_results, trim_farthest_from_median
    from plotting.plots import IMPLEMENTATION_COLORS

    PLOTTING_AVAILABLE = True
except ModuleNotFoundError:
    PLOTTING_AVAILABLE = False


HEADER = (
    "benchmark,backend,correct,sample,kernel_ms,htod_ms,dtoh_ms,allocation_ms\n"
)


def write_result(root: Path, backend: str, compiler: str, values: list[float]) -> Path:
    directory = root / "test_kernel" / backend / compiler / "sm80"
    directory.mkdir(parents=True)
    path = directory / (
        f"size-1024__blocks-1__threads-32__samples-{len(values)}__warmups-1.csv"
    )
    rows = [
        f"test_kernel,{backend},true,{sample},{value},2.0,3.0,4.0\n"
        for sample, value in enumerate(values)
    ]
    path.write_text(HEADER + "".join(rows), encoding="utf-8")
    return path


@unittest.skipUnless(PLOTTING_AVAILABLE, "plotting dependencies are not installed")
class PlotDataTests(unittest.TestCase):
    def test_loads_metadata_and_raw_timing_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_result(root, "cuda", "nvcc-13.3", [1.0, 2.0])

            results = load_results(root)

            self.assertEqual(results["size"].unique().tolist(), [1024])
            self.assertEqual(results["compiler"].unique().tolist(), ["nvcc"])
            self.assertEqual(results["htod_ms"].tolist(), [2.0, 2.0])
            self.assertEqual(results["allocation_ms"].tolist(), [4.0, 4.0])
            self.assertNotIn("recorded_total_ms", results)

    def test_trims_farthest_five_percent_per_run(self):
        frames = []
        for run_id, outlier in (("first.csv", 100.0), ("second.csv", 200.0)):
            values = [1.0] * 19 + [outlier]
            frames.append(
                pd.DataFrame(
                    {
                        "run_id": run_id,
                        "kernel_ms": values,
                        "htod_ms": 0.0,
                        "dtoh_ms": 0.0,
                        "allocation_ms": 0.0,
                    }
                )
            )
        results = pd.concat(frames, ignore_index=True)

        trimmed = trim_farthest_from_median(results, "kernel_ms", 5)

        self.assertEqual(len(trimmed), 38)
        self.assertNotIn(100.0, trimmed["kernel_ms"].tolist())
        self.assertNotIn(200.0, trimmed["kernel_ms"].tolist())

    def test_uses_requested_implementation_colors(self):
        self.assertEqual(IMPLEMENTATION_COLORS["cuda"], "#2CA02C")
        self.assertEqual(IMPLEMENTATION_COLORS["openmp-clang"], "#1F77B4")
        self.assertEqual(IMPLEMENTATION_COLORS["openmp-nvhpc"], "#F2C14E")
        self.assertEqual(IMPLEMENTATION_COLORS["openmp-gcc"], "#D62728")


@unittest.skipUnless(PLOTTING_AVAILABLE, "plotting dependencies are not installed")
class PlotCliTests(unittest.TestCase):
    def test_creates_one_png_for_each_raw_timing_metric(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw"
            output = root / "plots"
            write_result(raw, "cuda", "nvcc-13.3", [float(i) for i in range(20)])

            main(
                [
                    "summary",
                    "--input",
                    str(raw),
                    "--output",
                    str(output),
                    "--trim-percent",
                    "5",
                ]
            )

            names = sorted(path.name for path in output.glob("*.png"))
            self.assertEqual(len(names), 4)
            for metric in ("htod_ms", "allocation_ms", "dtoh_ms", "kernel_ms"):
                self.assertTrue(any(metric in name for name in names))
            self.assertTrue(all("__mean__" in name for name in names))
            self.assertEqual(len(list(output.glob("*.csv"))), 0)


if __name__ == "__main__":
    unittest.main()
