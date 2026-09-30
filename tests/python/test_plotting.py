from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

try:
    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")

    from plotting.cli import main
    from plotting.data import load_results, retain_q1_q3, trim_farthest_from_median
    from plotting.plots import IMPLEMENTATION_COLORS, summary_plot, trace_plot

    PLOTTING_AVAILABLE = True
except ModuleNotFoundError:
    PLOTTING_AVAILABLE = False


HEADER = (
    "benchmark,backend,correct,sample,kernel_ms,htod_ms,dtoh_ms,allocation_ms\n"
)


def write_result(
    root: Path,
    backend: str,
    compiler: str,
    values: list[float],
    kernel: str = "test_kernel",
    parameter: str = "size",
    parameter_value: int = 1024,
    warmups: int = 1,
    allocation_values: list[float] | None = None,
) -> Path:
    directory = root / "sm80" / kernel / f"{backend}-{compiler}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (
        f"{parameter}-{parameter_value}_b1_t32_"
        f"s{len(values)}_w{warmups}.csv"
    )
    allocations = allocation_values or [4.0] * len(values)
    rows = [
        f"{kernel},{backend},true,{sample},{value},2.0,3.0,{allocations[sample]}\n"
        for sample, value in enumerate(values)
    ]
    path.write_text(HEADER + "".join(rows), encoding="utf-8")
    return path


def write_legacy_result(root: Path, content: str) -> Path:
    directory = root / "test_kernel" / "cuda" / "nvcc-13.3" / "sm80"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (
        "size-1024__blocks-1__threads-32__samples-2__warmups-1.csv"
    )
    path.write_text(content, encoding="utf-8")
    return path


@unittest.skipUnless(PLOTTING_AVAILABLE, "plotting dependencies are not installed")
class SummaryScaleTests(unittest.TestCase):
    def plot(self, rows, parameter="size", statistic="mean"):
        import matplotlib.pyplot as plt

        figure = summary_plot(
            pd.DataFrame(rows), "test_kernel", {"architecture": "sm80"},
            parameter, "kernel_ms", statistic, 0,
        )
        self.addCleanup(plt.close, figure)
        return figure

    def test_independent_size_scales_shared_across_threads(self):
        rows = []
        for size, scale in ((256, 1), (1024, 100)):
            for threads, factor in ((128, 1), (256, 0.5)):
                for backend, compiler, value in (("cuda", "nvcc", 1), ("openmp", "clang", 2)):
                    for sample in (0, 1):
                        rows.append({
                            "size": size, "threads": threads, "backend": backend,
                            "compiler": compiler, "run_id": f"{size}/{threads}/{backend}",
                            "kernel_ms": (value + sample) * scale * factor,
                        })
        figure = self.plot(rows)
        small, large, small_second, large_second = figure.axes
        self.assertEqual(small.get_ylim(), small_second.get_ylim())
        self.assertEqual(large.get_ylim(), large_second.get_ylim())
        self.assertAlmostEqual(large.get_ylim()[1] / small.get_ylim()[1], 100)
        self.assertFalse(small.get_shared_y_axes().joined(small, large))
        self.assertEqual(
            small.get_legend_handles_labels()[1],
            ["CUDA: 1.5 ms", "OpenMP Clang: 2.5 ms"],
        )
        for axis, expected in zip(figure.axes, ([1.5, 2.5], [150, 250], [0.75, 1.25], [75, 125])):
            self.assertEqual([bar.get_height() for bar in axis.patches], expected)
            self.assertEqual(axis.get_ylim()[0], 0)

    def test_sparse_grid_and_zero_values(self):
        rows = [
            {"size": 256, "threads": 128, "backend": "cuda", "compiler": "nvcc",
             "run_id": "small", "kernel_ms": 0.0},
            {"size": 1024, "threads": 256, "backend": "cuda", "compiler": "nvcc",
             "run_id": "large", "kernel_ms": 100.0},
        ]
        figure = self.plot(rows)
        self.assertEqual(len(figure.axes), 4)
        self.assertEqual(len(figure.axes[0].patches), 1)
        self.assertEqual(figure.axes[0].patches[0].get_height(), 0)
        self.assertGreater(figure.axes[0].get_ylim()[1], 0)
        for axis in (figure.axes[1], figure.axes[2]):
            self.assertEqual(len(axis.patches), 0)
            self.assertIn("No data", [text.get_text() for text in axis.texts])

    def test_single_parameter_value_and_thread(self):
        rows = [
            {"length": 32, "threads": 128, "backend": "cuda", "compiler": "nvcc",
             "run_id": "single", "kernel_ms": value}
            for value in (1.0, 2.0, 30.0)
        ]
        figure = self.plot(rows, parameter="length", statistic="median")
        self.assertEqual(len(figure.axes), 1)
        self.assertEqual(figure.axes[0].patches[0].get_height(), 2)
        self.assertEqual(figure.axes[0].get_title(), "Length = 32")

    def test_labels_each_thread_row_and_size_column_once(self):
        rows = [
            {"size": size, "threads": threads, "backend": "cuda", "compiler": "nvcc",
             "run_id": f"{size}/{threads}", "kernel_ms": 1.0}
            for threads in (128, 256) for size in (256, 1024)
        ]
        figure = self.plot(rows)
        self.assertEqual([axis.get_title() for axis in figure.axes],
                         ["Size = 256", "Size = 1,024", "", ""])
        labels = [text.get_text() for axis in figure.axes for text in axis.texts]
        self.assertEqual(labels.count("128 threads"), 1)
        self.assertEqual(labels.count("256 threads"), 1)


@unittest.skipUnless(PLOTTING_AVAILABLE, "plotting dependencies are not installed")
class CompilerVersionPlotTests(unittest.TestCase):
    def rows(self, compiler="gcc", backend="openmp"):
        return [
            {"size": 256, "threads": 128, "backend": backend, "compiler": compiler,
             "compiler_version": version, "run_id": f"{compiler}/{version}",
             "kernel_ms": value}
            for version, value in (("14.2.1", 2.0), ("16.2.0", 4.0))
        ]

    def plot(self, rows, versions=None, reference=None):
        import matplotlib.pyplot as plt

        figure = summary_plot(
            pd.DataFrame(rows), "test_kernel", {"architecture": "sm80"},
            "size", "kernel_ms", "mean", 0,
            comparison_versions=versions or ["14.2.1", "16.2.0"],
            reference_results=pd.DataFrame(reference) if reference is not None else None,
        )
        self.addCleanup(plt.close, figure)
        return figure

    def test_versions_have_separate_values_colors_and_requested_order(self):
        for compiler, backend in (("gcc", "openmp"), ("clang", "openmp"),
                                  ("nvhpc", "openmp"), ("nvcc", "cuda")):
            with self.subTest(compiler=compiler):
                figure = self.plot(self.rows(compiler, backend), ["16.2.0", "14.2.1"])
                axis = figure.axes[0]
                self.assertEqual([bar.get_height() for bar in axis.patches], [4.0, 2.0])
                self.assertNotEqual(axis.patches[0].get_facecolor(), axis.patches[1].get_facecolor())
                labels = axis.get_legend_handles_labels()[1]
                self.assertIn("16.2.0: 4 ms", labels[0])
                self.assertIn("14.2.1: 2 ms", labels[1])

    def test_missing_filtered_version_is_a_gap_with_no_data_label(self):
        reference = self.rows()
        figure = self.plot(reference[:1], reference=reference)
        axis = figure.axes[0]
        self.assertEqual(len(axis.patches), 1)
        self.assertLess(axis.patches[0].get_x(), 0)
        self.assertIn("OpenMP GCC 16.2.0: no data",
                      [text.get_text() for text in axis.get_legend().get_texts()])

    def test_q1_q3_selection_remains_independent_per_version(self):
        rows = []
        for reference, offset in zip(self.rows(), (0, 10)):
            rows.extend({**reference, "kernel_ms": value + offset} for value in range(8))
        source = pd.DataFrame(rows)
        retained = retain_q1_q3(source, "kernel_ms")
        figure = self.plot(retained.to_dict("records"), reference=rows)
        self.assertEqual([bar.get_height() for bar in figure.axes[0].patches], [3.5, 13.5])

    def test_zero_timings_have_positive_axis_range(self):
        rows = self.rows()
        for row in rows:
            row["kernel_ms"] = 0.0
        figure = self.plot(rows)
        self.assertEqual([bar.get_height() for bar in figure.axes[0].patches], [0.0, 0.0])
        self.assertEqual(figure.axes[0].get_ylim(), (0.0, 1.0))

    def test_rejects_duplicate_runs_for_same_version_even_if_filtered_out(self):
        rows = self.rows()
        rows.append({**rows[0], "run_id": "duplicate.csv"})
        with self.assertRaisesRegex(ValueError, "Multiple runs map"):
            self.plot(rows[1:2], reference=rows)

    def test_cli_creates_comparison_metrics_without_summary_files(self):
        for compiler, backend in (("gcc", "openmp"), ("nvcc", "cuda")):
            with self.subTest(compiler=compiler), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                raw, output = root / "raw", root / "plots"
                write_result(raw, backend, f"{compiler}-14.2.1", list(range(8)))
                write_result(raw, backend, f"{compiler}-16.2.0", list(range(10, 18)))
                main(["compare-versions", "--input", str(raw), "--output", str(output),
                      "--compiler", compiler, "--versions", "14.2.1", "16.2.0", "--q1q3"])
                paths = list(output.rglob("*.png"))
                self.assertEqual(len(paths), 4)
                self.assertTrue(all(path.parent.name.startswith("compare-versions-q1q3-mean_")
                                    for path in paths))
                self.assertTrue(all("14.2.1" in path.parent.name and "16.2.0" in path.parent.name
                                    for path in paths))

    def test_cli_reports_missing_version(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_result(root / "raw", "openmp", "gcc-14.2.1", [1.0, 2.0])
            with self.assertRaisesRegex(SystemExit, "No matching data.*16.2.0"):
                main(["compare-versions", "--input", str(root / "raw"),
                      "--output", str(root / "plots"), "--compiler", "gcc",
                      "--versions", "14.2.1", "16.2.0"])
            self.assertFalse((root / "plots").exists())

    def test_cli_keeps_backends_in_separate_figures(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for backend in ("cuda", "openmp"):
                for version in ("14.2.1", "16.2.0"):
                    write_result(root / "raw", backend, f"gcc-{version}", [1.0, 2.0])
            main(["compare-versions", "--input", str(root / "raw"),
                  "--output", str(root / "plots"), "--compiler", "gcc",
                  "--versions", "14.2.1", "16.2.0", "--metric", "kernel_ms"])
            paths = list((root / "plots").rglob("*.png"))
            self.assertEqual(len(paths), 2)
            self.assertTrue(any("backend-cuda" in path.parent.name for path in paths))
            self.assertTrue(any("backend-openmp" in path.parent.name for path in paths))

    def test_cli_requires_one_family_and_distinct_versions(self):
        for extra in (["--versions", "14.2.1"],
                      ["--versions", "14.2.1", "14.2.1"],
                      ["--versions", "14.2.1", "16.2.0", "--compiler", "clang"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                main(["compare-versions", "--compiler", "gcc", *extra])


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

    def test_skips_legacy_copies_without_duplicating_samples(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            current = write_result(root, "cuda", "nvcc-13.3", [1.0, 2.0])
            content = current.read_text(encoding="utf-8")
            legacy = write_legacy_result(root, content)
            stderr = io.StringIO()

            with redirect_stderr(stderr):
                results = load_results(root)

            self.assertEqual(results["kernel_ms"].tolist(), [1.0, 2.0])
            self.assertEqual(results["run_id"].unique().tolist(), [
                current.relative_to(root).as_posix()
            ])
            self.assertIn("Skipped 1 old-layout CSV", stderr.getvalue())
            self.assertIn(legacy.relative_to(root).as_posix(), stderr.getvalue())
            self.assertEqual(current.read_text(encoding="utf-8"), content)
            self.assertEqual(legacy.read_text(encoding="utf-8"), content)

    def test_reports_legacy_only_input_without_reading_legacy_csv(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_legacy_result(root, "legacy contents are not parsed\n")
            stderr = io.StringIO()

            with redirect_stderr(stderr):
                with self.assertRaisesRegex(ValueError, "No CSV result files in the supported layout"):
                    load_results(root)

            self.assertIn("Skipped 1 old-layout CSV", stderr.getvalue())

    def test_loads_compact_parameters_and_compiler_versions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for backend, compiler in (
                ("cuda", "nvcc-13.3.73"),
                ("openmp", "clang-14.0.0"),
                ("openmp", "gcc-14.2.1"),
                ("openmp", "nvhpc-26.5.0"),
            ):
                with self.subTest(compiler=compiler):
                    path = write_result(root, backend, compiler, [1.0, 2.0])
                    renamed = path.with_name(
                        "cols-512+layout-row-major+tile_size-32_b128_t256_s2_w0.csv"
                    )
                    path.rename(renamed)

            results = load_results(root)

            self.assertEqual(results["cols"].unique().tolist(), [512])
            self.assertEqual(results["layout"].unique().tolist(), ["row-major"])
            self.assertEqual(results["tile_size"].unique().tolist(), [32])
            self.assertEqual(results["blocks"].unique().tolist(), [128])
            self.assertEqual(results["threads"].unique().tolist(), [256])
            self.assertEqual(results["warmups"].unique().tolist(), [0])
            metadata = results.drop_duplicates("compiler_tag").set_index("compiler_tag")
            self.assertEqual(metadata["compiler_version"].to_dict(), {
                "nvcc-13.3.73": "13.3.73",
                "clang-14.0.0": "14.0.0",
                "gcc-14.2.1": "14.2.1",
                "nvhpc-26.5.0": "26.5.0",
            })
            self.assertEqual(metadata.loc["nvcc-13.3.73", "backend"], "cuda")
            self.assertEqual(metadata.loc["gcc-14.2.1", "compiler"], "gcc")
            self.assertEqual(results["architecture"].unique().tolist(), ["sm80"])

    def test_rejects_malformed_files_in_new_layout(self):
        cases = (
            ("size-1024_b1_t32_s2.csv", None, "Missing filename fields"),
            (None, "wrong,header\n", "Unexpected CSV header"),
            (None, HEADER + "test_kernel,cuda,true,0,1,2,3,4\n", "Expected 2 samples"),
            (None, HEADER + "test_kernel,cuda,true,0,nan,2,3,4\n"
             "test_kernel,cuda,true,1,1,2,3,4\n", "Invalid kernel_ms"),
        )
        for filename, content, message in cases:
            with self.subTest(filename=filename, message=message):
                with tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    path = write_result(root, "cuda", "nvcc-13.3", [1.0, 2.0])
                    write_legacy_result(root, "ignored legacy data\n")
                    if filename is not None:
                        path = path.rename(path.with_name(filename))
                    if content is not None:
                        path.write_text(content, encoding="utf-8")

                    with redirect_stderr(io.StringIO()):
                        with self.assertRaisesRegex(ValueError, message):
                            load_results(root)

    def test_unrecognized_paths_are_not_silently_skipped(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = write_result(root, "cuda", "nvcc-13.3", [1.0, 2.0])
            extra = path.parent / "unexpected-directory"
            extra.mkdir()
            path.rename(extra / path.name)

            with self.assertRaisesRegex(ValueError, "Expected <architecture>"):
                load_results(root)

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

    def test_retains_q1_q3_independently_per_run(self):
        results = pd.DataFrame(
            {
                "run_id": ["first.csv"] * 8 + ["second.csv"] * 8,
                "kernel_ms": list(range(1, 9)) + list(range(10, 90, 10)),
            }
        )

        retained = retain_q1_q3(results, "kernel_ms")

        self.assertEqual(
            retained["kernel_ms"].tolist(), [3, 4, 5, 6, 30, 40, 50, 60]
        )

    def test_uses_requested_implementation_colors(self):
        self.assertEqual(IMPLEMENTATION_COLORS["cuda"], "#2CA02C")
        self.assertEqual(IMPLEMENTATION_COLORS["openmp-clang"], "#1F77B4")
        self.assertEqual(IMPLEMENTATION_COLORS["openmp-nvhpc"], "#F2C14E")
        self.assertEqual(IMPLEMENTATION_COLORS["openmp-gcc"], "#D62728")

    def test_trace_preserves_sample_order_for_each_implementation(self):
        rows = []
        for backend, compiler, run_id, values in (
            ("cuda", "nvcc", "cuda.csv", [30.0, 10.0, 20.0]),
            ("openmp", "clang", "openmp.csv", [3.0, 1.0, 2.0]),
        ):
            for sample, value in zip([2, 0, 1], values):
                rows.append(
                    {
                        "backend": backend,
                        "compiler": compiler,
                        "run_id": run_id,
                        "sample": sample,
                        "kernel_ms": value,
                    }
                )
        results = pd.DataFrame(rows)

        figure = trace_plot(
            results,
            "test_kernel",
            {"architecture": "sm80", "size": 1024, "threads": 32},
            "kernel_ms",
        )

        traces = {
            collection.get_label(): collection
            for collection in figure.axes[0].collections
        }
        self.assertEqual(traces["CUDA"].get_offsets()[:, 0].tolist(), [0.0, 1.0, 2.0])
        self.assertEqual(
            traces["CUDA"].get_offsets()[:, 1].tolist(), [10.0, 20.0, 30.0]
        )
        self.assertEqual(
            traces["OpenMP Clang"].get_offsets()[:, 0].tolist(), [0.0, 1.0, 2.0]
        )
        self.assertEqual(
            traces["OpenMP Clang"].get_offsets()[:, 1].tolist(), [1.0, 2.0, 3.0]
        )
        mean_lines = {line.get_label(): line for line in figure.axes[0].lines}
        self.assertEqual(
            list(mean_lines["CUDA Q1-Q3 mean: 20 ms"].get_ydata()), [20.0, 20.0]
        )
        self.assertEqual(
            list(mean_lines["OpenMP Clang Q1-Q3 mean: 2 ms"].get_ydata()),
            [2.0, 2.0],
        )

    def test_trace_shows_single_all_zero_sample(self):
        results = pd.DataFrame(
            {
                "backend": ["cuda"],
                "compiler": ["nvcc"],
                "run_id": ["cuda.csv"],
                "sample": [0],
                "kernel_ms": [0.0],
            }
        )

        figure = trace_plot(
            results,
            "transfer_kernel",
            {"architecture": "sm80", "size": 1024, "threads": 1},
            "kernel_ms",
        )

        trace = figure.axes[0].collections[0]
        self.assertEqual(trace.get_offsets()[:, 0].tolist(), [0.0])
        self.assertEqual(trace.get_offsets()[:, 1].tolist(), [0.0])
        lower, upper = figure.axes[0].get_ylim()
        self.assertLess(lower, 0)
        self.assertGreater(upper, 0)


@unittest.skipUnless(PLOTTING_AVAILABLE, "plotting dependencies are not installed")
class PlotCliTests(unittest.TestCase):
    def test_both_plot_types_accept_mixed_layout_and_compiler_filters(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw"
            output = root / "plots"
            current = write_result(raw, "cuda", "nvcc-13.3", [1.0, 2.0, 3.0, 4.0])
            write_result(raw, "openmp", "clang-14.0", [10.0, 20.0, 30.0, 40.0])
            write_legacy_result(raw, current.read_text(encoding="utf-8"))

            for command, directory in (
                ("summary", "summary-raw-mean_clang-14.0_x-size-1024_b1_t32_s4_w1"),
                ("trace", "trace_clang-14.0_size-1024_b1_t32_s4_w1"),
            ):
                with self.subTest(command=command):
                    stderr = io.StringIO()
                    with redirect_stderr(stderr):
                        main([
                            command, "--input", str(raw), "--output", str(output),
                            "--compiler", "clang", "--compiler-tag", "clang-14.0",
                            "--metric", "kernel_ms",
                        ])
                    plot = output / "sm80" / "test_kernel" / directory / "kernel_ms.png"
                    self.assertTrue(plot.is_file())
                    self.assertIn("Skipped 1 old-layout CSV", stderr.getvalue())
            self.assertEqual(len(list(output.rglob("*.png"))), 2)
            self.assertEqual(list(output.rglob("*.csv")), [])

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

            plot_directory = (
                output
                / "sm80"
                / "test_kernel"
                / "summary-trim5-mean_nvcc-13.3_x-size-1024_b1_t32_s20_w1"
            )
            names = sorted(path.name for path in plot_directory.glob("*.png"))
            self.assertEqual(
                names,
                ["allocation_ms.png", "dtoh_ms.png", "htod_ms.png", "kernel_ms.png"],
            )
            self.assertEqual(len(list(output.glob("*.png"))), 0)
            self.assertEqual(len(list(output.rglob("*.csv"))), 0)

    def test_creates_separate_plots_for_multiple_kernels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw"
            output = root / "plots"
            values = [float(i) for i in range(20)]
            write_result(raw, "cuda", "nvcc-13.3", values)
            write_result(
                raw,
                "cuda",
                "nvcc-13.3",
                values,
                kernel="other_kernel",
                parameter="length",
            )

            main(
                [
                    "summary",
                    "--input",
                    str(raw),
                    "--output",
                    str(output),
                ]
            )

            test_directories = list(
                (output / "sm80" / "test_kernel").glob("summary-raw-mean_*")
            )
            other_directories = list(
                (output / "sm80" / "other_kernel").glob("summary-raw-mean_*")
            )
            self.assertEqual(len(test_directories), 1)
            self.assertEqual(len(other_directories), 1)
            self.assertEqual(len(list(test_directories[0].glob("*.png"))), 4)
            self.assertEqual(len(list(other_directories[0].glob("*.png"))), 4)
            self.assertTrue(
                "_x-length-1024_" in other_directories[0].name
            )
            self.assertEqual(len(list(output.glob("*.png"))), 0)

    def test_separates_sample_and_warmup_configurations(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw"
            output = root / "plots"
            write_result(
                raw,
                "cuda",
                "nvcc-13.3",
                [0.0],
                kernel="transfer_kernel",
                parameter_value=6174015488,
                warmups=0,
                allocation_values=[2.793168],
            )
            write_result(
                raw,
                "openmp",
                "clang-14.0",
                [0.0],
                kernel="transfer_kernel",
                parameter_value=6174015488,
                warmups=0,
                allocation_values=[2.705214],
            )
            write_result(
                raw,
                "cuda",
                "nvcc-13.3",
                [0.0] * 10,
                kernel="transfer_kernel",
                parameter_value=6174015488,
                warmups=10,
                allocation_values=[649.937866] * 10,
            )

            main(
                [
                    "summary",
                    "--input",
                    str(raw),
                    "--output",
                    str(output),
                    "--kernel",
                    "transfer_kernel",
                    "--metric",
                    "allocation_ms",
                ]
            )

            names = sorted(
                path.name
                for path in (output / "sm80" / "transfer_kernel").glob(
                    "summary-raw-mean_*"
                )
            )
            self.assertEqual(len(names), 2)
            self.assertTrue(any("_s1_w0" in name for name in names))
            self.assertTrue(any("_s10_w10" in name for name in names))

    def test_preserves_filtered_and_unfiltered_plots(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw"
            output = root / "plots"
            values = [1.0, 2.0]
            write_result(raw, "cuda", "nvcc-13.3", values)
            write_result(raw, "openmp", "clang-14.0", values)

            common = [
                "summary",
                "--input",
                str(raw),
                "--output",
                str(output),
                "--metric",
                "kernel_ms",
            ]
            main(common)
            main([*common, "--backend", "cuda"])

            names = sorted(
                path.name
                for path in (output / "sm80" / "test_kernel").glob(
                    "summary-raw-mean_*"
                )
            )
            self.assertEqual(len(names), 2)
            self.assertTrue(
                any(
                    "clang-14.0+nvcc-13.3" in name
                    for name in names
                )
            )
            self.assertTrue(any("_nvcc-13.3_" in name for name in names))

    def test_rejects_duplicate_runs_for_one_bar(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw"
            output = root / "plots"
            values = [1.0, 2.0]
            write_result(raw, "cuda", "nvcc-13.3", values)
            write_result(raw, "cuda", "nvcc-14.0", values)

            with self.assertRaisesRegex(SystemExit, "Multiple runs map"):
                main(
                    [
                        "summary",
                        "--input",
                        str(raw),
                        "--output",
                        str(output),
                        "--metric",
                        "kernel_ms",
                    ]
                )

    def test_creates_untrimmed_trace_for_each_timing_metric(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw"
            output = root / "plots"
            values = [3.0, 1.0, 4.0, 2.0]
            write_result(raw, "cuda", "nvcc-13.3", values)
            write_result(raw, "openmp", "clang-14.0", values)

            main(
                [
                    "trace",
                    "--input",
                    str(raw),
                    "--output",
                    str(output),
                ]
            )

            plot_directory = (
                output
                / "sm80"
                / "test_kernel"
                / "trace_clang-14.0+nvcc-13.3_size-1024_b1_t32_s4_w1"
            )
            names = sorted(path.name for path in plot_directory.glob("*.png"))
            self.assertEqual(
                names,
                ["allocation_ms.png", "dtoh_ms.png", "htod_ms.png", "kernel_ms.png"],
            )
            self.assertNotIn("trim", plot_directory.name)

    def test_identifies_q1_q3_summaries_in_filename(self):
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
                    "--q1q3",
                ]
            )

            plot_directories = list(
                (output / "sm80" / "test_kernel").glob("summary-q1q3-mean_*")
            )
            self.assertEqual(len(plot_directories), 1)
            self.assertEqual(len(list(plot_directories[0].glob("*.png"))), 4)
            self.assertFalse(
                any(path.name.startswith("trim") for path in output.rglob("*"))
            )


if __name__ == "__main__":
    unittest.main()
