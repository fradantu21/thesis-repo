#include "cli.hpp"
#include "benchmark.hpp"

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

void print_help() {
  std::cout
      << "--threads N\n"
      << "--samples N\n"
      << "--warmups N\n";
}

ParsedArgs parse_arguments(int argc, char **argv) {
  ParsedArgs args;

  for (int i = 1; i < argc; ++i) {

    std::string key = argv[i];

    if (key == "--help") {
      print_help();
      std::exit(0);
    }

    if (key.rfind("--", 0) != 0)
      throw std::runtime_error("Invalid argument: " + key);

    if (i + 1 >= argc)
      throw std::runtime_error("Missing value for: " + key);

    std::string value = argv[++i];

    // standard cli args
    if (key == "--samples") {
      args.benchmark.samples = std::stoi(value);
    } else if (key == "--warmups") {
      args.benchmark.warmups = std::stoi(value);
    } else if (key == "--threads") {
      args.benchmark.thread_count = std::stoi(value);
    } else {
      // kernel specific cli args
      // delete --
      key.erase(0, 2);
      args.kernel.values[key] = value;
    }
  }

  return args;
}

void print_result(const BenchmarkResult &result) {
  const std::size_t n = result.kernel_timings.size();

  if (result.kernel_HtoD.size() != n ||
      result.kernel_DtoH.size() != n ||
      result.alloc_times.size() != n) {
    throw std::runtime_error(
        "BenchmarkResult timing vectors have different sizes");
  }

  // CSV header
  std::cout
      << "benchmark,"
      << "backend,"
      << "correct,"
      << "sample,"
      << "kernel_ms,"
      << "htod_ms,"
      << "dtoh_ms,"
      << "allocation_ms\n";

  std::cout << std::fixed << std::setprecision(6);

  // One row per benchmark sample
  for (std::size_t i = 0; i < n; ++i) {
    std::cout
        << result.benchmark << ","
        << result.backend << ","
        << (result.correct ? "true" : "false") << ","
        << i << ","
        << result.kernel_timings[i] << ","
        << result.kernel_HtoD[i] << ","
        << result.kernel_DtoH[i] << ","
        << result.alloc_times[i]
        << "\n";
  }
}
