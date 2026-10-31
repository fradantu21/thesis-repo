#include "cli.hpp"
#include "benchmark.hpp"
#include "parse.hpp"

#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

void print_help(const char *program) {
  std::cout
      << "Usage: " << program << " [benchmark options] [kernel options]\n\n"
      << "--threads N\n"
      << "--blocks N\n"
      << "--samples N\n"
      << "--warmups N\n"
      << "--describe    Print build metadata as JSON\n"
      << "--help\n";
}

ParsedArgs parse_arguments(int argc, char **argv) {
  ParsedArgs args;

  for (int i = 1; i < argc; ++i) {

    std::string key = argv[i];

    if (key == "--help") {
      args.help = true;
      continue;
    }

    if (key == "--describe") {
      args.describe = true;
      continue;
    }

    if (key.rfind("--", 0) != 0)
      throw std::runtime_error("Invalid argument: " + key);

    if (i + 1 >= argc)
      throw std::runtime_error("Missing value for: " + key);

    std::string value = argv[++i];

    // standard cli args
    if (key == "--samples") {
      args.benchmark.samples = parse_integer(value, "--samples");
    } else if (key == "--warmups") {
      args.benchmark.warmups = parse_integer(value, "--warmups");
    } else if (key == "--threads") {
      args.benchmark.thread_count = parse_integer(value, "--threads");
    } else if (key == "--blocks") {
      args.benchmark.block_count = parse_integer(value, "--blocks");
    } else {
      // kernel specific cli args
      // delete --
      key.erase(0, 2);
      args.kernel.values[key] = value;
    }
  }

  if (args.benchmark.samples <= 0)
    throw std::runtime_error("--samples must be greater than zero");
  if (args.benchmark.warmups < 0)
    throw std::runtime_error("--warmups cannot be negative");
  if (args.benchmark.thread_count <= 0)
    throw std::runtime_error("--threads must be greater than zero");
  if (args.benchmark.block_count <= 0)
    throw std::runtime_error("--blocks must be greater than zero");

  return args;
}

void print_result(const BenchmarkResult &result) {
  const std::size_t n = result.kernel_timings.size();
  const bool has_enqueue = !result.enqueue_times.empty();

  if (result.kernel_HtoD.size() != n ||
      result.kernel_DtoH.size() != n ||
      result.alloc_times.size() != n ||
      (has_enqueue && result.enqueue_times.size() != n)) {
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
      << "allocation_ms";
  if (has_enqueue)
    std::cout << ",enqueue_ms";
  std::cout << "\n";

  // Sets precision for floating on std::out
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
        << result.alloc_times[i];
    if (has_enqueue)
      std::cout << "," << result.enqueue_times[i];
    std::cout << "\n";
  }
}
