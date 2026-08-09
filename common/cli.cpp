#include "cli.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

BenchmarkArgs parse_arguments(int argc, char **argv) {
  BenchmarkArgs args;

  for (int i = 1; i < argc; ++i) {

    std::string arg = argv[i];

    if (arg == "--size" && i + 1 < argc) {
      args.size = std::stoull(argv[++i]);
    } else if (arg == "--threads" && i + 1 < argc) {
      args.thread_count = std::stoi(argv[++i]);
    } else if (arg == "--samples" && i + 1 < argc) {
      args.samples = std::stoi(argv[++i]);
    } else if (arg == "--warmups" && i + 1 < argc) {
      args.warmups = std::stoi(argv[++i]);
    } else if (arg == "--datatype" && i + 1 < argc) {
      args.datatype = argv[++i];
    } else if (arg == "--help") {
      print_help();
      std::exit(0);
    } else {
      throw std::runtime_error(
          "Unknown or incomplete argument: " + arg);
    }
  }

  return args;
}

void print_help() {
  std::cout
      << "--size N\n"
      << "--threads N\n"
      << "--samples N\n"
      << "--warmups N\n"
      << "--datatype float|double|int\n";
}
