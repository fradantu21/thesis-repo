#pragma once

#include "benchmark.hpp"

void print_help(const char* program);

ParsedArgs parse_arguments(int argc, char **argv);

void print_result(const BenchmarkResult &result);
