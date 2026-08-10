#pragma once

#include "benchmark.hpp"

void initialize(
    const BenchmarkArgs &benchmark_args,
    const KernelArgs &kernel_args);

void run_warmup();

void run_sample(BenchmarkResult &result);

bool validate();

void cleanup();

const char *kernel_name();
