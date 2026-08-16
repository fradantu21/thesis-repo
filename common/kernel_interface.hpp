#pragma once

#include "benchmark.hpp"

class Kernel {
public:
    virtual ~Kernel() = default;

    virtual void initialize(
        const BenchmarkArgs& benchmark_args,
        const KernelArgs& kernel_args
    ) = 0;

    virtual void run_warmup() = 0;

    virtual void run_sample(
        BenchmarkResult& result
    ) = 0;

    virtual bool validate() = 0;

    virtual const char* name() const = 0;
};

Kernel* create_kernel();
