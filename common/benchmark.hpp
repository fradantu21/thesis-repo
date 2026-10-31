#pragma once

#include <string>
#include <unordered_map>
#include <vector>

struct BenchmarkArgs {
    int thread_count = 256;
    int block_count = 128;
    int samples = 1000;
    int warmups = 10;
};

struct KernelArgs {
    std::unordered_map<std::string, std::string> values;
};

struct ParsedArgs {
    BenchmarkArgs benchmark;
    KernelArgs kernel;
    bool help = false;
    bool describe = false;
};

struct BenchmarkResult : public BenchmarkArgs {
    std::string benchmark;
    std::string backend;
    bool correct = false;

    std::vector<float> kernel_timings;
    std::vector<float> kernel_HtoD;
    std::vector<float> kernel_DtoH;
    std::vector<float> alloc_times;
    // Optional: only asynchronous mini-apps populate this per-sample metric.
    std::vector<float> enqueue_times;

    BenchmarkResult(const BenchmarkArgs& args)
        : BenchmarkArgs(args) {}
};
