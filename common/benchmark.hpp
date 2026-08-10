#pragma once
#include <string>
#include <unordered_map>
#include <vector>

struct BenchmarkArgs {
  int thread_count = 256; // number of threads in group or block
  int samples = 1000;     // number of iterations of the kernel
  int warmups = 10;       // number of warmups iterations
};

struct KernelArgs {
  std::unordered_map<std::string, std::string> values;
};

struct ParsedArgs {
  BenchmarkArgs benchmark;
  KernelArgs kernel;
};

struct BenchmarkResult : public BenchmarkArgs {
  std::string benchmark;             // name of the kernel
  std::string backend;               // cuda|OpenMP
  bool correct = false;              // correctness of the execution
  std::vector<float> kernel_timings; // array containing all of
                                     // the results for the runs
  std::vector<float> kernel_HtoD;    // timings move host to device
  std::vector<float> kernel_DtoH;    // timings move device to host
  std::vector<float> alloc_times;    // time to allocate on device

  BenchmarkResult(const BenchmarkArgs &args)
      : BenchmarkArgs(args) {}
};
