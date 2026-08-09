#pragma once
#include <cstddef>
#include <string>
#include <vector>

struct BenchmarkArgs {
  std::size_t size = 1 << 20;     // size of the problem
  int thread_count = 256;         // number of threads in group or block
  int samples = 1000;             // number of iterations of the kernel
  int warmups = 10;               // number of warmups iterations
  std::string datatype = "float"; // type of data in the kernel float|double|int
};

struct BenchmarkResult : public BenchmarkArgs {
  std::string benchmark;             // name of the kernel
  std::string backend;               // cuda|OpenMP
  bool correct = false;              // correctness of the execution
  std::vector<float> kernel_timings; // array containing all of
                                     // the results for the runs
  std::vector<float> kernel_HtoD;    // timings host to device
  std::vector<float> kernel_DtoH;    // timings device to host
};
