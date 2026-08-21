#pragma once

#include <iostream>
#include <string>

#ifndef BENCH_KERNEL_NAME
#error "BENCH_KERNEL_NAME must be defined by the build system"
#endif

inline std::string json_escape(const std::string &value) {
  std::string escaped;
  for (const char c : value) {
    switch (c) {
    case '\\': escaped += "\\\\"; break;
    case '"': escaped += "\\\""; break;
    case '\n': escaped += "\\n"; break;
    case '\r': escaped += "\\r"; break;
    case '\t': escaped += "\\t"; break;
    default: escaped += c;
    }
  }
  return escaped;
}

inline void print_build_description() {
  std::cout
      << "{\n"
      << "  \"schema_version\": 1,\n"
      << "  \"kernel\": \"" << json_escape(BENCH_KERNEL_NAME) << "\",\n"
      << "  \"backend\": \"" << json_escape(BENCH_BACKEND) << "\",\n"
      << "  \"compiler\": {\n"
      << "    \"id\": \"" << json_escape(BENCH_COMPILER_ID) << "\",\n"
      << "    \"version\": \"" << json_escape(BENCH_COMPILER_VERSION) << "\",\n"
      << "    \"path\": \"" << json_escape(BENCH_COMPILER_PATH) << "\"\n"
      << "  },\n"
      << "  \"gpu_architecture\": \"" << json_escape(BENCH_GPU_ARCH) << "\",\n"
      << "  \"require_gpu\": " << (BENCH_REQUIRE_GPU ? "true" : "false") << "\n"
      << "}\n";
}
