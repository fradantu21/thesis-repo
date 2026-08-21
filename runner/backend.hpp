#pragma once

struct BackendHooks {
  void (*verify_device)();
  void (*synchronize)();
};

int run_benchmark(int argc, char **argv, const BackendHooks &backend);
