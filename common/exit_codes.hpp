#pragma once

enum class ExitCode : int {
  Success = 0,
  IncorrectResult = 1,
  RuntimeError = 2,
  AllocationError = 3,
  InvalidArgument = 4
};

inline int to_int(ExitCode code) {
  return static_cast<int>(code);
}
