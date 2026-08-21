#pragma once

#include <charconv>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>

inline std::size_t parse_positive_size(const std::string &value,
                                       const char *option) {
  unsigned long long parsed = 0;
  const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
  if (result.ec != std::errc{} || result.ptr != value.data() + value.size() ||
      parsed == 0 || parsed > std::numeric_limits<std::size_t>::max()) {
    throw std::invalid_argument(std::string(option) +
                                " must be a positive integer");
  }
  return static_cast<std::size_t>(parsed);
}

inline int parse_integer(const std::string &value, const char *option) {
  int parsed = 0;
  const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
  if (result.ec != std::errc{} || result.ptr != value.data() + value.size())
    throw std::invalid_argument(std::string(option) + " must be an integer");
  return parsed;
}
