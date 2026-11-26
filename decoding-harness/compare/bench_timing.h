// Timing helpers shared by the benchmarks in this directory.
#pragma once

#include <algorithm>
#include <chrono>
#include <numeric>
#include <vector>

using Clock = std::chrono::steady_clock;

inline double MicrosSince(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

inline double Median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

inline double Mean(const std::vector<double>& v) { return std::accumulate(v.begin(), v.end(), 0.0) / v.size(); }

inline double Max(const std::vector<double>& v) { return *std::max_element(v.begin(), v.end()); }
