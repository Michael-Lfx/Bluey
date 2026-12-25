#include "edgeinfer/platform/trace.hpp"
#include <atomic>
#include <iostream>
#include <string>

namespace edgeinfer {
namespace {
std::atomic<LogLevel> g_level{LogLevel::info};
const char *label(LogLevel l) {
  switch (l) {
  case LogLevel::error:
    return "ERROR";
  case LogLevel::warn:
    return "WARN";
  case LogLevel::info:
    return "INFO";
  case LogLevel::debug:
    return "DEBUG";
  case LogLevel::trace:
    return "TRACE";
  }
  return "?";
}
} // namespace
void set_log_level(LogLevel level) noexcept {
  g_level.store(level, std::memory_order_relaxed);
}
void log(LogLevel level, std::string_view component, std::string_view message) {
  if (static_cast<int>(level) >
      static_cast<int>(g_level.load(std::memory_order_relaxed)))
    return;
  std::clog << '[' << label(level) << "] [" << component << "] " << message
            << '\n';
}
TraceScope::TraceScope(std::string_view c, std::string_view n)
    : component_(c), name_(n), start_(std::chrono::steady_clock::now()) {
  log(LogLevel::trace, component_, std::string("begin ") + std::string(name_));
}
TraceScope::~TraceScope() {
  const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - start_)
                      .count();
  log(LogLevel::trace, component_,
      std::string("end ") + std::string(name_) +
          " elapsed_us=" + std::to_string(us));
}
} // namespace edgeinfer
