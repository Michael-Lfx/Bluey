#pragma once
#include <chrono>
#include <string_view>

namespace edgeinfer {
enum class LogLevel { error, warn, info, debug, trace };
void set_log_level(LogLevel level) noexcept;
void log(LogLevel level, std::string_view component, std::string_view message);
class TraceScope final {
public:
    TraceScope(std::string_view component, std::string_view name);
    ~TraceScope();
private:
    std::string_view component_;
    std::string_view name_;
    std::chrono::steady_clock::time_point start_;
};
}
