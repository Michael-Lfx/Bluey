#pragma once
#include <chrono>
#include <string>
#include <string_view>
namespace bluey {
enum class LogLevel { error, warn, info, debug, trace };
void set_log_level(LogLevel level) noexcept;
void log(LogLevel level, std::string_view component, std::string_view message);
class TraceScope final {
public:
    TraceScope(std::string component, std::string name);
    ~TraceScope();
    TraceScope(const TraceScope&) = delete;
    TraceScope& operator=(const TraceScope&) = delete;
private:
    std::string component_, name_;
    std::chrono::steady_clock::time_point start_;
};
}
#define BLUEY_LOG_ERROR(component, message) ::bluey::log(::bluey::LogLevel::error, component, message)
#define BLUEY_LOG_WARN(component, message)  ::bluey::log(::bluey::LogLevel::warn, component, message)
#define BLUEY_LOG_INFO(component, message)  ::bluey::log(::bluey::LogLevel::info, component, message)
#define BLUEY_LOG_DEBUG(component, message) ::bluey::log(::bluey::LogLevel::debug, component, message)
#define BLUEY_LOG_TRACE(component, message) ::bluey::log(::bluey::LogLevel::trace, component, message)
#define BLUEY_DETAIL_CONCAT_INNER(a, b) a##b
#define BLUEY_DETAIL_CONCAT(a, b) BLUEY_DETAIL_CONCAT_INNER(a, b)
#define BLUEY_TRACE_SCOPE(component, name) ::bluey::TraceScope BLUEY_DETAIL_CONCAT(bluey_trace_scope_, __LINE__)(component, name)
