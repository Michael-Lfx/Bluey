#include "bluey/logging.hpp"
#include <iostream>
#include <mutex>
#ifdef BLUEY_HAS_SPDLOG
#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#endif
namespace bluey {
#ifdef BLUEY_HAS_SPDLOG
namespace {
std::shared_ptr<spdlog::logger> logger() {
    static auto instance = [] { auto value=spdlog::get("bluey"); if (!value) value=spdlog::stdout_color_mt("bluey"); value->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] [%n] %v"); value->set_level(spdlog::level::info); return value; }();
    return instance;
}
spdlog::level::level_enum convert(LogLevel level) {
    switch(level) { case LogLevel::error:return spdlog::level::err; case LogLevel::warn:return spdlog::level::warn; case LogLevel::info:return spdlog::level::info; case LogLevel::debug:return spdlog::level::debug; case LogLevel::trace:return spdlog::level::trace; }
    return spdlog::level::info;
}
}
void set_log_level(LogLevel level) noexcept { try { logger()->set_level(convert(level)); } catch (...) {} }
void log(LogLevel level, std::string_view component, std::string_view message) { auto l=logger(); if (l->should_log(convert(level))) l->log(convert(level), "[{}] {}", component, message); }
#else
namespace { std::mutex log_mutex; LogLevel current_level=LogLevel::info; const char* label(LogLevel l) { switch(l) { case LogLevel::error:return "ERROR"; case LogLevel::warn:return "WARN"; case LogLevel::info:return "INFO"; case LogLevel::debug:return "DEBUG"; case LogLevel::trace:return "TRACE"; } return "?"; } }
void set_log_level(LogLevel level) noexcept { std::lock_guard lock(log_mutex); current_level=level; }
void log(LogLevel level, std::string_view component, std::string_view message) { std::lock_guard lock(log_mutex); if (static_cast<int>(level)<=static_cast<int>(current_level)) std::clog << "[" << label(level) << "] [Bluey] [" << component << "] " << message << '\n'; }
#endif
TraceScope::TraceScope(std::string component, std::string name) : component_(std::move(component)), name_(std::move(name)), start_(std::chrono::steady_clock::now()) { log(LogLevel::trace, component_, "begin " + name_); }
TraceScope::~TraceScope() { const auto us=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-start_).count(); log(LogLevel::trace, component_, "end " + name_ + " elapsed_us=" + std::to_string(us)); }
}
