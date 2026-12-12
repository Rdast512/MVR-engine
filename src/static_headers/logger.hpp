#pragma once

#include <cstdint>
#include <string_view>

enum class LogOutputMode : std::uint8_t
{
    ConsoleOnly,
    ConsoleAndFile, // Debug: color console + logs/engine.log simultaneously
    FileOnly, // Release: redirect stdout/stderr and loggers to logs/engine.log only
};

// dll is injected from ENGINE_LOG_DLL (compile def per shared lib / exe)
void logDebugAt(std::string_view message, std::string_view subsystem, std::string_view dll);
void logInfoAt(std::string_view message, std::string_view subsystem, std::string_view dll);
void logWarnAt(std::string_view message, std::string_view subsystem, std::string_view dll);
void logErrorAt(std::string_view message, std::string_view subsystem, std::string_view dll);

#ifndef ENGINE_LOG_DLL
    #define ENGINE_LOG_DLL "app"
#endif

// Configures log sinks before any logger or Vulkan layer initializes; rotates logs/engine.log -> logs/engine.prev.log.
// Returns false and falls back to console logging when the log file cannot be opened.
bool initLogging(LogOutputMode mode);

// per-item detail; hidden unless ENGINE_LOG_DEBUG is set in the environment
inline void logDebug(std::string_view message, std::string_view subsystem = "core")
{
    logDebugAt(message, subsystem, ENGINE_LOG_DLL);
}

inline void logInfo(std::string_view message, std::string_view subsystem = "core")
{
    logInfoAt(message, subsystem, ENGINE_LOG_DLL);
}

inline void logWarn(std::string_view message, std::string_view subsystem = "core")
{
    logWarnAt(message, subsystem, ENGINE_LOG_DLL);
}

inline void logError(std::string_view message, std::string_view subsystem = "core")
{
    logErrorAt(message, subsystem, ENGINE_LOG_DLL);
}
