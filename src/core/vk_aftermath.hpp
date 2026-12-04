#pragma once

#include <chrono>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#if ENGINE_ENABLE_AFTERMATH
namespace vk::raii
{
    class CommandBuffer;
}

namespace aftermath
{
    // Enables process-wide Nsight Aftermath GPU crash dump collection (call before VkDevice creation).
    [[nodiscard]] bool initialize();
    void shutdown();

    [[nodiscard]] bool isEnabled() noexcept;
    [[nodiscard]] bool areAutomaticCheckpointsRequested() noexcept;

    void setCheckpointsEnabled(bool enabled) noexcept;
    [[nodiscard]] bool isCheckpointsEnabled() noexcept;

    // Emits a lightweight vkCmdSetCheckpointNV marker and tracks the token for crash dump marker resolution.
    void recordCheckpoint(const vk::raii::CommandBuffer& cmd, std::string_view label) noexcept;

    // Registers an unstripped SPIR-V binary so crash JSON decoding maps failing PCs back to Slang source lines.
    void registerSpirvShader(std::span<const char> spirv);

    // Updates a user-defined description slot included in Aftermath crash dumps.
    void setDescription(uint32_t slot, std::string_view value);

    // Waits until Aftermath finishes writing any pending GPU crash dump or until timeout expires.
    void waitForCrashDump(std::chrono::milliseconds timeout = std::chrono::milliseconds{5000});

    [[nodiscard]] std::string lastCrashDumpPath();
} // namespace aftermath
#else
namespace vk::raii
{
    class CommandBuffer;
}

namespace aftermath
{
    [[nodiscard]] inline bool initialize() { return false; }
    inline void shutdown() {}
    [[nodiscard]] inline bool isEnabled() noexcept { return false; }
    [[nodiscard]] inline bool areAutomaticCheckpointsRequested() noexcept { return false; }
    inline void setCheckpointsEnabled(bool) noexcept {}
    [[nodiscard]] inline bool isCheckpointsEnabled() noexcept { return false; }
    inline void recordCheckpoint(const vk::raii::CommandBuffer&, std::string_view) noexcept {}
    inline void registerSpirvShader(std::span<const char>) {}
    inline void setDescription(uint32_t, std::string_view) {}
    inline void waitForCrashDump(std::chrono::milliseconds = std::chrono::milliseconds{0}) {}
    [[nodiscard]] inline std::string lastCrashDumpPath() { return {}; }
} // namespace aftermath
#endif
