#include "vk_aftermath.hpp"
#include "../static_headers/logger.hpp"

#if ENGINE_ENABLE_AFTERMATH
#include <GFSDK_Aftermath.h>
#include <GFSDK_Aftermath_GpuCrashDump.h>
#include <GFSDK_Aftermath_GpuCrashDumpDecoding.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{
    struct AftermathState
    {
        std::mutex mutex;
        std::atomic<bool> enabled{false};
        std::atomic<bool> checkpointsEnabled{false};
        std::atomic<uint32_t> dumpSequence{0};
        std::filesystem::path dumpDir;
        std::string lastDumpPath;
        std::map<std::pair<uint64_t, uint64_t>, std::vector<uint8_t>> shaderDebugInfos;
        std::unordered_map<uint64_t, std::vector<uint8_t>> spirvShaders;
        std::unordered_map<uintptr_t, std::string> markers;
        std::map<uint32_t, std::string> descriptions;
    };

    AftermathState& state()
    {
        static AftermathState instance;
        return instance;
    }

    [[nodiscard]] std::filesystem::path resolveDumpDirectory()
    {
        const char* base = SDL_GetBasePath();
        const std::filesystem::path root = (base != nullptr && *base != '\0')
            ? std::filesystem::path(base)
            : std::filesystem::current_path();
        return root / "logs" / "aftermath";
    }

    void writeBinaryFile(const std::filesystem::path& path, const void* data, size_t bytes)
    {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        if (file.is_open() && data != nullptr && bytes > 0) {
            file.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        }
    }

    void GFSDK_AFTERMATH_CALL shaderDebugInfoLookupCb(const GFSDK_Aftermath_ShaderDebugInfoIdentifier* pIdentifier,
                                                      PFN_GFSDK_Aftermath_SetData setShaderDebugInfo, void* pUserData)
    {
        if (pIdentifier == nullptr || setShaderDebugInfo == nullptr || pUserData == nullptr) {
            return;
        }
        auto* s = static_cast<AftermathState*>(pUserData);
        const std::lock_guard lock(s->mutex);
        const auto it = s->shaderDebugInfos.find({pIdentifier->id[0], pIdentifier->id[1]});
        if (it != s->shaderDebugInfos.end() && !it->second.empty()) {
            setShaderDebugInfo(it->second.data(), static_cast<uint32_t>(it->second.size()));
        }
    }

    void GFSDK_AFTERMATH_CALL shaderLookupCb(const GFSDK_Aftermath_ShaderBinaryHash* pShaderHash,
                                             PFN_GFSDK_Aftermath_SetData setShaderBinary, void* pUserData)
    {
        if (pShaderHash == nullptr || setShaderBinary == nullptr || pUserData == nullptr) {
            return;
        }
        auto* s = static_cast<AftermathState*>(pUserData);
        const std::lock_guard lock(s->mutex);
        const auto it = s->spirvShaders.find(pShaderHash->hash);
        if (it != s->spirvShaders.end() && !it->second.empty()) {
            setShaderBinary(it->second.data(), static_cast<uint32_t>(it->second.size()));
        }
    }

    void GFSDK_AFTERMATH_CALL gpuCrashDumpCb(const void* pGpuCrashDump, const uint32_t gpuCrashDumpSize,
                                             void* pUserData)
    {
        if (pGpuCrashDump == nullptr || gpuCrashDumpSize == 0 || pUserData == nullptr) {
            return;
        }
        auto* s = static_cast<AftermathState*>(pUserData);
        const uint32_t seq = ++s->dumpSequence;
        const auto nowSecs =
            std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
                .count();
        const std::filesystem::path baseName = std::format("crash_{}_{}", nowSecs, seq);
        std::filesystem::path dmpPath;
        {
            const std::lock_guard lock(s->mutex);
            if (s->dumpDir.empty()) {
                s->dumpDir = resolveDumpDirectory();
            }
            dmpPath = s->dumpDir / (baseName.string() + ".nv-gpudmp");
            s->lastDumpPath = dmpPath.string();
        }
        writeBinaryFile(dmpPath, pGpuCrashDump, gpuCrashDumpSize);

        GFSDK_Aftermath_GpuCrashDump_Decoder decoder{};
        const GFSDK_Aftermath_Result createRes = GFSDK_Aftermath_GpuCrashDump_CreateDecoder(
            GFSDK_Aftermath_Version_API, pGpuCrashDump, gpuCrashDumpSize, &decoder);
        if (GFSDK_Aftermath_SUCCEED(createRes)) {
            GFSDK_Aftermath_GpuCrashDump_PageFaultInfo faultInfo{};
            const GFSDK_Aftermath_Result pfRes =
                GFSDK_Aftermath_GpuCrashDump_GetPageFaultInfo(decoder, &faultInfo);
            if (GFSDK_Aftermath_SUCCEED(pfRes) && pfRes != GFSDK_Aftermath_Result_NotAvailable) {
                logError(std::format("Aftermath page fault VA={:#x} faultType={} accessType={} engine={} client={} "
                                     "resources={}",
                                     faultInfo.faultingGpuVA, static_cast<uint32_t>(faultInfo.faultType),
                                     static_cast<uint32_t>(faultInfo.accessType),
                                     static_cast<uint32_t>(faultInfo.engine), static_cast<uint32_t>(faultInfo.client),
                                     faultInfo.resourceInfoCount),
                         "Aftermath");
                if (faultInfo.resourceInfoCount > 0) {
                    std::vector<GFSDK_Aftermath_GpuCrashDump_ResourceInfo> infos(faultInfo.resourceInfoCount);
                    if (GFSDK_Aftermath_SUCCEED(GFSDK_Aftermath_GpuCrashDump_GetPageFaultResourceInfo(
                            decoder, faultInfo.resourceInfoCount, infos.data()))) {
                        for (uint32_t i = 0; i < faultInfo.resourceInfoCount; ++i) {
                            logError(std::format("  FaultResource[{}]: '{}' va={:#x} size={} destroyed={} handle={:#x}",
                                                 i, infos[i].debugName, infos[i].gpuVa, infos[i].size,
                                                 static_cast<bool>(infos[i].bWasDestroyed), infos[i].apiResource),
                                     "Aftermath");
                        }
                    }
                }
            }

            uint32_t jsonSize = 0;
            const GFSDK_Aftermath_Result jsonGenRes = GFSDK_Aftermath_GpuCrashDump_GenerateJSON(
                decoder, GFSDK_Aftermath_GpuCrashDumpDecoderFlags_ALL_INFO,
                GFSDK_Aftermath_GpuCrashDumpFormatterFlags_UTF8_OUTPUT, &shaderDebugInfoLookupCb, &shaderLookupCb,
                nullptr, pUserData, &jsonSize);
            if (GFSDK_Aftermath_SUCCEED(jsonGenRes) && jsonSize > 0) {
                std::string json(jsonSize, '\0');
                if (GFSDK_Aftermath_SUCCEED(
                        GFSDK_Aftermath_GpuCrashDump_GetJSON(decoder, jsonSize, json.data()))) {
                    while (!json.empty() && json.back() == '\0') {
                        json.pop_back();
                    }
                    std::filesystem::path jsonPath = dmpPath;
                    jsonPath.replace_extension(".json");
                    writeBinaryFile(jsonPath, json.data(), json.size());
                    logError(std::format("Aftermath decoded JSON written to {}", jsonPath.string()), "Aftermath");
                }
            }
            GFSDK_Aftermath_GpuCrashDump_DestroyDecoder(decoder);
        }

        logError(std::format("Aftermath GPU crash dump written to {}", dmpPath.string()), "Aftermath");
        std::cerr << "Aftermath GPU crash dump written to " << dmpPath.string() << '\n' << std::flush;
    }

    void GFSDK_AFTERMATH_CALL shaderDebugInfoCb(const void* pShaderDebugInfo, const uint32_t shaderDebugInfoSize,
                                                void* pUserData)
    {
        if (pShaderDebugInfo == nullptr || shaderDebugInfoSize == 0 || pUserData == nullptr) {
            return;
        }
        GFSDK_Aftermath_ShaderDebugInfoIdentifier id{};
        if (!GFSDK_Aftermath_SUCCEED(GFSDK_Aftermath_GetShaderDebugInfoIdentifier(
                GFSDK_Aftermath_Version_API, pShaderDebugInfo, shaderDebugInfoSize, &id))) {
            return;
        }
        auto* s = static_cast<AftermathState*>(pUserData);
        std::filesystem::path nvdbgPath;
        {
            const std::lock_guard lock(s->mutex);
            if (s->dumpDir.empty()) {
                s->dumpDir = resolveDumpDirectory();
            }
            auto& bytes = s->shaderDebugInfos[{id.id[0], id.id[1]}];
            bytes.resize(shaderDebugInfoSize);
            std::memcpy(bytes.data(), pShaderDebugInfo, shaderDebugInfoSize);
            nvdbgPath = s->dumpDir / std::format("shader_{:016X}_{:016X}.nvdbg", id.id[0], id.id[1]);
        }
        writeBinaryFile(nvdbgPath, pShaderDebugInfo, shaderDebugInfoSize);
    }

    void GFSDK_AFTERMATH_CALL crashDumpDescriptionCb(PFN_GFSDK_Aftermath_AddGpuCrashDumpDescription addDescription,
                                                     void* pUserData)
    {
        if (addDescription == nullptr || pUserData == nullptr) {
            return;
        }
        addDescription(GFSDK_Aftermath_GpuCrashDumpDescriptionKey_ApplicationName, "engine-test");
        addDescription(GFSDK_Aftermath_GpuCrashDumpDescriptionKey_ApplicationVersion, "Debug");
        auto* s = static_cast<AftermathState*>(pUserData);
        const std::lock_guard lock(s->mutex);
        for (const auto& [slot, text] : s->descriptions) {
            addDescription(GFSDK_Aftermath_GpuCrashDumpDescriptionKey_UserDefined + slot, text.c_str());
        }
    }

    void GFSDK_AFTERMATH_CALL resolveMarkerCb(const void* pMarkerData, const uint32_t markerDataSize, void* pUserData,
                                              PFN_GFSDK_Aftermath_ResolveMarker resolveMarker)
    {
        if (markerDataSize != 0 || pMarkerData == nullptr || pUserData == nullptr || resolveMarker == nullptr) {
            return;
        }
        auto* s = static_cast<AftermathState*>(pUserData);
        const std::lock_guard lock(s->mutex);
        const auto it = s->markers.find(reinterpret_cast<uintptr_t>(pMarkerData));
        if (it != s->markers.end() && !it->second.empty()) {
            resolveMarker(it->second.data(), static_cast<uint32_t>(it->second.size()));
        }
    }
} // namespace

namespace aftermath
{
    bool initialize()
    {
        AftermathState& s = state();
        if (s.enabled.load(std::memory_order_relaxed)) {
            return true;
        }
        if (const char* env = std::getenv("ENGINE_AFTERMATH"); env != nullptr && std::string_view(env) == "0") {
            logInfo("Aftermath disabled via ENGINE_AFTERMATH=0", "Aftermath");
            return false;
        }
        {
            const std::lock_guard lock(s.mutex);
            if (s.dumpDir.empty()) {
                s.dumpDir = resolveDumpDirectory();
            }
        }
        const GFSDK_Aftermath_Result res = GFSDK_Aftermath_EnableGpuCrashDumps(
            GFSDK_Aftermath_Version_API, GFSDK_Aftermath_GpuCrashDumpWatchedApiFlags_Vulkan,
            GFSDK_Aftermath_GpuCrashDumpFeatureFlags_DeferDebugInfoCallbacks, &gpuCrashDumpCb, &shaderDebugInfoCb,
            &crashDumpDescriptionCb, &resolveMarkerCb, &s);
        if (!GFSDK_Aftermath_SUCCEED(res)) {
            logInfo(std::format("Aftermath GPU crash dumps unavailable (result {:#x})", static_cast<uint32_t>(res)),
                    "Aftermath");
            return false;
        }
        s.enabled.store(true, std::memory_order_release);
        logInfo(std::format("Nsight Aftermath GPU crash dumps enabled (output -> {})", s.dumpDir.string()),
                "Aftermath");
        return true;
    }

    void shutdown()
    {
        AftermathState& s = state();
        if (!s.enabled.exchange(false, std::memory_order_acq_rel)) {
            return;
        }
        s.checkpointsEnabled.store(false, std::memory_order_release);
        GFSDK_Aftermath_DisableGpuCrashDumps();
    }

    bool isEnabled() noexcept { return state().enabled.load(std::memory_order_acquire); }

    bool areAutomaticCheckpointsRequested() noexcept
    {
        const char* env = std::getenv("ENGINE_AFTERMATH_CALLSTACKS");
        return env != nullptr && *env != '\0' && std::string_view(env) != "0";
    }

    void setCheckpointsEnabled(bool enabled) noexcept
    {
        state().checkpointsEnabled.store(enabled, std::memory_order_release);
    }

    bool isCheckpointsEnabled() noexcept { return state().checkpointsEnabled.load(std::memory_order_acquire); }

    void recordCheckpoint(const vk::raii::CommandBuffer& cmd, std::string_view label) noexcept
    {
        AftermathState& s = state();
        if (!s.checkpointsEnabled.load(std::memory_order_relaxed) || label.empty()) {
            return;
        }
        const void* token = label.data();
        {
            const std::lock_guard lock(s.mutex);
            s.markers.try_emplace(reinterpret_cast<uintptr_t>(token), std::string(label));
        }
        cmd.setCheckpointNV(token);
    }

    void registerSpirvShader(std::span<const char> spirv)
    {
        AftermathState& s = state();
        if (!s.enabled.load(std::memory_order_relaxed) || spirv.empty()) {
            return;
        }
        GFSDK_Aftermath_SpirvCode code{};
        code.pData = spirv.data();
        code.size = static_cast<uint32_t>(spirv.size());
        GFSDK_Aftermath_ShaderBinaryHash hash{};
        if (!GFSDK_Aftermath_SUCCEED(GFSDK_Aftermath_GetShaderHashSpirv(GFSDK_Aftermath_Version_API, &code, &hash))) {
            return;
        }
        const std::lock_guard lock(s.mutex);
        auto& entry = s.spirvShaders[hash.hash];
        if (entry.empty()) {
            entry.resize(spirv.size());
            std::memcpy(entry.data(), spirv.data(), spirv.size());
        }
    }

    void setDescription(uint32_t slot, std::string_view value)
    {
        AftermathState& s = state();
        if (!s.enabled.load(std::memory_order_relaxed)) {
            return;
        }
        const std::lock_guard lock(s.mutex);
        s.descriptions[slot] = std::string(value);
    }

    void waitForCrashDump(std::chrono::milliseconds timeout)
    {
        if (!state().enabled.load(std::memory_order_acquire)) {
            return;
        }
        GFSDK_Aftermath_CrashDump_Status status = GFSDK_Aftermath_CrashDump_Status_Unknown;
        if (!GFSDK_Aftermath_SUCCEED(GFSDK_Aftermath_GetCrashDumpStatus(&status))) {
            return;
        }
        if (status == GFSDK_Aftermath_CrashDump_Status_NotStarted) {
            return;
        }
        const auto start = std::chrono::steady_clock::now();
        while (status != GFSDK_Aftermath_CrashDump_Status_CollectingDataFailed &&
               status != GFSDK_Aftermath_CrashDump_Status_Finished &&
               std::chrono::steady_clock::now() - start < timeout) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            if (!GFSDK_Aftermath_SUCCEED(GFSDK_Aftermath_GetCrashDumpStatus(&status))) {
                break;
            }
        }
        if (status == GFSDK_Aftermath_CrashDump_Status_Finished) {
            logInfo(std::format("Aftermath finished writing GPU crash dump: {}", lastCrashDumpPath()), "Aftermath");
        } else {
            logError(std::format("Aftermath crash dump ended with status {}", static_cast<uint32_t>(status)),
                     "Aftermath");
        }
    }

    std::string lastCrashDumpPath()
    {
        AftermathState& s = state();
        const std::lock_guard lock(s.mutex);
        return s.lastDumpPath;
    }
} // namespace aftermath
#endif
