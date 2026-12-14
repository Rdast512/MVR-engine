#include "vk_omm.hpp"

#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "../util/vk_tracy.hpp"
#include "../util/vk_utils.hpp"

#include <omm.h>
#include <taskflow/algorithm/for_each.hpp>
#include <taskflow/taskflow.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

// Verify NVIDIA OMM SDK descriptor and enum layouts match Vulkan VK_EXT_opacity_micromap directly.
static_assert(sizeof(ommCpuOpacityMicromapDesc) == sizeof(vk::MicromapTriangleEXT));
static_assert(offsetof(ommCpuOpacityMicromapDesc, offset) == offsetof(vk::MicromapTriangleEXT, dataOffset));
static_assert(offsetof(ommCpuOpacityMicromapDesc, subdivisionLevel) ==
              offsetof(vk::MicromapTriangleEXT, subdivisionLevel));
static_assert(offsetof(ommCpuOpacityMicromapDesc, format) == offsetof(vk::MicromapTriangleEXT, format));
static_assert(static_cast<uint32_t>(ommFormat_OC1_2_State) ==
              static_cast<uint32_t>(vk::OpacityMicromapFormatEXT::e2State));
static_assert(static_cast<uint32_t>(ommFormat_OC1_4_State) ==
              static_cast<uint32_t>(vk::OpacityMicromapFormatEXT::e4State));
static_assert(static_cast<int32_t>(ommSpecialIndex_FullyTransparent) ==
              static_cast<int32_t>(vk::OpacityMicromapSpecialIndexEXT::eFullyTransparent));
static_assert(static_cast<int32_t>(ommSpecialIndex_FullyOpaque) ==
              static_cast<int32_t>(vk::OpacityMicromapSpecialIndexEXT::eFullyOpaque));
static_assert(static_cast<int32_t>(ommSpecialIndex_FullyUnknownTransparent) ==
              static_cast<int32_t>(vk::OpacityMicromapSpecialIndexEXT::eFullyUnknownTransparent));
static_assert(static_cast<int32_t>(ommSpecialIndex_FullyUnknownOpaque) ==
              static_cast<int32_t>(vk::OpacityMicromapSpecialIndexEXT::eFullyUnknownOpaque));

namespace
{
    constexpr const char* kOmmPoolTracyName = "GPU/OmmPool";
    constexpr vk::DeviceSize kMicromapAlignment = 256u;

    struct TransientBuffer
    {
        VmaAllocator allocator = nullptr;
        vk::raii::Buffer buffer = nullptr;
        VmaAllocation memory = nullptr;
        void* mapped = nullptr;
        vk::DeviceAddress address = 0;
        vk::DeviceSize size = 0;

        TransientBuffer() = default;
        ~TransientBuffer() { destroy(); }

        TransientBuffer(const TransientBuffer&) = delete;
        TransientBuffer& operator=(const TransientBuffer&) = delete;
        TransientBuffer(TransientBuffer&& other) noexcept :
            allocator(std::exchange(other.allocator, nullptr)), buffer(std::move(other.buffer)),
            memory(std::exchange(other.memory, nullptr)), mapped(std::exchange(other.mapped, nullptr)),
            address(std::exchange(other.address, 0)), size(std::exchange(other.size, 0))
        {
        }
        TransientBuffer& operator=(TransientBuffer&& other) noexcept
        {
            if (this != &other) {
                destroy();
                allocator = std::exchange(other.allocator, nullptr);
                buffer = std::move(other.buffer);
                memory = std::exchange(other.memory, nullptr);
                mapped = std::exchange(other.mapped, nullptr);
                address = std::exchange(other.address, 0);
                size = std::exchange(other.size, 0);
            }
            return *this;
        }

        void destroy() noexcept
        {
            if (allocator != nullptr && memory != nullptr) {
                destroyVmaBuffer(allocator, buffer, memory);
            }
            mapped = nullptr;
            address = 0;
            size = 0;
        }
    };

    [[nodiscard]] TransientBuffer createDeviceTransient(vk::DeviceSize size, vk::BufferUsageFlags2 usage,
                                                        vk::DeviceSize minAlignment, VmaAllocator allocator,
                                                        const Device& device, std::string_view debugName)
    {
        TransientBuffer out;
        out.allocator = allocator;
        out.size = std::max<vk::DeviceSize>(size, 16u);
        createBuffer(out.size, usage | vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                     vk::MemoryPropertyFlagBits::eDeviceLocal, out.buffer, out.memory, allocator, device.vkdevice,
                     device.queueFamilyIndices, debugName, 0, minAlignment);
        out.address = device.vkdevice.getBufferAddress({.buffer = *out.buffer});
        return out;
    }

    [[nodiscard]] TransientBuffer createHostTransient(vk::DeviceSize size, vk::BufferUsageFlags2 usage,
                                                      vk::DeviceSize minAlignment, VmaAllocator allocator,
                                                      const Device& device, std::string_view debugName)
    {
        TransientBuffer out;
        out.allocator = allocator;
        out.size = std::max<vk::DeviceSize>(size, 16u);
        createBuffer(out.size, usage | vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent, out.buffer,
                     out.memory, allocator, device.vkdevice, device.queueFamilyIndices, debugName,
                     VMA_ALLOCATION_CREATE_MAPPED_BIT, minAlignment);
        VmaAllocationInfo info{};
        vmaGetAllocationInfo(allocator, out.memory, &info);
        out.mapped = info.pMappedData;
        out.address = device.vkdevice.getBufferAddress({.buffer = *out.buffer});
        return out;
    }

    [[nodiscard]] std::string formatBytes(vk::DeviceSize bytes)
    {
        constexpr double kKiB = 1024.0;
        constexpr double kMiB = kKiB * 1024.0;
        if (bytes >= static_cast<vk::DeviceSize>(kMiB)) {
            return std::format("{:.2f} MiB", static_cast<double>(bytes) / kMiB);
        }
        if (bytes >= 1024u) {
            return std::format("{:.1f} KiB", static_cast<double>(bytes) / kKiB);
        }
        return std::format("{} B", bytes);
    }

    void ommLogCallback(ommMessageSeverity severity, const char* message, void* /*userArg*/)
    {
        if (message == nullptr) {
            return;
        }
        switch (severity) {
        case ommMessageSeverity_Info:
            logDebug(std::format("OMM SDK: {}", message), "OMM");
            break;
        case ommMessageSeverity_PerfWarning:
            logWarn(std::format("OMM SDK: {}", message), "OMM");
            break;
        case ommMessageSeverity_Error:
        case ommMessageSeverity_Fatal:
            logError(std::format("OMM SDK: {}", message), "OMM");
            break;
        default:
            break;
        }
    }

    [[nodiscard]] ommTextureAddressMode gltfWrapToOmm(int32_t wrap) noexcept
    {
        switch (wrap) {
        case 33071: // GL_CLAMP_TO_EDGE
            return ommTextureAddressMode_Clamp;
        case 33648: // GL_MIRRORED_REPEAT
            return ommTextureAddressMode_Mirror;
        default: // 10497 GL_REPEAT
            return ommTextureAddressMode_Wrap;
        }
    }

    [[nodiscard]] ommTextureFilterMode gltfFilterToOmm(int32_t minFilter, int32_t magFilter) noexcept
    {
        const bool magNearest = magFilter == 9728;
        const bool minNearest = minFilter == 9728 || minFilter == 9984 || minFilter == 9986;
        return (magNearest && (minFilter < 0 || minNearest)) ? ommTextureFilterMode_Nearest
                                                             : ommTextureFilterMode_Linear;
    }

    [[nodiscard]] bool isIdentityUvTransform(const MaterialUvTransform& uvXform) noexcept
    {
        return uvXform.offset == glm::vec2{0.0f, 0.0f} && uvXform.scale == glm::vec2{1.0f, 1.0f} &&
            uvXform.rotation == 0.0f;
    }

    [[nodiscard]] glm::vec2 applyUvMatrix(const GpuUvMatrix& m, glm::vec2 uv) noexcept
    {
        return {m.row0.x * uv.x + m.row0.y * uv.y + m.row0.z, m.row1.x * uv.x + m.row1.y * uv.y + m.row1.z};
    }

    struct AlphaPrimJob
    {
        uint32_t primitiveIndex = 0;
        uint32_t baseColorTex = kNoneIndex;
        uint32_t baseColorSamp = kNoneIndex;
        uint8_t baseColorUv = 0;
        float alphaFactor = 1.0f;
        float alphaCutoff = 0.5f;
        bool hasUvTransform = false;
        GpuUvMatrix uvMatrix{};
        uint32_t triangleCount = 0;
        std::vector<uint32_t> clusterFirstTriangle;
        std::vector<glm::vec2> triangleUvs; // 3 * triangleCount in final cluster-then-triangle order
    };

    using BakedPrimitive = BakedPrimitiveOmm;

    void fillConstantSpecialIndices(BakedPrimitive& out, const AlphaPrimJob& job, ommSpecialIndex specialIndex,
                                    uint32_t ommFormatValue)
    {
        out.primitiveIndex = job.primitiveIndex;
        out.triangleCount = job.triangleCount;
        out.clusterFirstTriangle = job.clusterFirstTriangle;
        out.indexStride = sizeof(int16_t);
        out.format = ommFormatValue;
        out.indexBytes.resize(static_cast<size_t>(job.triangleCount) * sizeof(int16_t));
        const auto val = static_cast<int16_t>(specialIndex);
        auto* dst = reinterpret_cast<int16_t*>(out.indexBytes.data());
        std::fill(dst, dst + job.triangleCount, val);
        if (specialIndex == ommSpecialIndex_FullyTransparent) {
            out.specialTransparent = job.triangleCount;
        } else if (specialIndex == ommSpecialIndex_FullyOpaque) {
            out.specialOpaque = job.triangleCount;
        } else if (specialIndex == ommSpecialIndex_FullyUnknownTransparent) {
            out.specialUnknownTransparent = job.triangleCount;
        } else {
            out.specialUnknownOpaque = job.triangleCount;
        }
        out.valid = true;
    }

    void countIndexSpecials(BakedPrimitive& out, uint32_t count)
    {
        const auto tally = [&](int32_t idx)
        {
            if (idx == ommSpecialIndex_FullyTransparent) {
                ++out.specialTransparent;
            } else if (idx == ommSpecialIndex_FullyOpaque) {
                ++out.specialOpaque;
            } else if (idx == ommSpecialIndex_FullyUnknownTransparent) {
                ++out.specialUnknownTransparent;
            } else if (idx == ommSpecialIndex_FullyUnknownOpaque) {
                ++out.specialUnknownOpaque;
            }
        };
        if (out.indexStride == sizeof(int16_t)) {
            const auto* ptr = reinterpret_cast<const int16_t*>(out.indexBytes.data());
            for (uint32_t i = 0; i < count; ++i) {
                tally(ptr[i]);
            }
        } else if (out.indexStride == sizeof(int32_t)) {
            const auto* ptr = reinterpret_cast<const int32_t*>(out.indexBytes.data());
            for (uint32_t i = 0; i < count; ++i) {
                tally(ptr[i]);
            }
        }
    }

    [[nodiscard]] BakedPrimitive bakePrimitiveWithTexture(const AlphaPrimJob& job, ommBaker baker, ommCpuTexture ommTex,
                                                          const SamplerOmmParams& samplerParams, ommFormat ommFmt,
                                                          uint8_t maxSubdiv, float dynamicScale, uint32_t maxArrayBytes)
    {
        ZoneScopedN("Omm::bakePrimitive");
        BakedPrimitive out{};
        out.primitiveIndex = job.primitiveIndex;
        out.triangleCount = job.triangleCount;
        out.clusterFirstTriangle = job.clusterFirstTriangle;
        out.format = static_cast<uint32_t>(ommFmt);

        if (job.alphaFactor <= 0.0f) {
            const ommSpecialIndex state =
                (0.0f < job.alphaCutoff) ? ommSpecialIndex_FullyTransparent : ommSpecialIndex_FullyOpaque;
            fillConstantSpecialIndices(out, job, state, static_cast<uint32_t>(ommFmt));
            return out;
        }

        const float texCutoff = job.alphaCutoff / job.alphaFactor;
        if (texCutoff <= 0.0f) {
            fillConstantSpecialIndices(out, job, ommSpecialIndex_FullyOpaque, static_cast<uint32_t>(ommFmt));
            return out;
        }
        if (texCutoff > 1.0f) {
            fillConstantSpecialIndices(out, job, ommSpecialIndex_FullyTransparent, static_cast<uint32_t>(ommFmt));
            return out;
        }

        // glTF 2.0 keeps alpha >= cutoff while OMM SDK evaluates alpha > alphaCutoff; nudge down by 1e-5 for UNORM8
        const float bakerCutoff = std::max(0.0f, texCutoff - 1e-5f);

        std::vector<uint32_t> sequentialIndices(job.triangleUvs.size());
        for (uint32_t i = 0; i < static_cast<uint32_t>(sequentialIndices.size()); ++i) {
            sequentialIndices[i] = i;
        }

        ommCpuBakeInputDesc bakeDesc = ommCpuBakeInputDescDefault();
        bakeDesc.bakeFlags = ommCpuBakeFlags_None;
        bakeDesc.texture = ommTex;
        bakeDesc.runtimeSamplerDesc.addressingMode = gltfWrapToOmm(samplerParams.wrapS);
        bakeDesc.runtimeSamplerDesc.filter = gltfFilterToOmm(samplerParams.minFilter, samplerParams.magFilter);
        bakeDesc.runtimeSamplerDesc.borderAlpha = 0.0f;
        bakeDesc.alphaMode = ommAlphaMode_Test;
        bakeDesc.texCoordFormat = ommTexCoordFormat_UV32_FLOAT;
        bakeDesc.texCoords = job.triangleUvs.data();
        bakeDesc.texCoordStrideInBytes = sizeof(glm::vec2);
        bakeDesc.indexFormat = ommIndexFormat_UINT_32;
        bakeDesc.indexBuffer = sequentialIndices.data();
        bakeDesc.indexCount = static_cast<uint32_t>(sequentialIndices.size());
        bakeDesc.dynamicSubdivisionScale = dynamicScale;
        bakeDesc.rejectionThreshold = 0.0f;
        bakeDesc.alphaCutoff = bakerCutoff;
        bakeDesc.alphaCutoffLessEqual = ommOpacityState_Transparent;
        bakeDesc.alphaCutoffGreater = ommOpacityState_Opaque;
        bakeDesc.format = ommFmt;
        bakeDesc.unknownStatePromotion = ommUnknownStatePromotion_Nearest;
        bakeDesc.unresolvedTriState = ommSpecialIndex_FullyUnknownOpaque;
        bakeDesc.maxSubdivisionLevel = maxSubdiv;
        bakeDesc.maxArrayDataSize = maxArrayBytes;

        ommCpuBakeResult bakeResult = nullptr;
        const ommResult res = ommCpuBake(baker, &bakeDesc, &bakeResult);
        if (res != ommResult_SUCCESS || bakeResult == nullptr) {
            logWarn(std::format("OMM bake failed for primitive {} (ommResult={}); falling back to UnknownOpaque",
                                job.primitiveIndex, static_cast<int>(res)),
                    "OMM");
            fillConstantSpecialIndices(out, job, ommSpecialIndex_FullyUnknownOpaque, static_cast<uint32_t>(ommFmt));
            return out;
        }

        const ommCpuBakeResultDesc* desc = nullptr;
        if (ommCpuGetBakeResultDesc(bakeResult, &desc) != ommResult_SUCCESS || desc == nullptr ||
            desc->indexCount != job.triangleCount) {
            ommCpuDestroyBakeResult(bakeResult);
            logWarn(std::format("OMM bake result invalid for primitive {}; falling back to UnknownOpaque",
                                job.primitiveIndex),
                    "OMM");
            fillConstantSpecialIndices(out, job, ommSpecialIndex_FullyUnknownOpaque, static_cast<uint32_t>(ommFmt));
            return out;
        }

        if (desc->indexFormat == ommIndexFormat_UINT_16) {
            out.indexStride = sizeof(int16_t);
        } else if (desc->indexFormat == ommIndexFormat_UINT_32) {
            out.indexStride = sizeof(int32_t);
        } else {
            ommCpuDestroyBakeResult(bakeResult);
            fillConstantSpecialIndices(out, job, ommSpecialIndex_FullyUnknownOpaque, static_cast<uint32_t>(ommFmt));
            return out;
        }

        const size_t indexByteCount = static_cast<size_t>(desc->indexCount) * out.indexStride;
        out.indexBytes.resize(indexByteCount);
        if (indexByteCount > 0 && desc->indexBuffer != nullptr) {
            std::memcpy(out.indexBytes.data(), desc->indexBuffer, indexByteCount);
        }
        countIndexSpecials(out, desc->indexCount);

        if (desc->descArrayCount > 0 && desc->arrayDataSize > 0 && desc->arrayData != nullptr &&
            desc->descArray != nullptr) {
            out.arrayData.resize(desc->arrayDataSize);
            std::memcpy(out.arrayData.data(), desc->arrayData, desc->arrayDataSize);
            out.descArray.resize(desc->descArrayCount);
            std::memcpy(out.descArray.data(), desc->descArray,
                        static_cast<size_t>(desc->descArrayCount) * sizeof(vk::MicromapTriangleEXT));

            out.usages.reserve(desc->descArrayHistogramCount);
            for (uint32_t h = 0; h < desc->descArrayHistogramCount; ++h) {
                const ommCpuOpacityMicromapUsageCount& entry = desc->descArrayHistogram[h];
                if (entry.count == 0u) {
                    continue;
                }
                out.usages.push_back(vk::MicromapUsageEXT{
                    .count = entry.count,
                    .subdivisionLevel = entry.subdivisionLevel,
                    .format = entry.format,
                });
                if (entry.subdivisionLevel < out.subdivHistogram.size()) {
                    out.subdivHistogram[entry.subdivisionLevel] += entry.count;
                }
            }
        }

        ommCpuDestroyBakeResult(bakeResult);
        out.valid = true;
        return out;
    }
} // namespace

OmmBakeConfig OmmBakeConfig::fromEnv()
{
    OmmBakeConfig cfg{};
    if (const char* enableEnv = std::getenv("ENGINE_OMM_ENABLE"); enableEnv != nullptr && enableEnv[0] == '0') {
        cfg.enabled = false;
    }
    if (const char* fmtEnv = std::getenv("ENGINE_OMM_FORMAT"); fmtEnv != nullptr) {
        const std::string_view sv(fmtEnv);
        if (sv == "4" || sv == "4state" || sv == "4-state" || sv == "four") {
            cfg.format = OmmBakeFormat::FourState;
        } else if (sv == "2" || sv == "2state" || sv == "2-state" || sv == "two") {
            cfg.format = OmmBakeFormat::TwoState;
        }
    }
    if (const char* subdivEnv = std::getenv("ENGINE_OMM_MAX_SUBDIV"); subdivEnv != nullptr) {
        const int parsed = std::atoi(subdivEnv);
        if (parsed >= 0 && parsed <= 12) {
            cfg.maxSubdivisionLevel = static_cast<uint32_t>(parsed);
        }
    }
    if (const char* budgetEnv = std::getenv("ENGINE_OMM_BUDGET_MIB"); budgetEnv != nullptr) {
        const int parsed = std::atoi(budgetEnv);
        if (parsed > 0) {
            cfg.maxArrayDataSizeBytes = static_cast<vk::DeviceSize>(parsed) * 1024u * 1024u;
        }
    }
    return cfg;
}

uint64_t OmmBakeConfig::configHash() const noexcept
{
    uint64_t h = 14695981039346656037ull;
    const auto mix = [&h](uint64_t v) noexcept
    {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix(enabled ? 1ull : 0ull);
    mix(static_cast<uint64_t>(format));
    mix(maxSubdivisionLevel);
    uint32_t scaleBits = 0;
    std::memcpy(&scaleBits, &dynamicSubdivisionScale, sizeof(scaleBits));
    mix(scaleBits);
    mix(static_cast<uint64_t>(maxArrayDataSizeBytes));
    return h;
}

ModelOmmData::~ModelOmmData() { destroy(); }

ModelOmmData::ModelOmmData(ModelOmmData&& other) noexcept :
    allocator(std::exchange(other.allocator, nullptr)), micromapStorage(std::move(other.micromapStorage)),
    micromapStorageMemory(std::exchange(other.micromapStorageMemory, nullptr)),
    micromapStorageAddress(std::exchange(other.micromapStorageAddress, 0)),
    micromapStorageBytes(std::exchange(other.micromapStorageBytes, 0)), indexBuffer(std::move(other.indexBuffer)),
    indexBufferMemory(std::exchange(other.indexBufferMemory, nullptr)),
    indexBufferAddress(std::exchange(other.indexBufferAddress, 0)),
    indexBufferBytes(std::exchange(other.indexBufferBytes, 0)), micromaps(std::move(other.micromaps)),
    primitives(std::move(other.primitives)), alphaPrimitiveCount(std::exchange(other.alphaPrimitiveCount, 0)),
    bakedMicromapCount(std::exchange(other.bakedMicromapCount, 0)),
    totalAlphaTriangles(std::exchange(other.totalAlphaTriangles, 0)),
    totalUniqueOmms(std::exchange(other.totalUniqueOmms, 0)), subdivHistogram(other.subdivHistogram),
    cpuBakeMs(std::exchange(other.cpuBakeMs, 0.0)), gpuBuildMs(std::exchange(other.gpuBuildMs, 0.0))
{
    other.subdivHistogram.fill(0u);
}

ModelOmmData& ModelOmmData::operator=(ModelOmmData&& other) noexcept
{
    if (this != &other) {
        destroy();
        allocator = std::exchange(other.allocator, nullptr);
        micromapStorage = std::move(other.micromapStorage);
        micromapStorageMemory = std::exchange(other.micromapStorageMemory, nullptr);
        micromapStorageAddress = std::exchange(other.micromapStorageAddress, 0);
        micromapStorageBytes = std::exchange(other.micromapStorageBytes, 0);
        indexBuffer = std::move(other.indexBuffer);
        indexBufferMemory = std::exchange(other.indexBufferMemory, nullptr);
        indexBufferAddress = std::exchange(other.indexBufferAddress, 0);
        indexBufferBytes = std::exchange(other.indexBufferBytes, 0);
        micromaps = std::move(other.micromaps);
        primitives = std::move(other.primitives);
        alphaPrimitiveCount = std::exchange(other.alphaPrimitiveCount, 0);
        bakedMicromapCount = std::exchange(other.bakedMicromapCount, 0);
        totalAlphaTriangles = std::exchange(other.totalAlphaTriangles, 0);
        totalUniqueOmms = std::exchange(other.totalUniqueOmms, 0);
        subdivHistogram = other.subdivHistogram;
        other.subdivHistogram.fill(0u);
        cpuBakeMs = std::exchange(other.cpuBakeMs, 0.0);
        gpuBuildMs = std::exchange(other.gpuBuildMs, 0.0);
    }
    return *this;
}

void ModelOmmData::destroy() noexcept
{
    // Destroy VkMicromapEXT handles strictly before their backing storage VkBuffer and VMA allocation.
    micromaps.clear();
    if (allocator != nullptr) {
        if (micromapStorageMemory != nullptr) {
            tracyResourceFree(static_cast<VkBuffer>(*micromapStorage), kOmmPoolTracyName);
            destroyVmaBuffer(allocator, micromapStorage, micromapStorageMemory);
        }
        if (indexBufferMemory != nullptr) {
            tracyResourceFree(static_cast<VkBuffer>(*indexBuffer), kOmmPoolTracyName);
            destroyVmaBuffer(allocator, indexBuffer, indexBufferMemory);
        }
    }
    micromapStorageAddress = 0;
    micromapStorageBytes = 0;
    indexBufferAddress = 0;
    indexBufferBytes = 0;
    primitives.clear();
    alphaPrimitiveCount = 0;
    bakedMicromapCount = 0;
    totalAlphaTriangles = 0;
    totalUniqueOmms = 0;
    subdivHistogram.fill(0u);
    cpuBakeMs = 0.0;
    gpuBuildMs = 0.0;
}

BakedModelOmm bakeModelOmmCpu(const Device& device, const ModelOmmInput& input)
{
    ZoneScopedN("Omm::bakeModelCpu");
    BakedModelOmm bakedModel{};
    if (!input.config.enabled || input.modelPrimitives.empty() || input.scratchMeshlets.empty()) {
        return bakedModel;
    }

    const ommFormat ommFmt =
        input.config.format == OmmBakeFormat::FourState ? ommFormat_OC1_4_State : ommFormat_OC1_2_State;
    const auto& ommProps = device.capabilities.opacityMicromap;
    const uint32_t hwMaxSubdiv = input.config.format == OmmBakeFormat::FourState
        ? ommProps.maxOpacity4StateSubdivisionLevel
        : ommProps.maxOpacity2StateSubdivisionLevel;
    const uint8_t clampedMaxSubdiv =
        static_cast<uint8_t>(std::min<uint32_t>(input.config.maxSubdivisionLevel, hwMaxSubdiv));

    // 1. Identify AlphaMask & AlphaBlend primitives and extract UVs in exact final cluster-then-triangle order.
    std::vector<AlphaPrimJob> jobs;
    uint32_t defaultMatId = input.materialStore.defaultMaterialId();
    uint64_t totalJobTriangles = 0;

    for (size_t p = 0; p < input.modelPrimitives.size(); ++p) {
        const GpuPrimitive& prim = input.modelPrimitives[p];
        if (prim.meshletCount == 0u) {
            continue;
        }
        const uint32_t matId = prim.materialId < input.materialStore.size() ? prim.materialId : defaultMatId;
        const MaterialStore::MaterialInfo& matInfo = input.materialStore.infos[matId];
        const GpuMaterial& mat = matInfo.material;
        const uint32_t alphaMode = mat.flags & GpuMaterialFlag::AlphaModeMask;
        if (alphaMode == GpuMaterialFlag::AlphaOpaque) {
            continue;
        }

        AlphaPrimJob job{};
        job.primitiveIndex = static_cast<uint32_t>(p);
        job.baseColorTex = mat.baseColorTex;
        job.baseColorSamp = mat.baseColorSamp;
        job.baseColorUv = mat.baseColorUv;
        job.alphaFactor = mat.baseColorFactor.a;
        // 1.0 treats AlphaBlend as alpha-tested at cutoff 0.5 per engine_spec.md §12.3
        job.alphaCutoff = (alphaMode == GpuMaterialFlag::AlphaBlend) ? 0.5f : mat.alphaCutoff;
        job.hasUvTransform = !isIdentityUvTransform(matInfo.extension.baseColorUv);
        if (job.hasUvTransform) {
            job.uvMatrix = packUvMatrix(matInfo.extension.baseColorUv);
        }

        job.clusterFirstTriangle.reserve(prim.meshletCount);
        uint32_t primTriangles = 0;
        for (uint32_t localM = 0; localM < prim.meshletCount; ++localM) {
            const GpuMeshletDesc& desc = input.scratchMeshlets[prim.firstMeshlet + localM];
            job.clusterFirstTriangle.push_back(primTriangles);
            primTriangles += desc.triangleCount;
        }
        if (primTriangles == 0u) {
            continue;
        }
        job.triangleCount = primTriangles;
        job.triangleUvs.reserve(static_cast<size_t>(primTriangles) * 3u);

        const std::span<const glm::vec2> uvStream =
            (job.baseColorUv == 1u && !input.scratchUv1.empty()) ? input.scratchUv1 : input.scratchUv0;

        for (uint32_t localM = 0; localM < prim.meshletCount; ++localM) {
            const GpuMeshletDesc& desc = input.scratchMeshlets[prim.firstMeshlet + localM];
            for (uint32_t t = 0; t < desc.triangleCount; ++t) {
                const uint32_t triBase = desc.triangleOffset + t * 3u;
                for (uint32_t c = 0; c < 3u; ++c) {
                    const uint8_t localCorner = input.scratchMeshletTriangles[triBase + c];
                    const uint32_t vertexIdx = input.scratchMeshletVertices[desc.vertexOffset + localCorner];
                    glm::vec2 uv{0.0f, 0.0f};
                    if (vertexIdx < uvStream.size()) {
                        uv = uvStream[vertexIdx];
                    }
                    if (job.hasUvTransform) {
                        uv = applyUvMatrix(job.uvMatrix, uv);
                    }
                    job.triangleUvs.push_back(uv);
                }
            }
        }

        totalJobTriangles += primTriangles;
        jobs.push_back(std::move(job));
    }

    if (jobs.empty()) {
        return bakedModel;
    }

    // 2. Bake each alpha primitive in parallel (each worker owns its own ommBaker + ommCpuTexture, zero shared state).
    const auto cpuStart = std::chrono::steady_clock::now();
    std::vector<BakedPrimitive>& baked = bakedModel.primitives;
    baked.resize(jobs.size());
    std::vector<size_t> texturedJobs;
    texturedJobs.reserve(jobs.size());

    for (size_t i = 0; i < jobs.size(); ++i) {
        const uint32_t texHeap = jobs[i].baseColorTex;
        if (texHeap == kNoneIndex || !input.alphaPlanes.contains(texHeap)) {
            const ommSpecialIndex state = (jobs[i].alphaFactor < jobs[i].alphaCutoff) ? ommSpecialIndex_FullyTransparent
                                                                                      : ommSpecialIndex_FullyOpaque;
            fillConstantSpecialIndices(baked[i], jobs[i], state, static_cast<uint32_t>(ommFmt));
        } else {
            texturedJobs.push_back(i);
        }
    }

    const auto runTexturedJob = [&](size_t tIdx)
    {
        ZoneScopedN("Omm::cpuBakeJob");
        const size_t j = texturedJobs[tIdx];
        const AlphaPrimJob& job = jobs[j];
        const AlphaTexturePlane& plane = input.alphaPlanes.at(job.baseColorTex);

        ommBakerCreationDesc bakerDesc = ommBakerCreationDescDefault();
        bakerDesc.type = ommBakerType_CPU;
        bakerDesc.messageInterface.messageCallback = ommLogCallback;
        ommBaker baker = nullptr;
        if (ommCreateBaker(&bakerDesc, &baker) != ommResult_SUCCESS || baker == nullptr) {
            fillConstantSpecialIndices(baked[j], job, ommSpecialIndex_FullyUnknownOpaque,
                                       static_cast<uint32_t>(ommFmt));
            return;
        }

        ommCpuTextureMipDesc mipDesc = ommCpuTextureMipDescDefault();
        mipDesc.width = plane.width;
        mipDesc.height = plane.height;
        mipDesc.rowPitch = plane.width;
        mipDesc.textureData = plane.alpha.data();

        ommCpuTextureDesc texDesc = ommCpuTextureDescDefault();
        texDesc.format = ommCpuTextureFormat_UNORM8;
        texDesc.flags = ommCpuTextureFlags_None;
        texDesc.mips = &mipDesc;
        texDesc.mipCount = 1u;

        ommCpuTexture ommTex = nullptr;
        if (ommCpuCreateTexture(baker, &texDesc, &ommTex) != ommResult_SUCCESS || ommTex == nullptr) {
            ommDestroyBaker(baker);
            fillConstantSpecialIndices(baked[j], job, ommSpecialIndex_FullyUnknownOpaque,
                                       static_cast<uint32_t>(ommFmt));
            return;
        }

        SamplerOmmParams samplerParams{};
        if (const auto it = input.samplerOmmParams.find(job.baseColorSamp); it != input.samplerOmmParams.end()) {
            samplerParams = it->second;
        }
        const vk::DeviceSize proportionalBudget = totalJobTriangles > 0
            ? (input.config.maxArrayDataSizeBytes * job.triangleCount) / totalJobTriangles
            : input.config.maxArrayDataSizeBytes;
        const vk::DeviceSize clampedBudget = std::clamp<vk::DeviceSize>(
            proportionalBudget, vk::DeviceSize{64u} * 1024u,
            std::min<vk::DeviceSize>(input.config.maxArrayDataSizeBytes, std::numeric_limits<uint32_t>::max()));
        baked[j] = bakePrimitiveWithTexture(job, baker, ommTex, samplerParams, ommFmt, clampedMaxSubdiv,
                                            input.config.dynamicSubdivisionScale, static_cast<uint32_t>(clampedBudget));

        ommCpuDestroyTexture(baker, ommTex);
        ommDestroyBaker(baker);
    };

    {
        ZoneScopedN("Omm::cpuBake");
        if (texturedJobs.size() <= 1u) {
            for (size_t t = 0; t < texturedJobs.size(); ++t) {
                runTexturedJob(t);
            }
        } else {
            tf::Executor executor(
                std::min<size_t>(texturedJobs.size(), std::max<size_t>(1u, std::thread::hardware_concurrency())));
            tf::Taskflow taskflow;
            taskflow.for_each_index(size_t{0}, texturedJobs.size(), size_t{1}, runTexturedJob);
            executor.run(taskflow).wait();
        }
    }
    const auto cpuEnd = std::chrono::steady_clock::now();
    bakedModel.cpuBakeMs = std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count();

    // CLAS disables OMM evaluation when opacityMicromapArray == 0; synthesize a minimal 1-entry level-0
    // micromap for special-indices-only primitives that contain non-opaque triangles so -1 indices take effect.
    for (BakedPrimitive& bp : baked) {
        if (bp.valid && bp.descArray.empty() && bp.specialOpaque < bp.triangleCount) {
            bp.arrayData = {0u};
            bp.descArray = {vk::MicromapTriangleEXT{
                .dataOffset = 0u,
                .subdivisionLevel = 0u,
                .format = static_cast<uint16_t>(bp.format),
            }};
            bp.usages = {vk::MicromapUsageEXT{
                .count = 1u,
                .subdivisionLevel = 0u,
                .format = bp.format,
            }};
            bp.subdivHistogram[0] += 1u;
        }
    }
    return bakedModel;
}

namespace
{
    [[nodiscard]] ModelOmmData buildModelOmmFromBakedImpl(const Device& device, const VkAllocator& allocator,
                                                          FrameSync* frameSync, RebarUploadRing* uploadRing,
                                                          std::string_view modelName, uint32_t primitiveCount,
                                                          const BakedModelOmm& bakedModel)
    {
        ZoneScopedN("Omm::buildModelFromBaked");
        ModelOmmData result;
        result.allocator = allocator.allocator;
        result.primitives.resize(primitiveCount);
        result.cpuBakeMs = bakedModel.cpuBakeMs;

        const std::vector<BakedPrimitive>& baked = bakedModel.primitives;
        if (baked.empty() || primitiveCount == 0u) {
            return result;
        }

        // 3. Query VkMicromapEXT build sizes and pack GPU upload, storage, scratch, and index buffer layouts.
        const auto gpuStart = std::chrono::steady_clock::now();
        const vk::DeviceSize scratchAlign = std::max<vk::DeviceSize>(
            kMicromapAlignment,
            device.capabilities.accelerationStructure.minAccelerationStructureScratchOffsetAlignment);

        struct MicromapBuildPlan
        {
            size_t bakedIdx = 0;
            vk::DeviceSize storageOffset = 0;
            vk::DeviceSize storageSize = 0;
            vk::DeviceSize scratchOffset = 0;
            vk::DeviceSize scratchSize = 0;
            vk::DeviceSize dataUploadOffset = 0;
            vk::DeviceSize descUploadOffset = 0;
        };

        std::vector<MicromapBuildPlan> buildPlans;
        std::vector<vk::DeviceSize> primIndexOffsets(baked.size(), 0);
        vk::DeviceSize totalStorageBytes = 0;
        vk::DeviceSize totalScratchBytes = 0;
        vk::DeviceSize totalUploadBytes = 0;
        vk::DeviceSize totalIndexBytes = 0;

        for (size_t i = 0; i < baked.size(); ++i) {
            const BakedPrimitive& bp = baked[i];
            if (!bp.valid || bp.primitiveIndex >= primitiveCount) {
                continue;
            }

            result.alphaPrimitiveCount += 1u;
            result.totalAlphaTriangles += bp.triangleCount;
            result.totalUniqueOmms += static_cast<uint32_t>(bp.descArray.size());
            for (size_t s = 0; s < result.subdivHistogram.size(); ++s) {
                result.subdivHistogram[s] += bp.subdivHistogram[s];
            }

            totalIndexBytes = alignUpSize(totalIndexBytes, 4u);
            primIndexOffsets[i] = totalIndexBytes;
            totalIndexBytes += bp.indexBytes.size();

            if (!bp.descArray.empty() && !bp.arrayData.empty() && !bp.usages.empty()) {
                const vk::MicromapBuildInfoEXT sizeQueryInfo{
                    .type = vk::MicromapTypeEXT::eOpacityMicromap,
                    .flags = vk::BuildMicromapFlagBitsEXT::ePreferFastTrace,
                    .mode = vk::BuildMicromapModeEXT::eBuild,
                    .usageCountsCount = static_cast<uint32_t>(bp.usages.size()),
                    .pUsageCounts = bp.usages.data(),
                };
                const vk::MicromapBuildSizesInfoEXT sizes = device.vkdevice.getMicromapBuildSizesEXT(
                    vk::AccelerationStructureBuildTypeKHR::eDevice, sizeQueryInfo);

                if (sizes.micromapSize > 0) {
                    MicromapBuildPlan plan{};
                    plan.bakedIdx = i;
                    totalStorageBytes = alignUpSize(totalStorageBytes, kMicromapAlignment);
                    plan.storageOffset = totalStorageBytes;
                    plan.storageSize = sizes.micromapSize;
                    totalStorageBytes += sizes.micromapSize;

                    if (sizes.buildScratchSize > 0) {
                        totalScratchBytes = alignUpSize(totalScratchBytes, scratchAlign);
                        plan.scratchOffset = totalScratchBytes;
                        plan.scratchSize = sizes.buildScratchSize;
                        totalScratchBytes += sizes.buildScratchSize;
                    }

                    // VUID-vkCmdBuildMicromapsEXT-pInfos-07515: data and triangleArray BDAs must be 256-byte aligned
                    totalUploadBytes = alignUpSize(totalUploadBytes, kMicromapAlignment);
                    plan.dataUploadOffset = totalUploadBytes;
                    totalUploadBytes += bp.arrayData.size();

                    totalUploadBytes = alignUpSize(totalUploadBytes, kMicromapAlignment);
                    plan.descUploadOffset = totalUploadBytes;
                    totalUploadBytes += bp.descArray.size() * sizeof(vk::MicromapTriangleEXT);

                    buildPlans.push_back(plan);
                }
            }
        }

        // 4. Allocate permanent DeviceOnly buffers (micromapStorage + indexBuffer) and create VkMicromapEXT handles.
        if (totalIndexBytes > 0) {
            const vk::DeviceSize indexAllocBytes = alignUpSize(totalIndexBytes, 16u);
            createBuffer(indexAllocBytes,
                         vk::BufferUsageFlagBits2::eStorageBuffer |
                             vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR |
                             vk::BufferUsageFlagBits2::eShaderDeviceAddress | vk::BufferUsageFlagBits2::eTransferDst,
                         vk::MemoryPropertyFlagBits::eDeviceLocal, result.indexBuffer, result.indexBufferMemory,
                         allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                         std::format("OmmIndexBuf_{}", modelName), 0, 16u);
            result.indexBufferAddress = device.vkdevice.getBufferAddress({.buffer = *result.indexBuffer});
            result.indexBufferBytes = indexAllocBytes;
            tracyResourceAlloc(static_cast<VkBuffer>(*result.indexBuffer), static_cast<size_t>(indexAllocBytes),
                               kOmmPoolTracyName);
        }

        if (totalStorageBytes > 0 && !buildPlans.empty()) {
            const vk::DeviceSize storageAllocBytes = alignUpSize(totalStorageBytes, kMicromapAlignment);
            createBuffer(storageAllocBytes,
                         vk::BufferUsageFlagBits2::eMicromapStorageEXT | vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                         vk::MemoryPropertyFlagBits::eDeviceLocal, result.micromapStorage, result.micromapStorageMemory,
                         allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                         std::format("OmmStorage_{}", modelName), 0, kMicromapAlignment);
            result.micromapStorageAddress = device.vkdevice.getBufferAddress({.buffer = *result.micromapStorage});
            result.micromapStorageBytes = storageAllocBytes;
            tracyResourceAlloc(static_cast<VkBuffer>(*result.micromapStorage), static_cast<size_t>(storageAllocBytes),
                               kOmmPoolTracyName);

            result.micromaps.reserve(buildPlans.size());
            for (size_t planIdx = 0; planIdx < buildPlans.size(); ++planIdx) {
                const MicromapBuildPlan& plan = buildPlans[planIdx];
                const vk::MicromapCreateInfoEXT createInfo{
                    .buffer = *result.micromapStorage,
                    .offset = plan.storageOffset,
                    .size = plan.storageSize,
                    .type = vk::MicromapTypeEXT::eOpacityMicromap,
                };
                result.micromaps.emplace_back(device.vkdevice, createInfo);
                setDebugName(device.vkdevice, result.micromaps.back(),
                             std::format("Omm_{}_prim{}", modelName, baked[plan.bakedIdx].primitiveIndex));
            }
            result.bakedMicromapCount = static_cast<uint32_t>(result.micromaps.size());
        }

        // 5. Populate PrimitiveOmmData table for M5.2 CLAS consumers.
        for (size_t i = 0; i < baked.size(); ++i) {
            const BakedPrimitive& bp = baked[i];
            if (!bp.valid) {
                continue;
            }
            PrimitiveOmmData& dst = result.primitives[bp.primitiveIndex];
            dst.primitiveIndex = bp.primitiveIndex;
            dst.indexBufferAddress =
                !bp.indexBytes.empty() ? (result.indexBufferAddress + primIndexOffsets[i]) : vk::DeviceAddress{0};
            dst.indexStride = bp.indexStride;
            dst.triangleCount = bp.triangleCount;
            dst.uniqueOmmCount = static_cast<uint32_t>(bp.descArray.size());
            dst.specialTransparentCount = bp.specialTransparent;
            dst.specialOpaqueCount = bp.specialOpaque;
            dst.specialUnknownTransparentCount = bp.specialUnknownTransparent;
            dst.specialUnknownOpaqueCount = bp.specialUnknownOpaque;
            dst.format = bp.format;
            dst.clusterFirstTriangle = bp.clusterFirstTriangle;
        }
        for (size_t planIdx = 0; planIdx < buildPlans.size(); ++planIdx) {
            const MicromapBuildPlan& plan = buildPlans[planIdx];
            PrimitiveOmmData& dst = result.primitives[baked[plan.bakedIdx].primitiveIndex];
            dst.micromapIndex = static_cast<uint32_t>(planIdx);
            dst.micromapArrayAddress = result.micromapStorageAddress + plan.storageOffset;
            dst.micromapSize = plan.storageSize;
        }

        // 6. Stage index + OMM build input data and execute batched vkCmdBuildMicromapsEXT on compute/graphics queue.
        {
            ZoneScopedN("Omm::gpuBuild");
            TransientBuffer indexStaging;
            if (totalIndexBytes > 0) {
                indexStaging = createHostTransient(totalIndexBytes, vk::BufferUsageFlagBits2::eTransferSrc, 16u,
                                                   allocator.allocator, device, "OmmIndexStaging");
                auto* dstPtr = static_cast<uint8_t*>(indexStaging.mapped);
                std::memset(dstPtr, 0, static_cast<size_t>(totalIndexBytes));
                for (size_t i = 0; i < baked.size(); ++i) {
                    if (baked[i].valid && !baked[i].indexBytes.empty()) {
                        std::memcpy(dstPtr + primIndexOffsets[i], baked[i].indexBytes.data(),
                                    baked[i].indexBytes.size());
                    }
                }
            }

            TransientBuffer buildInputStaging;
            TransientBuffer scratchBuffer;
            std::vector<vk::MicromapBuildInfoEXT> buildInfos;
            if (!buildPlans.empty()) {
                buildInputStaging =
                    createHostTransient(totalUploadBytes, vk::BufferUsageFlagBits2::eMicromapBuildInputReadOnlyEXT,
                                        kMicromapAlignment, allocator.allocator, device, "OmmBuildInputStaging");
                auto* uploadBase = static_cast<uint8_t*>(buildInputStaging.mapped);

                if (totalScratchBytes > 0) {
                    scratchBuffer = createDeviceTransient(totalScratchBytes, vk::BufferUsageFlagBits2::eStorageBuffer,
                                                          scratchAlign, allocator.allocator, device, "OmmBuildScratch");
                }

                buildInfos.reserve(buildPlans.size());
                for (size_t planIdx = 0; planIdx < buildPlans.size(); ++planIdx) {
                    const MicromapBuildPlan& plan = buildPlans[planIdx];
                    const BakedPrimitive& bp = baked[plan.bakedIdx];
                    std::memcpy(uploadBase + plan.dataUploadOffset, bp.arrayData.data(), bp.arrayData.size());
                    std::memcpy(uploadBase + plan.descUploadOffset, bp.descArray.data(),
                                bp.descArray.size() * sizeof(vk::MicromapTriangleEXT));

                    vk::MicromapBuildInfoEXT info{
                        .type = vk::MicromapTypeEXT::eOpacityMicromap,
                        .flags = vk::BuildMicromapFlagBitsEXT::ePreferFastTrace,
                        .mode = vk::BuildMicromapModeEXT::eBuild,
                        .dstMicromap = *result.micromaps[planIdx],
                        .usageCountsCount = static_cast<uint32_t>(bp.usages.size()),
                        .pUsageCounts = bp.usages.data(),
                        .data = vk::DeviceOrHostAddressConstKHR{buildInputStaging.address + plan.dataUploadOffset},
                        .scratchData = vk::DeviceOrHostAddressKHR{plan.scratchSize > 0
                                                                      ? (scratchBuffer.address + plan.scratchOffset)
                                                                      : vk::DeviceAddress{0}},
                        .triangleArray =
                            vk::DeviceOrHostAddressConstKHR{buildInputStaging.address + plan.descUploadOffset},
                        .triangleArrayStride = sizeof(vk::MicromapTriangleEXT),
                    };
                    buildInfos.push_back(info);
                }
            }

            if (totalIndexBytes > 0 || !buildInfos.empty()) {
                const auto recordOmmCmds = [&](vk::raii::CommandBuffer& cmd)
                {
                    const auto beginLabelFn = device.vkdevice.getDispatcher()->vkCmdBeginDebugUtilsLabelEXT;
                    const auto endLabelFn = device.vkdevice.getDispatcher()->vkCmdEndDebugUtilsLabelEXT;
                    if (beginLabelFn != nullptr) {
                        cmd.beginDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{.pLabelName = "GPU_OmmBuild"});
                    }
                    if (totalIndexBytes > 0) {
                        const vk::DeviceMemoryCopyKHR copyRegion{
                            .srcRange = {.address = indexStaging.address, .size = totalIndexBytes},
                            .dstRange = {.address = result.indexBufferAddress, .size = totalIndexBytes},
                            .dstFlags = vk::AddressCommandFlagBitsKHR::eStorageBufferUsage,
                        };
                        cmd.copyMemoryKHR(vk::CopyDeviceMemoryInfoKHR{
                            .regionCount = 1u,
                            .pRegions = &copyRegion,
                        });
                    }
                    if (!buildInfos.empty()) {
                        cmd.buildMicromapsEXT(buildInfos);
                    }

                    // Make OMM index buffer & built VkMicromapEXT storage visible to subsequent AS builds
                    std::array<vk::MemoryBarrier2, 2> barriers{};
                    uint32_t barrierCount = 0;
                    if (totalIndexBytes > 0) {
                        barriers[barrierCount++] = vk::MemoryBarrier2{
                            .srcStageMask = vk::PipelineStageFlagBits2::eCopy,
                            .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                            .dstStageMask = vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR,
                            .dstAccessMask =
                                vk::AccessFlagBits2::eAccelerationStructureReadKHR | vk::AccessFlagBits2::eShaderRead,
                        };
                    }
                    if (!buildInfos.empty()) {
                        barriers[barrierCount++] = vk::MemoryBarrier2{
                            .srcStageMask = vk::PipelineStageFlagBits2::eMicromapBuildEXT,
                            .srcAccessMask = vk::AccessFlagBits2::eMicromapWriteEXT,
                            .dstStageMask = vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR,
                            .dstAccessMask = vk::AccessFlagBits2::eAccelerationStructureReadKHR,
                        };
                    }
                    if (barrierCount > 0) {
                        cmd.pipelineBarrier2(vk::DependencyInfo{
                            .memoryBarrierCount = barrierCount,
                            .pMemoryBarriers = barriers.data(),
                        });
                    }
                    if (endLabelFn != nullptr) {
                        cmd.endDebugUtilsLabelEXT();
                    }
                };

                if (uploadRing != nullptr) {
                    vk::raii::CommandBuffer& cmd = uploadRing->beginCommandBuffer();
                    recordOmmCmds(cmd);
                    uploadRing->waitTimeline(uploadRing->submitCommandBuffer(cmd));
                } else {
                    const bool useAsyncCompute =
                        device.hasDedicatedComputeQueue() && *frameSync->oneTimeComputeCommandBuffer != nullptr;
                    vk::raii::CommandBuffer& cmd = useAsyncCompute ? frameSync->oneTimeComputeCommandBuffer
                                                                   : frameSync->oneTimeGraphicsCommandBuffer;
                    const vk::raii::Queue& queue = useAsyncCompute ? device.computeQueue : device.graphicsQueue;
                    cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
                    recordOmmCmds(cmd);
                    submitAndWait(cmd, queue);
                }
            }
        }
        const auto gpuEnd = std::chrono::steady_clock::now();
        result.gpuBuildMs = std::chrono::duration<double, std::milli>(gpuEnd - gpuStart).count();

        // Format subdivision histogram summary (non-zero levels only)
        std::string histStr;
        for (size_t lvl = 0; lvl < result.subdivHistogram.size(); ++lvl) {
            if (result.subdivHistogram[lvl] > 0u) {
                if (!histStr.empty()) {
                    histStr += ' ';
                }
                histStr += std::format("L{}={}", lvl, result.subdivHistogram[lvl]);
            }
        }
        if (histStr.empty()) {
            histStr = "special-only";
        }

        logInfo(std::format("OMM '{}': {} alpha prims, {} tris, {} micromaps ({} unique OMMs) "
                            "subdiv=[{}] | storage {} + indices {} = {} | cpu {:.1f} ms, gpu {:.2f} ms",
                            modelName, result.alphaPrimitiveCount, result.totalAlphaTriangles,
                            result.bakedMicromapCount, result.totalUniqueOmms, histStr,
                            formatBytes(result.micromapStorageBytes), formatBytes(result.indexBufferBytes),
                            formatBytes(result.totalGpuBytes()), result.cpuBakeMs, result.gpuBuildMs),
                "OMM");

        return result;
    }
} // namespace

ModelOmmData buildModelOmmFromBaked(const Device& device, const VkAllocator& allocator, FrameSync& frameSync,
                                    std::string_view modelName, uint32_t primitiveCount,
                                    const BakedModelOmm& bakedModel)
{
    return buildModelOmmFromBakedImpl(device, allocator, &frameSync, nullptr, modelName, primitiveCount, bakedModel);
}

ModelOmmData buildModelOmmFromBaked(const Device& device, const VkAllocator& allocator, RebarUploadRing& uploadRing,
                                    std::string_view modelName, uint32_t primitiveCount,
                                    const BakedModelOmm& bakedModel)
{
    return buildModelOmmFromBakedImpl(device, allocator, nullptr, &uploadRing, modelName, primitiveCount, bakedModel);
}

ModelOmmData buildModelOmm(const Device& device, const VkAllocator& allocator, FrameSync& frameSync,
                           const ModelOmmInput& input)
{
    const BakedModelOmm baked = bakeModelOmmCpu(device, input);
    return buildModelOmmFromBaked(device, allocator, frameSync, input.modelName,
                                  static_cast<uint32_t>(input.modelPrimitives.size()), baked);
}

ModelOmmData buildModelOmmFromGDeflate(const Device& device, const VkAllocator& allocator, RebarUploadRing& uploadRing,
                                       std::string_view modelName, uint32_t primitiveCount,
                                       const BakedModelOmm& bakedMetadata,
                                       std::span<const GDeflateOmmBlobRef> compressedBlobs)
{
    ZoneScopedN("Omm::buildModelFromGDeflate");
    ModelOmmData result;
    result.allocator = allocator.allocator;
    result.primitives.resize(primitiveCount);
    result.cpuBakeMs = 0.0;

    const std::vector<BakedPrimitive>& baked = bakedMetadata.primitives;
    if (baked.empty() || primitiveCount == 0u || compressedBlobs.size() != baked.size()) {
        return result;
    }

    const auto gpuStart = std::chrono::steady_clock::now();
    const vk::DeviceSize scratchAlign = std::max<vk::DeviceSize>(
        kMicromapAlignment, device.capabilities.accelerationStructure.minAccelerationStructureScratchOffsetAlignment);

    struct MicromapBuildPlan
    {
        size_t bakedIdx = 0;
        vk::DeviceSize storageOffset = 0;
        vk::DeviceSize storageSize = 0;
        vk::DeviceSize scratchOffset = 0;
        vk::DeviceSize scratchSize = 0;
        vk::DeviceSize dataUploadOffset = 0;
        vk::DeviceSize descUploadOffset = 0;
    };

    std::vector<MicromapBuildPlan> buildPlans;
    std::vector<vk::DeviceSize> primIndexOffsets(baked.size(), 0);
    vk::DeviceSize totalStorageBytes = 0;
    vk::DeviceSize totalScratchBytes = 0;
    vk::DeviceSize totalUploadBytes = 0;
    vk::DeviceSize totalIndexBytes = 0;

    for (size_t i = 0; i < baked.size(); ++i) {
        const BakedPrimitive& bp = baked[i];
        const GDeflateOmmBlobRef& blob = compressedBlobs[i];
        if (!bp.valid || bp.primitiveIndex >= primitiveCount) {
            continue;
        }

        const uint32_t uniqueOmms = static_cast<uint32_t>(blob.descUncompressedSize / sizeof(vk::MicromapTriangleEXT));
        result.alphaPrimitiveCount += 1u;
        result.totalAlphaTriangles += bp.triangleCount;
        result.totalUniqueOmms += uniqueOmms;
        for (size_t s = 0; s < result.subdivHistogram.size(); ++s) {
            result.subdivHistogram[s] += bp.subdivHistogram[s];
        }

        totalIndexBytes = alignUpSize(totalIndexBytes, 4u);
        primIndexOffsets[i] = totalIndexBytes;
        totalIndexBytes += blob.indexUncompressedSize;

        if (uniqueOmms > 0u && blob.arrayDataUncompressedSize > 0u && !bp.usages.empty()) {
            const vk::MicromapBuildInfoEXT sizeQueryInfo{
                .type = vk::MicromapTypeEXT::eOpacityMicromap,
                .flags = vk::BuildMicromapFlagBitsEXT::ePreferFastTrace,
                .mode = vk::BuildMicromapModeEXT::eBuild,
                .usageCountsCount = static_cast<uint32_t>(bp.usages.size()),
                .pUsageCounts = bp.usages.data(),
            };
            const vk::MicromapBuildSizesInfoEXT sizes =
                device.vkdevice.getMicromapBuildSizesEXT(vk::AccelerationStructureBuildTypeKHR::eDevice, sizeQueryInfo);

            if (sizes.micromapSize > 0u) {
                MicromapBuildPlan plan{};
                plan.bakedIdx = i;
                totalStorageBytes = alignUpSize(totalStorageBytes, kMicromapAlignment);
                plan.storageOffset = totalStorageBytes;
                plan.storageSize = sizes.micromapSize;
                totalStorageBytes += sizes.micromapSize;

                if (sizes.buildScratchSize > 0u) {
                    totalScratchBytes = alignUpSize(totalScratchBytes, scratchAlign);
                    plan.scratchOffset = totalScratchBytes;
                    plan.scratchSize = sizes.buildScratchSize;
                    totalScratchBytes += sizes.buildScratchSize;
                }

                // VUID-vkCmdBuildMicromapsEXT-pInfos-07515: data and triangleArray BDAs must be 256-byte aligned
                totalUploadBytes = alignUpSize(totalUploadBytes, kMicromapAlignment);
                plan.dataUploadOffset = totalUploadBytes;
                totalUploadBytes += blob.arrayDataUncompressedSize;

                totalUploadBytes = alignUpSize(totalUploadBytes, kMicromapAlignment);
                plan.descUploadOffset = totalUploadBytes;
                totalUploadBytes += blob.descUncompressedSize;

                buildPlans.push_back(plan);
            }
        }
    }

    if (totalIndexBytes > 0u) {
        const vk::DeviceSize indexAllocBytes = alignUpSize(totalIndexBytes, 16u);
        createBuffer(indexAllocBytes,
                     vk::BufferUsageFlagBits2::eStorageBuffer |
                         vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR |
                         vk::BufferUsageFlagBits2::eShaderDeviceAddress | vk::BufferUsageFlagBits2::eTransferDst |
                         vk::BufferUsageFlagBits2::eMemoryDecompressionEXT,
                     vk::MemoryPropertyFlagBits::eDeviceLocal, result.indexBuffer, result.indexBufferMemory,
                     allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                     std::format("OmmIndexBuf_{}", modelName), 0, 16u);
        result.indexBufferAddress = device.vkdevice.getBufferAddress({.buffer = *result.indexBuffer});
        result.indexBufferBytes = indexAllocBytes;
        tracyResourceAlloc(static_cast<VkBuffer>(*result.indexBuffer), static_cast<size_t>(indexAllocBytes),
                           kOmmPoolTracyName);
    }

    if (totalStorageBytes > 0u && !buildPlans.empty()) {
        const vk::DeviceSize storageAllocBytes = alignUpSize(totalStorageBytes, kMicromapAlignment);
        createBuffer(storageAllocBytes,
                     vk::BufferUsageFlagBits2::eMicromapStorageEXT | vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                     vk::MemoryPropertyFlagBits::eDeviceLocal, result.micromapStorage, result.micromapStorageMemory,
                     allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                     std::format("OmmStorage_{}", modelName), 0, kMicromapAlignment);
        result.micromapStorageAddress = device.vkdevice.getBufferAddress({.buffer = *result.micromapStorage});
        result.micromapStorageBytes = storageAllocBytes;
        tracyResourceAlloc(static_cast<VkBuffer>(*result.micromapStorage), static_cast<size_t>(storageAllocBytes),
                           kOmmPoolTracyName);

        result.micromaps.reserve(buildPlans.size());
        for (size_t planIdx = 0; planIdx < buildPlans.size(); ++planIdx) {
            const MicromapBuildPlan& plan = buildPlans[planIdx];
            const vk::MicromapCreateInfoEXT createInfo{
                .buffer = *result.micromapStorage,
                .offset = plan.storageOffset,
                .size = plan.storageSize,
                .type = vk::MicromapTypeEXT::eOpacityMicromap,
            };
            result.micromaps.emplace_back(device.vkdevice, createInfo);
            setDebugName(device.vkdevice, result.micromaps.back(),
                         std::format("Omm_{}_prim{}", modelName, baked[plan.bakedIdx].primitiveIndex));
        }
        result.bakedMicromapCount = static_cast<uint32_t>(result.micromaps.size());
    }

    for (size_t i = 0; i < baked.size(); ++i) {
        const BakedPrimitive& bp = baked[i];
        const GDeflateOmmBlobRef& blob = compressedBlobs[i];
        if (!bp.valid || bp.primitiveIndex >= primitiveCount) {
            continue;
        }
        PrimitiveOmmData& dst = result.primitives[bp.primitiveIndex];
        dst.primitiveIndex = bp.primitiveIndex;
        dst.indexBufferAddress =
            blob.indexUncompressedSize > 0u ? (result.indexBufferAddress + primIndexOffsets[i]) : vk::DeviceAddress{0};
        dst.indexStride = bp.indexStride;
        dst.triangleCount = bp.triangleCount;
        dst.uniqueOmmCount = static_cast<uint32_t>(blob.descUncompressedSize / sizeof(vk::MicromapTriangleEXT));
        dst.specialTransparentCount = bp.specialTransparent;
        dst.specialOpaqueCount = bp.specialOpaque;
        dst.specialUnknownTransparentCount = bp.specialUnknownTransparent;
        dst.specialUnknownOpaqueCount = bp.specialUnknownOpaque;
        dst.format = bp.format;
        dst.clusterFirstTriangle = bp.clusterFirstTriangle;
    }
    for (size_t planIdx = 0; planIdx < buildPlans.size(); ++planIdx) {
        const MicromapBuildPlan& plan = buildPlans[planIdx];
        PrimitiveOmmData& dst = result.primitives[baked[plan.bakedIdx].primitiveIndex];
        dst.micromapIndex = static_cast<uint32_t>(planIdx);
        dst.micromapArrayAddress = result.micromapStorageAddress + plan.storageOffset;
        dst.micromapSize = plan.storageSize;
    }

    // Stream all OMM GDeflate pages directly into DeviceOnly VRAM via RebarUploadRing -> vkCmdDecompressMemoryEXT
    {
        ZoneScopedN("Omm::gpuDecompressAndBuild");
        TransientBuffer buildInputBuf;
        TransientBuffer scratchBuffer;
        std::vector<vk::MicromapBuildInfoEXT> buildInfos;

        if (!buildPlans.empty()) {
            buildInputBuf =
                createDeviceTransient(totalUploadBytes,
                                      vk::BufferUsageFlagBits2::eMicromapBuildInputReadOnlyEXT |
                                          vk::BufferUsageFlagBits2::eMemoryDecompressionEXT,
                                      kMicromapAlignment, allocator.allocator, device, "OmmBuildInputDevice");
            if (totalScratchBytes > 0u) {
                scratchBuffer = createDeviceTransient(totalScratchBytes, vk::BufferUsageFlagBits2::eStorageBuffer,
                                                      scratchAlign, allocator.allocator, device, "OmmBuildScratch");
            }
        }

        std::vector<GDeflatePageUpload> pageUploads;
        const auto appendBlobPages = [&](std::span<const std::span<const uint8_t>> pages,
                                         std::span<const uint32_t> uncompSizes, vk::DeviceAddress dstBase)
        {
            vk::DeviceSize offset = 0u;
            for (size_t p = 0; p < pages.size(); ++p) {
                pageUploads.push_back(GDeflatePageUpload{
                    .compressedBytes = pages[p],
                    .dstAddress = dstBase + offset,
                    .uncompressedSize = uncompSizes[p],
                });
                offset += uncompSizes[p];
            }
        };

        for (size_t i = 0; i < baked.size(); ++i) {
            if (baked[i].valid && baked[i].primitiveIndex < primitiveCount &&
                compressedBlobs[i].indexUncompressedSize > 0u) {
                appendBlobPages(compressedBlobs[i].indexPages, compressedBlobs[i].indexPageUncompressedSizes,
                                result.indexBufferAddress + primIndexOffsets[i]);
            }
        }

        buildInfos.reserve(buildPlans.size());
        for (size_t planIdx = 0; planIdx < buildPlans.size(); ++planIdx) {
            const MicromapBuildPlan& plan = buildPlans[planIdx];
            const BakedPrimitive& bp = baked[plan.bakedIdx];
            const GDeflateOmmBlobRef& blob = compressedBlobs[plan.bakedIdx];
            appendBlobPages(blob.arrayDataPages, blob.arrayDataPageUncompressedSizes,
                            buildInputBuf.address + plan.dataUploadOffset);
            appendBlobPages(blob.descPages, blob.descPageUncompressedSizes,
                            buildInputBuf.address + plan.descUploadOffset);

            buildInfos.push_back(vk::MicromapBuildInfoEXT{
                .type = vk::MicromapTypeEXT::eOpacityMicromap,
                .flags = vk::BuildMicromapFlagBitsEXT::ePreferFastTrace,
                .mode = vk::BuildMicromapModeEXT::eBuild,
                .dstMicromap = *result.micromaps[planIdx],
                .usageCountsCount = static_cast<uint32_t>(bp.usages.size()),
                .pUsageCounts = bp.usages.data(),
                .data = vk::DeviceOrHostAddressConstKHR{buildInputBuf.address + plan.dataUploadOffset},
                .scratchData =
                    vk::DeviceOrHostAddressKHR{plan.scratchSize > 0u ? (scratchBuffer.address + plan.scratchOffset)
                                                                     : vk::DeviceAddress{0}},
                .triangleArray = vk::DeviceOrHostAddressConstKHR{buildInputBuf.address + plan.descUploadOffset},
                .triangleArrayStride = sizeof(vk::MicromapTriangleEXT),
            });
        }

        if (!pageUploads.empty()) {
            (void)uploadRing.decompressPagesToDevice(pageUploads, true);
        }

        if (!buildInfos.empty()) {
            vk::raii::CommandBuffer& cmd = uploadRing.beginCommandBuffer();
            const auto beginLabelFn = device.vkdevice.getDispatcher()->vkCmdBeginDebugUtilsLabelEXT;
            const auto endLabelFn = device.vkdevice.getDispatcher()->vkCmdEndDebugUtilsLabelEXT;
            if (beginLabelFn != nullptr) {
                cmd.beginDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{.pLabelName = "GPU_OmmBuild"});
            }
            cmd.buildMicromapsEXT(buildInfos);
            const vk::MemoryBarrier2 postBarrier{
                .srcStageMask = vk::PipelineStageFlagBits2::eMicromapBuildEXT,
                .srcAccessMask = vk::AccessFlagBits2::eMicromapWriteEXT,
                .dstStageMask = vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR,
                .dstAccessMask = vk::AccessFlagBits2::eAccelerationStructureReadKHR | vk::AccessFlagBits2::eShaderRead,
            };
            cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &postBarrier});
            if (endLabelFn != nullptr) {
                cmd.endDebugUtilsLabelEXT();
            }
            const uint64_t done = uploadRing.submitCommandBuffer(cmd);
            uploadRing.waitTimeline(done);
        }
    }

    const auto gpuEnd = std::chrono::steady_clock::now();
    result.gpuBuildMs = std::chrono::duration<double, std::milli>(gpuEnd - gpuStart).count();

    std::string histStr;
    for (size_t lvl = 0; lvl < result.subdivHistogram.size(); ++lvl) {
        if (result.subdivHistogram[lvl] > 0u) {
            if (!histStr.empty()) {
                histStr += ' ';
            }
            histStr += std::format("L{}={}", lvl, result.subdivHistogram[lvl]);
        }
    }
    if (histStr.empty()) {
        histStr = "special-only";
    }

    logInfo(std::format("OMM (GPU GDeflate) '{}': {} alpha prims, {} tris, {} micromaps ({} unique OMMs) "
                        "subdiv=[{}] | storage {} + indices {} = {} | gpu {:.2f} ms",
                        modelName, result.alphaPrimitiveCount, result.totalAlphaTriangles, result.bakedMicromapCount,
                        result.totalUniqueOmms, histStr, formatBytes(result.micromapStorageBytes),
                        formatBytes(result.indexBufferBytes), formatBytes(result.totalGpuBytes()), result.gpuBuildMs),
            "OMM");
    return result;
}
