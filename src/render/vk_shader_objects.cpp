#include "vk_shader_objects.hpp"
#include "../util/debug.hpp"
#include "core/vk_aftermath.hpp"
#include "static_headers/logger.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#ifndef ENGINE_SHADER_DIR
    #define ENGINE_SHADER_DIR "./shaders"
#endif

std::vector<char> readShaderSpirv(const std::filesystem::path& relativePath)
{
    const std::string filename = (std::filesystem::path(ENGINE_SHADER_DIR) / relativePath).string();
    std::ifstream stream(filename, std::ios::ate | std::ios::binary);
    if (!stream.is_open()) {
        throw std::runtime_error("failed to open shader: " + filename);
    }
    std::vector<char> buffer(stream.tellg());
    stream.seekg(0, std::ios::beg);
    stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    aftermath::registerSpirvShader(buffer);
    return buffer;
}

std::vector<char> readPassSpirv(std::string_view file)
{
    return readShaderSpirv(std::filesystem::path("passes") / file);
}

bool isGpuAvResolvePerBinRequested()
{
    const char* text = std::getenv("ENGINE_GPUAV_RESOLVE_PER_BIN");
    return text != nullptr && *text != '\0' && std::string_view(text) != "0";
}

bool isDgcRequested()
{
    const char* text = std::getenv("ENGINE_DGC");
    if (text == nullptr || *text == '\0') {
        return false;
    }
    const std::string_view value(text);
    if (value != "0" && value != "1") {
        logError(std::format("ENGINE_DGC='{}' is unknown (0 or 1); DGC stays off", value), "ShaderObjects");
    }
    return value == "1";
}

ShaderObjects::ShaderObjects(const vk::raii::Device& device) : device(device)
{
    logInfo(isDgcEnabled ? "Command path: DGC (ENGINE_DGC=1)" : "Command path: plain indirect", "ShaderObjects");
    if (isResolvePerBin && isDgcEnabled) {
        logInfo("TEMPORARY GPU-AV resolve path (ENGINE_GPUAV_RESOLVE_PER_BIN, considerations C-E1-3): per-bin "
                "vkCmdDispatchIndirect, no DGC execution set; not the shipped path",
                "ShaderObjects");
    }
}

void ShaderObjects::init()
{
    createMeshShaders();
    createCullShaders();
    createHiZShaders();
    createFrameShaders();
    createResolveShaders();
    createRtShaders();
}

void ShaderObjects::createMeshShaders()
{
    visRaster = createMeshShaderPair({
        .meshFile = "mesh_raster.spv",
        .fragmentFile = "mesh_fragment.spv",
        .meshEntry = isDgcEnabled ? "meshMain" : "meshIndirectMain",
        .fragmentEntry = "fragMain",
        .debugName = "VisRaster",
    });
    visRasterAlpha = createMeshShaderPair({
        .meshFile = "mesh_raster.spv",
        .fragmentFile = "mesh_alpha_fragment.spv",
        .meshEntry = isDgcEnabled ? "meshAlphaMain" : "meshAlphaIndirectMain",
        .fragmentEntry = "alphaFragMain",
        .debugName = "VisRasterAlpha",
    });
    hizView = createMeshShaderPair({
        .meshFile = "hiz_view.spv",
        .fragmentFile = "hiz_view.spv",
        .meshEntry = "hizViewMesh",
        .fragmentEntry = "hizViewFrag",
        .debugName = "HiZView",
    });
    present = createMeshShaderPair({
        .meshFile = "present.spv",
        .fragmentFile = "present.spv",
        .meshEntry = "presentMesh",
        .fragmentEntry = "presentFrag",
        .debugName = "Present",
    });
}

void ShaderObjects::createCullShaders()
{
    cullShaders.cullInstances = createComputeShader("meshlet_cull.spv", "cullInstances", "CullInstances");
    cullShaders.cullMeshlets = createComputeShader("meshlet_cull.spv", "cullMeshlets", "CullMeshlets");
    cullShaders.cullRejectedMeshlets =
        createComputeShader("meshlet_cull.spv", "cullRejectedMeshlets", "CullRejectedMeshlets");
    cullShaders.buildMeshSequences = createComputeShader("meshlet_cull.spv", "buildMeshSequences", "BuildMeshSequences");
}

void ShaderObjects::createHiZShaders()
{
    hizShaders.build = createComputeShader("hiz_build.spv", "hizBuild", "HiZBuild");
}

void ShaderObjects::createFrameShaders()
{
    frameShaders.classify = createComputeShader("classify.spv", "classifyMain", "Classify");
    frameShaders.binArgs =
        createComputeShader("classify.spv", isResolvePerBin ? "binArgsPerBinMain" : "binArgsMain", "BinArgs");
    frameShaders.debugView = createComputeShader("debug_view.spv", "debugViewMain", "DebugView");
    frameShaders.lightWorld = createComputeShader("light_world.spv", "lightWorldMain", "LightWorld");
    frameShaders.dominantSelect =
        createComputeShader("light_dominant.spv", "updateFixturesMain", "DominantFixtureUpdate");
    frameShaders.dominantAssign =
        createComputeShader("light_dominant.spv", "assignCascadeDominantLightsMain", "DominantCascadeAssign");
    frameShaders.lightNeeAt = createComputeShader("light_nee_at.spv", "buildNeeAtMain", "LightNeeAtBuild");
    frameShaders.psr = createComputeShader("psr.spv", "psrMain", "Psr");
    frameShaders.guideFinalize = createComputeShader("guide_finalize.spv", "guideFinalizeMain", "GuideFinalize");
    frameShaders.lightPdfMips = createComputeShader("light_pdf_mips.spv", "lightPdfMipsMain", "LightPdfMips");
    frameShaders.rtxdiPresample = createComputeShader("rtxdi_presample.spv", "rtxdiPresampleMain", "RtxdiPresample");
    frameShaders.rtxdiPresampleRegir =
        createComputeShader("rtxdi_presample.spv", "rtxdiPresampleRegirMain", "RtxdiPresampleRegir");
    frameShaders.rtxdiStreamingRis = {.spirv = readPassSpirv("rtxdi_streaming_ris.spv"),
                                      .entry = "rtxdiStreamingRisMain",
                                      .debugName = "RtxdiStreamingRis",
                                      .variants = {}};
    frameShaders.rtxdiInitial = {.spirv = readPassSpirv("rtxdi_initial.spv"),
                                 .entry = "rtxdiInitialMain",
                                 .debugName = "RtxdiInitial",
                                 .variants = {}};
    frameShaders.rtxdiTemporal = {.spirv = readPassSpirv("rtxdi_temporal.spv"),
                                  .entry = "rtxdiTemporalMain",
                                  .debugName = "RtxdiTemporal",
                                  .variants = {}};
    frameShaders.rtxdiShade = {.spirv = readPassSpirv("rtxdi_shade.spv"),
                               .entry = "rtxdiShadeMain",
                               .debugName = "RtxdiShade",
                               .variants = {}};
    frameShaders.indirect = {.spirv = readPassSpirv("indirect.spv"),
                             .entry = "indirectMain",
                             .debugName = "Indirect",
                             .variants = {}};
    frameShaders.nrcUpdate = {.spirv = readPassSpirv("nrc_update.spv"),
                              .entry = "nrcUpdateMain",
                              .debugName = "NrcUpdate",
                              .variants = {}};
    frameShaders.nrcResolve = createComputeShader("nrc_resolve.spv", "nrcResolveMain", "NrcResolve");
    frameShaders.sharcUpdate = {.spirv = readPassSpirv("sharc_update.spv"),
                                .entry = "sharcUpdateMain",
                                .debugName = "SharcUpdate",
                                .variants = {}};
    frameShaders.sharcResolve = createComputeShader("sharc_resolve.spv", "sharcResolveMain", "SharcResolve");
    frameShaders.giTemporal = {.spirv = readPassSpirv("rtxdi_gi_temporal.spv"),
                               .entry = "rtxdiGiTemporalMain",
                               .debugName = "RtxdiGiTemporal",
                               .variants = {}};
    frameShaders.giShade = {.spirv = readPassSpirv("rtxdi_gi_shade.spv"),
                            .entry = "rtxdiGiShadeMain",
                            .debugName = "RtxdiGiShade",
                            .variants = {}};
    frameShaders.giDuplication =
        createComputeShader("rtxdi_gi_duplication.spv", "rtxdiGiDuplicationMain", "RtxdiGiDuplication");
    frameShaders.combine = {.spirv = readPassSpirv("combine.spv"),
                            .entry = "combineMain",
                            .debugName = "Combine",
                            .variants = {}};
    frameShaders.nrdPrepare = createComputeShader("nrd_prepare.spv", "nrdPrepareMain", "NrdPrepare");
    frameShaders.nrdComposite = createComputeShader("nrd_composite.spv", "nrdCompositeMain", "NrdComposite");
    frameShaders.glass = {.spirv = readPassSpirv("glass.spv"),
                          .entry = "glassMain",
                          .debugName = "Glass",
                          .variants = {}};
    frameShaders.exposureHistogram = createComputeShader("exposure.spv", "exposureHistogramMain", "ExposureHistogram");
    frameShaders.exposureAdapt = createComputeShader("exposure.spv", "exposureAdaptMain", "ExposureAdapt");
    frameShaders.post = createComputeShader("post.spv", "postMain", "Post");
    frameShaders.accumulate = createComputeShader("accumulate.spv", "accumulateMain", "Accumulate");
}

namespace
{
    [[nodiscard]] const vk::raii::ShaderEXT& getOrCreateSpecialized(
        const vk::raii::Device& device, const ShaderObjects::FrameShaders::SpecializedCache& cache, uint64_t key,
        std::string_view suffix, std::span<const vk::SpecializationMapEntry> mapEntries, const void* data,
        size_t dataSize)
    {
        if (const auto it = cache.variants.find(key); it != cache.variants.end()) {
            return it->second;
        }
        const vk::SpecializationInfo specialization{
            .mapEntryCount = static_cast<uint32_t>(mapEntries.size()),
            .pMapEntries = mapEntries.data(),
            .dataSize = dataSize,
            .pData = data,
        };
        const vk::ShaderCreateInfoEXT createInfo{
            .flags = vk::ShaderCreateFlagBitsEXT::eDescriptorHeap,
            .stage = vk::ShaderStageFlagBits::eCompute,
            .codeType = vk::ShaderCodeTypeEXT::eSpirv,
            .codeSize = cache.spirv.size(),
            .pCode = cache.spirv.data(),
            .pName = cache.entry,
            .pSpecializationInfo = &specialization,
        };
        vk::raii::ShaderEXT shader = device.createShaderEXT(createInfo);
        setDebugName(device, shader, std::format("ShaderObject_{}_{}_Compute", cache.debugName, suffix));
        return cache.variants.emplace(key, std::move(shader)).first->second;
    }

    [[nodiscard]] const vk::raii::ShaderEXT& getPathSpecialized(
        const vk::raii::Device& device, const ShaderObjects::FrameShaders::SpecializedCache& cache,
        bool hasGlassShadow, uint32_t samplingMode, bool isPathInfiniteExact, bool hasSpotLights)
    {
        struct PathSpecData
        {
            vk::Bool32 debugRays = kDebugRays ? vk::True : vk::False;
            vk::Bool32 glassShadow = vk::True;
            uint32_t samplingMode = 3u;
            uint32_t pathInfiniteExact = 2u;
            vk::Bool32 hasSpotLights = vk::True;
        };
        constexpr std::array<vk::SpecializationMapEntry, 5> kEntries = {{
            {.constantID = 1, .offset = offsetof(PathSpecData, debugRays), .size = sizeof(vk::Bool32)},
            {.constantID = 7, .offset = offsetof(PathSpecData, glassShadow), .size = sizeof(vk::Bool32)},
            {.constantID = 8, .offset = offsetof(PathSpecData, samplingMode), .size = sizeof(uint32_t)},
            {.constantID = 14, .offset = offsetof(PathSpecData, pathInfiniteExact), .size = sizeof(uint32_t)},
            {.constantID = 21, .offset = offsetof(PathSpecData, hasSpotLights), .size = sizeof(vk::Bool32)},
        }};
        const PathSpecData data{
            .debugRays = kDebugRays ? vk::True : vk::False,
            .glassShadow = hasGlassShadow ? vk::True : vk::False,
            .samplingMode = samplingMode,
            .pathInfiniteExact = isPathInfiniteExact ? 1u : 0u,
            .hasSpotLights = hasSpotLights ? vk::True : vk::False,
        };
        const uint64_t key = (hasGlassShadow ? 1ull : 0ull) | ((static_cast<uint64_t>(samplingMode) & 0x3ull) << 1) |
            (isPathInfiniteExact ? 1ull << 3 : 0ull) | (hasSpotLights ? 1ull << 4 : 0ull);
        return getOrCreateSpecialized(device, cache, key,
                                      std::format("G{}_M{}_I{}_Sp{}", hasGlassShadow ? 1 : 0, samplingMode,
                                                  isPathInfiniteExact ? 1 : 0, hasSpotLights ? 1 : 0),
                                      kEntries, &data, sizeof(data));
    }
} // namespace

const vk::raii::ShaderEXT& ShaderObjects::getCombineShader(bool isDirectEnabled, bool isIndirectEnabled,
                                                           bool hasSoftClamp, bool isCheckerboardIndirect,
                                                           bool hasAccumulation) const
{
    struct CombineSpecData
    {
        vk::Bool32 isCheckerboard = vk::False;
        uint32_t directSpec = 2u;
        uint32_t indirectSpec = 2u;
        vk::Bool32 hasSoftClamp = vk::False;
        uint32_t accumSpec = 2u;
    };
    constexpr std::array<vk::SpecializationMapEntry, 5> kEntries = {{
        {.constantID = 36, .offset = offsetof(CombineSpecData, isCheckerboard), .size = sizeof(vk::Bool32)},
        {.constantID = 37, .offset = offsetof(CombineSpecData, directSpec), .size = sizeof(uint32_t)},
        {.constantID = 38, .offset = offsetof(CombineSpecData, indirectSpec), .size = sizeof(uint32_t)},
        {.constantID = 39, .offset = offsetof(CombineSpecData, hasSoftClamp), .size = sizeof(vk::Bool32)},
        {.constantID = 40, .offset = offsetof(CombineSpecData, accumSpec), .size = sizeof(uint32_t)},
    }};
    const CombineSpecData data{
        .isCheckerboard = isCheckerboardIndirect ? vk::True : vk::False,
        .directSpec = isDirectEnabled ? 1u : 0u,
        .indirectSpec = isIndirectEnabled ? 1u : 0u,
        .hasSoftClamp = hasSoftClamp ? vk::True : vk::False,
        .accumSpec = hasAccumulation ? 1u : 0u,
    };
    const uint64_t key = (isDirectEnabled ? 1ull : 0ull) | (isIndirectEnabled ? 1ull << 1 : 0ull) |
        (hasSoftClamp ? 1ull << 2 : 0ull) | (isCheckerboardIndirect ? 1ull << 3 : 0ull) |
        (hasAccumulation ? 1ull << 4 : 0ull);
    return getOrCreateSpecialized(device, frameShaders.combine, key,
                                  std::format("D{}_I{}_Sc{}_Cb{}_Ac{}", isDirectEnabled ? 1 : 0,
                                              isIndirectEnabled ? 1 : 0, hasSoftClamp ? 1 : 0,
                                              isCheckerboardIndirect ? 1 : 0, hasAccumulation ? 1 : 0),
                                  kEntries, &data, sizeof(data));
}

const vk::raii::ShaderEXT& ShaderObjects::getIndirectShader(
    FrameShaders::IndirectVariant variant, bool hasGlassShadow, uint32_t samplingMode, bool isPathInfiniteExact,
    bool hasSpotLights, bool useStbn, uint32_t indirectSplitMode, bool isMultiBounce, bool isPathRoughnessReg,
    uint32_t sharcOptions, bool hasSecondaryDominant, bool hasNeeAt, bool isSecondaryDiffuseOnly,
    uint32_t emissiveTailMode, bool isEarlyCacheDiffuse, bool isFastSecondaryHit, bool isCheckerboardIndirect) const
{
    struct IndirectSpecData
    {
        vk::Bool32 debugRays = kDebugRays ? vk::True : vk::False;
        uint32_t cacheMode = 3u;
        uint32_t indirectMode = 2u;
        vk::Bool32 sharcMultiBounce = vk::True;
        vk::Bool32 reference = vk::True;
        vk::Bool32 secondaryResampling = vk::True;
        vk::Bool32 glassShadow = vk::True;
        uint32_t samplingMode = 3u;
        uint32_t pathInfiniteExact = 2u;
        vk::Bool32 hasSpotLights = vk::True;
        vk::Bool32 gameStbn = vk::False;
        vk::Bool32 gameDominantLights = vk::False;
        uint32_t gameIndirectSplit = 0u;
        vk::Bool32 gameMultiBounce = vk::False;
        vk::Bool32 gamePathRoughnessReg = vk::False;
        uint32_t gameSharcOptions = 0u;
        vk::Bool32 gameNeeAt = vk::False;
        vk::Bool32 gameSecondaryDominant = vk::False;
        vk::Bool32 gameSecondaryDiffuseOnly = vk::False;
        uint32_t gameEmissiveTailMode = 0u;
        vk::Bool32 gameEarlyCacheDiffuse = vk::False;
        vk::Bool32 gameFastSecondaryHit = vk::False;
        vk::Bool32 gameIndirectCheckerboard = vk::False;
    };
    constexpr std::array<vk::SpecializationMapEntry, 23> kEntries = {{
        {.constantID = 1, .offset = offsetof(IndirectSpecData, debugRays), .size = sizeof(vk::Bool32)},
        {.constantID = 2, .offset = offsetof(IndirectSpecData, cacheMode), .size = sizeof(uint32_t)},
        {.constantID = 3, .offset = offsetof(IndirectSpecData, indirectMode), .size = sizeof(uint32_t)},
        {.constantID = 4, .offset = offsetof(IndirectSpecData, sharcMultiBounce), .size = sizeof(vk::Bool32)},
        {.constantID = 5, .offset = offsetof(IndirectSpecData, reference), .size = sizeof(vk::Bool32)},
        {.constantID = 6, .offset = offsetof(IndirectSpecData, secondaryResampling), .size = sizeof(vk::Bool32)},
        {.constantID = 7, .offset = offsetof(IndirectSpecData, glassShadow), .size = sizeof(vk::Bool32)},
        {.constantID = 8, .offset = offsetof(IndirectSpecData, samplingMode), .size = sizeof(uint32_t)},
        {.constantID = 14, .offset = offsetof(IndirectSpecData, pathInfiniteExact), .size = sizeof(uint32_t)},
        {.constantID = 21, .offset = offsetof(IndirectSpecData, hasSpotLights), .size = sizeof(vk::Bool32)},
        {.constantID = 22, .offset = offsetof(IndirectSpecData, gameStbn), .size = sizeof(vk::Bool32)},
        {.constantID = 24, .offset = offsetof(IndirectSpecData, gameDominantLights), .size = sizeof(vk::Bool32)},
        {.constantID = 25, .offset = offsetof(IndirectSpecData, gameIndirectSplit), .size = sizeof(uint32_t)},
        {.constantID = 26, .offset = offsetof(IndirectSpecData, gameMultiBounce), .size = sizeof(vk::Bool32)},
        {.constantID = 27, .offset = offsetof(IndirectSpecData, gamePathRoughnessReg), .size = sizeof(vk::Bool32)},
        {.constantID = 28, .offset = offsetof(IndirectSpecData, gameSharcOptions), .size = sizeof(uint32_t)},
        {.constantID = 29, .offset = offsetof(IndirectSpecData, gameNeeAt), .size = sizeof(vk::Bool32)},
        {.constantID = 30, .offset = offsetof(IndirectSpecData, gameSecondaryDominant), .size = sizeof(vk::Bool32)},
        {.constantID = 31, .offset = offsetof(IndirectSpecData, gameSecondaryDiffuseOnly), .size = sizeof(vk::Bool32)},
        {.constantID = 32, .offset = offsetof(IndirectSpecData, gameEmissiveTailMode), .size = sizeof(uint32_t)},
        {.constantID = 33, .offset = offsetof(IndirectSpecData, gameEarlyCacheDiffuse), .size = sizeof(vk::Bool32)},
        {.constantID = 34, .offset = offsetof(IndirectSpecData, gameFastSecondaryHit), .size = sizeof(vk::Bool32)},
        {.constantID = 36, .offset = offsetof(IndirectSpecData, gameIndirectCheckerboard), .size = sizeof(vk::Bool32)},
    }};
    struct VariantSpec
    {
        const char* name;
        uint32_t cacheMode;
        uint32_t indirectMode;
        bool sharcMulti;
        bool reference;
        bool secondaryResamp;
    };
    constexpr std::array<VariantSpec, FrameShaders::kIndirectVariantCount> kVariants = {{
        {"RawPtOff", 0u, 1u, false, false, false},
        {"RawPtNrc", 1u, 1u, false, false, false},
        {"RawPtSharcQ1", 2u, 1u, false, false, false},
        {"RawPtSharcQ2", 2u, 1u, true, false, false},
        {"RestirGiOff", 0u, 0u, false, false, false},
        {"RestirGiNrc", 1u, 0u, false, false, false},
        {"RestirGiSharc", 2u, 0u, true, false, false},
        {"General", 3u, 2u, true, true, true},
    }};
    const uint32_t idx = std::to_underlying(variant);
    const VariantSpec& spec = kVariants[idx];
    const IndirectSpecData data{
        .debugRays = kDebugRays ? vk::True : vk::False,
        .cacheMode = spec.cacheMode,
        .indirectMode = spec.indirectMode,
        .sharcMultiBounce = spec.sharcMulti ? vk::True : vk::False,
        .reference = spec.reference ? vk::True : vk::False,
        .secondaryResampling = spec.secondaryResamp ? vk::True : vk::False,
        .glassShadow = hasGlassShadow ? vk::True : vk::False,
        .samplingMode = samplingMode,
        .pathInfiniteExact = isPathInfiniteExact ? 1u : 0u,
        .hasSpotLights = hasSpotLights ? vk::True : vk::False,
        .gameStbn = useStbn ? vk::True : vk::False,
        .gameDominantLights = hasSecondaryDominant ? vk::True : vk::False,
        .gameIndirectSplit = indirectSplitMode,
        .gameMultiBounce = isMultiBounce ? vk::True : vk::False,
        .gamePathRoughnessReg = isPathRoughnessReg ? vk::True : vk::False,
        .gameSharcOptions = sharcOptions,
        .gameNeeAt = hasNeeAt ? vk::True : vk::False,
        .gameSecondaryDominant = hasSecondaryDominant ? vk::True : vk::False,
        .gameSecondaryDiffuseOnly = isSecondaryDiffuseOnly ? vk::True : vk::False,
        .gameEmissiveTailMode = emissiveTailMode,
        .gameEarlyCacheDiffuse = isEarlyCacheDiffuse ? vk::True : vk::False,
        .gameFastSecondaryHit = isFastSecondaryHit ? vk::True : vk::False,
        .gameIndirectCheckerboard = isCheckerboardIndirect ? vk::True : vk::False,
    };
    const uint64_t key = static_cast<uint64_t>(idx) | (hasGlassShadow ? 1ull << 8 : 0ull) |
        ((static_cast<uint64_t>(samplingMode) & 0x3ull) << 9) | (isPathInfiniteExact ? 1ull << 11 : 0ull) |
        (hasSpotLights ? 1ull << 12 : 0ull) | (useStbn ? 1ull << 13 : 0ull) |
        ((static_cast<uint64_t>(indirectSplitMode) & 0x3ull) << 14) | (isMultiBounce ? 1ull << 16 : 0ull) |
        (isPathRoughnessReg ? 1ull << 17 : 0ull) | ((static_cast<uint64_t>(sharcOptions) & 0x3ull) << 18) |
        (hasSecondaryDominant ? 1ull << 20 : 0ull) | (hasNeeAt ? 1ull << 21 : 0ull) |
        (isSecondaryDiffuseOnly ? 1ull << 22 : 0ull) | ((static_cast<uint64_t>(emissiveTailMode) & 0x3ull) << 23) |
        (isEarlyCacheDiffuse ? 1ull << 25 : 0ull) | (isFastSecondaryHit ? 1ull << 26 : 0ull) |
        (isCheckerboardIndirect ? 1ull << 27 : 0ull);
    return getOrCreateSpecialized(
        device, frameShaders.indirect, key,
        std::format("{}_G{}_M{}_I{}_Sp{}_Bn{}_Sl{}_Mb{}_Rr{}_So{}_Sd{}_Na{}_Do{}_Et{}_Ec{}_Fh{}_Cb{}", spec.name,
                    hasGlassShadow ? 1 : 0, samplingMode, isPathInfiniteExact ? 1 : 0, hasSpotLights ? 1 : 0,
                    useStbn ? 1 : 0, indirectSplitMode, isMultiBounce ? 1 : 0, isPathRoughnessReg ? 1 : 0,
                    sharcOptions, hasSecondaryDominant ? 1 : 0, hasNeeAt ? 1 : 0, isSecondaryDiffuseOnly ? 1 : 0,
                    emissiveTailMode, isEarlyCacheDiffuse ? 1 : 0, isFastSecondaryHit ? 1 : 0,
                    isCheckerboardIndirect ? 1 : 0),
        kEntries, &data, sizeof(data));
}

const vk::raii::ShaderEXT& ShaderObjects::getNrcUpdateShader(bool hasGlassShadow, uint32_t samplingMode,
                                                             bool isPathInfiniteExact, bool hasSpotLights) const
{
    return getPathSpecialized(device, frameShaders.nrcUpdate, hasGlassShadow, samplingMode, isPathInfiniteExact,
                              hasSpotLights);
}

const vk::raii::ShaderEXT& ShaderObjects::getSharcUpdateShader(
    bool hasGlassShadow, uint32_t samplingMode, bool isPathInfiniteExact, bool hasSpotLights, uint32_t sharcOptions,
    bool hasDominantLights, bool hasNeeAt, bool isSecondaryDiffuseOnly, uint32_t emissiveTailMode,
    bool isFastSecondaryHit) const
{
    struct SharcUpdateSpecData
    {
        vk::Bool32 debugRays = kDebugRays ? vk::True : vk::False;
        vk::Bool32 glassShadow = vk::True;
        uint32_t samplingMode = 3u;
        uint32_t pathInfiniteExact = 2u;
        vk::Bool32 hasSpotLights = vk::True;
        vk::Bool32 gameDominantLights = vk::False;
        uint32_t gameSharcOptions = 0u;
        vk::Bool32 gameNeeAt = vk::False;
        vk::Bool32 gameSecondaryDominant = vk::False;
        vk::Bool32 gameSecondaryDiffuseOnly = vk::False;
        uint32_t gameEmissiveTailMode = 0u;
        vk::Bool32 gameFastSecondaryHit = vk::False;
    };
    constexpr std::array<vk::SpecializationMapEntry, 12> kEntries = {{
        {.constantID = 1, .offset = offsetof(SharcUpdateSpecData, debugRays), .size = sizeof(vk::Bool32)},
        {.constantID = 7, .offset = offsetof(SharcUpdateSpecData, glassShadow), .size = sizeof(vk::Bool32)},
        {.constantID = 8, .offset = offsetof(SharcUpdateSpecData, samplingMode), .size = sizeof(uint32_t)},
        {.constantID = 14, .offset = offsetof(SharcUpdateSpecData, pathInfiniteExact), .size = sizeof(uint32_t)},
        {.constantID = 21, .offset = offsetof(SharcUpdateSpecData, hasSpotLights), .size = sizeof(vk::Bool32)},
        {.constantID = 24, .offset = offsetof(SharcUpdateSpecData, gameDominantLights), .size = sizeof(vk::Bool32)},
        {.constantID = 28, .offset = offsetof(SharcUpdateSpecData, gameSharcOptions), .size = sizeof(uint32_t)},
        {.constantID = 29, .offset = offsetof(SharcUpdateSpecData, gameNeeAt), .size = sizeof(vk::Bool32)},
        {.constantID = 30, .offset = offsetof(SharcUpdateSpecData, gameSecondaryDominant), .size = sizeof(vk::Bool32)},
        {.constantID = 31, .offset = offsetof(SharcUpdateSpecData, gameSecondaryDiffuseOnly), .size = sizeof(vk::Bool32)},
        {.constantID = 32, .offset = offsetof(SharcUpdateSpecData, gameEmissiveTailMode), .size = sizeof(uint32_t)},
        {.constantID = 34, .offset = offsetof(SharcUpdateSpecData, gameFastSecondaryHit), .size = sizeof(vk::Bool32)},
    }};
    const SharcUpdateSpecData data{
        .debugRays = kDebugRays ? vk::True : vk::False,
        .glassShadow = hasGlassShadow ? vk::True : vk::False,
        .samplingMode = samplingMode,
        .pathInfiniteExact = isPathInfiniteExact ? 1u : 0u,
        .hasSpotLights = hasSpotLights ? vk::True : vk::False,
        .gameDominantLights = hasDominantLights ? vk::True : vk::False,
        .gameSharcOptions = sharcOptions,
        .gameNeeAt = hasNeeAt ? vk::True : vk::False,
        .gameSecondaryDominant = hasDominantLights ? vk::True : vk::False,
        .gameSecondaryDiffuseOnly = isSecondaryDiffuseOnly ? vk::True : vk::False,
        .gameEmissiveTailMode = emissiveTailMode,
        .gameFastSecondaryHit = isFastSecondaryHit ? vk::True : vk::False,
    };
    const uint64_t key = (hasGlassShadow ? 1ull : 0ull) | ((static_cast<uint64_t>(samplingMode) & 0x3ull) << 1) |
        (isPathInfiniteExact ? 1ull << 3 : 0ull) | (hasSpotLights ? 1ull << 4 : 0ull) |
        ((static_cast<uint64_t>(sharcOptions) & 0x3ull) << 5) | (hasDominantLights ? 1ull << 7 : 0ull) |
        (hasNeeAt ? 1ull << 8 : 0ull) | (isSecondaryDiffuseOnly ? 1ull << 9 : 0ull) |
        ((static_cast<uint64_t>(emissiveTailMode) & 0x3ull) << 10) | (isFastSecondaryHit ? 1ull << 12 : 0ull);
    return getOrCreateSpecialized(device, frameShaders.sharcUpdate, key,
                                  std::format("G{}_M{}_I{}_Sp{}_So{}_Dom{}_Na{}_Do{}_Et{}_Fh{}",
                                              hasGlassShadow ? 1 : 0, samplingMode, isPathInfiniteExact ? 1 : 0,
                                              hasSpotLights ? 1 : 0, sharcOptions, hasDominantLights ? 1 : 0,
                                              hasNeeAt ? 1 : 0, isSecondaryDiffuseOnly ? 1 : 0, emissiveTailMode,
                                              isFastSecondaryHit ? 1 : 0),
                                  kEntries, &data, sizeof(data));
}

const vk::raii::ShaderEXT& ShaderObjects::getGiTemporalShader(uint32_t biasCorrectionMode, bool hasBoilingFilter,
                                                              bool hasDuplicationMap) const
{
    struct GiTemporalSpecData
    {
        vk::Bool32 debugRays = kDebugRays ? vk::True : vk::False;
        uint32_t biasMode = 4u;
        uint32_t boilingFilter = 2u;
        uint32_t duplication = 2u;
    };
    constexpr std::array<vk::SpecializationMapEntry, 4> kEntries = {{
        {.constantID = 1, .offset = offsetof(GiTemporalSpecData, debugRays), .size = sizeof(vk::Bool32)},
        {.constantID = 11, .offset = offsetof(GiTemporalSpecData, biasMode), .size = sizeof(uint32_t)},
        {.constantID = 12, .offset = offsetof(GiTemporalSpecData, boilingFilter), .size = sizeof(uint32_t)},
        {.constantID = 17, .offset = offsetof(GiTemporalSpecData, duplication), .size = sizeof(uint32_t)},
    }};
    const GiTemporalSpecData data{
        .debugRays = kDebugRays ? vk::True : vk::False,
        .biasMode = biasCorrectionMode,
        .boilingFilter = hasBoilingFilter ? 1u : 0u,
        .duplication = hasDuplicationMap ? 1u : 0u,
    };
    const uint64_t key = (static_cast<uint64_t>(biasCorrectionMode) & 0x3ull) | (hasBoilingFilter ? 1ull << 2 : 0ull) |
        (hasDuplicationMap ? 1ull << 3 : 0ull);
    return getOrCreateSpecialized(device, frameShaders.giTemporal, key,
                                  std::format("Bias{}_Boil{}_Dup{}", biasCorrectionMode, hasBoilingFilter ? 1 : 0,
                                              hasDuplicationMap ? 1 : 0),
                                  kEntries, &data, sizeof(data));
}

const vk::raii::ShaderEXT& ShaderObjects::getGiShadeShader(bool hasGlassShadow, bool isReuseEnabled,
                                                           uint32_t spatialBiasMode, uint32_t decorrelationSpec,
                                                           bool hasDuplicationMap, bool isFinalVisEnabled,
                                                           bool isFinalMisEnabled) const
{
    struct GiShadeSpecData
    {
        vk::Bool32 debugRays = kDebugRays ? vk::True : vk::False;
        vk::Bool32 glassShadow = vk::True;
        uint32_t reuseEnabled = 2u;
        uint32_t spatialBias = 4u;
        uint32_t duplication = 2u;
        uint32_t decorrelation = 3u;
        uint32_t finalVis = 2u;
        uint32_t finalMis = 2u;
    };
    constexpr std::array<vk::SpecializationMapEntry, 8> kEntries = {{
        {.constantID = 1, .offset = offsetof(GiShadeSpecData, debugRays), .size = sizeof(vk::Bool32)},
        {.constantID = 7, .offset = offsetof(GiShadeSpecData, glassShadow), .size = sizeof(vk::Bool32)},
        {.constantID = 13, .offset = offsetof(GiShadeSpecData, reuseEnabled), .size = sizeof(uint32_t)},
        {.constantID = 15, .offset = offsetof(GiShadeSpecData, spatialBias), .size = sizeof(uint32_t)},
        {.constantID = 17, .offset = offsetof(GiShadeSpecData, duplication), .size = sizeof(uint32_t)},
        {.constantID = 18, .offset = offsetof(GiShadeSpecData, decorrelation), .size = sizeof(uint32_t)},
        {.constantID = 19, .offset = offsetof(GiShadeSpecData, finalVis), .size = sizeof(uint32_t)},
        {.constantID = 20, .offset = offsetof(GiShadeSpecData, finalMis), .size = sizeof(uint32_t)},
    }};
    const GiShadeSpecData data{
        .debugRays = kDebugRays ? vk::True : vk::False,
        .glassShadow = hasGlassShadow ? vk::True : vk::False,
        .reuseEnabled = isReuseEnabled ? 1u : 0u,
        .spatialBias = spatialBiasMode,
        .duplication = hasDuplicationMap ? 1u : 0u,
        .decorrelation = decorrelationSpec,
        .finalVis = isFinalVisEnabled ? 1u : 0u,
        .finalMis = isFinalMisEnabled ? 1u : 0u,
    };
    const uint64_t key = (hasGlassShadow ? 1ull : 0ull) | (isReuseEnabled ? 1ull << 1 : 0ull) |
        ((static_cast<uint64_t>(spatialBiasMode) & 0x3ull) << 2) |
        ((static_cast<uint64_t>(decorrelationSpec) & 0x3ull) << 4) | (hasDuplicationMap ? 1ull << 6 : 0ull) |
        (isFinalVisEnabled ? 1ull << 7 : 0ull) | (isFinalMisEnabled ? 1ull << 8 : 0ull);
    return getOrCreateSpecialized(device, frameShaders.giShade, key,
                                  std::format("G{}_R{}_B{}_D{}_Dup{}_V{}_M{}", hasGlassShadow ? 1 : 0,
                                              isReuseEnabled ? 1 : 0, spatialBiasMode, decorrelationSpec,
                                              hasDuplicationMap ? 1 : 0, isFinalVisEnabled ? 1 : 0,
                                              isFinalMisEnabled ? 1 : 0),
                                  kEntries, &data, sizeof(data));
}

const vk::raii::ShaderEXT& ShaderObjects::getGlassShader(bool hasGlassShadow, bool isSecondaryResampling,
                                                         uint32_t samplingMode, bool isPathInfiniteExact,
                                                         bool hasSpotLights, bool useStbn, bool hasDominantLights,
                                                         bool hasSecondaryDominant, bool hasNeeAt,
                                                         uint32_t emissiveTailMode, uint32_t glassMode) const
{
    struct GlassPassSpecData
    {
        vk::Bool32 debugRays = kDebugRays ? vk::True : vk::False;
        vk::Bool32 secondaryResampling = vk::True;
        vk::Bool32 glassShadow = vk::True;
        uint32_t samplingMode = 3u;
        uint32_t pathInfiniteExact = 2u;
        vk::Bool32 hasSpotLights = vk::True;
        vk::Bool32 gameStbn = vk::False;
        vk::Bool32 gameDominantLights = vk::False;
        vk::Bool32 gameNeeAt = vk::False;
        vk::Bool32 gameSecondaryDominant = vk::False;
        uint32_t gameEmissiveTailMode = 0u;
        uint32_t gameGlassMode = 0u;
    };
    constexpr std::array<vk::SpecializationMapEntry, 12> kEntries = {{
        {.constantID = 1, .offset = offsetof(GlassPassSpecData, debugRays), .size = sizeof(vk::Bool32)},
        {.constantID = 6, .offset = offsetof(GlassPassSpecData, secondaryResampling), .size = sizeof(vk::Bool32)},
        {.constantID = 7, .offset = offsetof(GlassPassSpecData, glassShadow), .size = sizeof(vk::Bool32)},
        {.constantID = 8, .offset = offsetof(GlassPassSpecData, samplingMode), .size = sizeof(uint32_t)},
        {.constantID = 14, .offset = offsetof(GlassPassSpecData, pathInfiniteExact), .size = sizeof(uint32_t)},
        {.constantID = 21, .offset = offsetof(GlassPassSpecData, hasSpotLights), .size = sizeof(vk::Bool32)},
        {.constantID = 22, .offset = offsetof(GlassPassSpecData, gameStbn), .size = sizeof(vk::Bool32)},
        {.constantID = 24, .offset = offsetof(GlassPassSpecData, gameDominantLights), .size = sizeof(vk::Bool32)},
        {.constantID = 29, .offset = offsetof(GlassPassSpecData, gameNeeAt), .size = sizeof(vk::Bool32)},
        {.constantID = 30, .offset = offsetof(GlassPassSpecData, gameSecondaryDominant), .size = sizeof(vk::Bool32)},
        {.constantID = 32, .offset = offsetof(GlassPassSpecData, gameEmissiveTailMode), .size = sizeof(uint32_t)},
        {.constantID = 35, .offset = offsetof(GlassPassSpecData, gameGlassMode), .size = sizeof(uint32_t)},
    }};
    const GlassPassSpecData data{
        .debugRays = kDebugRays ? vk::True : vk::False,
        .secondaryResampling = isSecondaryResampling ? vk::True : vk::False,
        .glassShadow = hasGlassShadow ? vk::True : vk::False,
        .samplingMode = samplingMode,
        .pathInfiniteExact = isPathInfiniteExact ? 1u : 0u,
        .hasSpotLights = hasSpotLights ? vk::True : vk::False,
        .gameStbn = useStbn ? vk::True : vk::False,
        .gameDominantLights = hasDominantLights ? vk::True : vk::False,
        .gameNeeAt = hasNeeAt ? vk::True : vk::False,
        .gameSecondaryDominant = hasSecondaryDominant ? vk::True : vk::False,
        .gameEmissiveTailMode = emissiveTailMode,
        .gameGlassMode = glassMode,
    };
    const uint64_t key = (hasGlassShadow ? 1ull : 0ull) | (isSecondaryResampling ? 1ull << 1 : 0ull) |
        ((static_cast<uint64_t>(samplingMode) & 0x3ull) << 2) | (isPathInfiniteExact ? 1ull << 4 : 0ull) |
        (hasSpotLights ? 1ull << 5 : 0ull) | (useStbn ? 1ull << 6 : 0ull) | (hasDominantLights ? 1ull << 7 : 0ull) |
        (hasSecondaryDominant ? 1ull << 8 : 0ull) | (hasNeeAt ? 1ull << 9 : 0ull) |
        ((static_cast<uint64_t>(emissiveTailMode) & 0x3ull) << 10) | ((static_cast<uint64_t>(glassMode) & 0x3ull) << 12);
    return getOrCreateSpecialized(device, frameShaders.glass, key,
                                  std::format("G{}_Sec{}_M{}_I{}_Sp{}_Bn{}_Dom{}_Sdom{}_Na{}_Et{}_Gm{}",
                                              hasGlassShadow ? 1 : 0, isSecondaryResampling ? 1 : 0, samplingMode,
                                              isPathInfiniteExact ? 1 : 0, hasSpotLights ? 1 : 0, useStbn ? 1 : 0,
                                              hasDominantLights ? 1 : 0, hasSecondaryDominant ? 1 : 0, hasNeeAt ? 1 : 0,
                                              emissiveTailMode, glassMode),
                                  kEntries, &data, sizeof(data));
}

const vk::raii::ShaderEXT& ShaderObjects::getRtxdiStreamingRisShader(uint32_t samplingMode, bool hasBrdfSamples,
                                                                     bool isInfiniteExact, bool hasGlassShadow,
                                                                     bool hasSpotLights, bool useStbn,
                                                                     bool hasDominantLights, bool hasNeeAt,
                                                                     uint32_t emissiveTailMode) const
{
    struct StreamingRisSpecData
    {
        vk::Bool32 debugRays = kDebugRays ? vk::True : vk::False;
        vk::Bool32 glassShadow = vk::True;
        uint32_t samplingMode = 3u;
        vk::Bool32 brdfSamples = vk::True;
        uint32_t infiniteExact = 2u;
        vk::Bool32 hasSpotLights = vk::True;
        vk::Bool32 gameStbn = vk::False;
        vk::Bool32 gameDominantLights = vk::False;
        vk::Bool32 gameNeeAt = vk::False;
        uint32_t gameEmissiveTailMode = 0u;
    };
    constexpr std::array<vk::SpecializationMapEntry, 10> kEntries = {{
        {.constantID = 1, .offset = offsetof(StreamingRisSpecData, debugRays), .size = sizeof(vk::Bool32)},
        {.constantID = 7, .offset = offsetof(StreamingRisSpecData, glassShadow), .size = sizeof(vk::Bool32)},
        {.constantID = 8, .offset = offsetof(StreamingRisSpecData, samplingMode), .size = sizeof(uint32_t)},
        {.constantID = 9, .offset = offsetof(StreamingRisSpecData, brdfSamples), .size = sizeof(vk::Bool32)},
        {.constantID = 10, .offset = offsetof(StreamingRisSpecData, infiniteExact), .size = sizeof(uint32_t)},
        {.constantID = 21, .offset = offsetof(StreamingRisSpecData, hasSpotLights), .size = sizeof(vk::Bool32)},
        {.constantID = 22, .offset = offsetof(StreamingRisSpecData, gameStbn), .size = sizeof(vk::Bool32)},
        {.constantID = 24, .offset = offsetof(StreamingRisSpecData, gameDominantLights), .size = sizeof(vk::Bool32)},
        {.constantID = 29, .offset = offsetof(StreamingRisSpecData, gameNeeAt), .size = sizeof(vk::Bool32)},
        {.constantID = 32, .offset = offsetof(StreamingRisSpecData, gameEmissiveTailMode), .size = sizeof(uint32_t)},
    }};
    const StreamingRisSpecData data{
        .debugRays = kDebugRays ? vk::True : vk::False,
        .glassShadow = hasGlassShadow ? vk::True : vk::False,
        .samplingMode = samplingMode,
        .brdfSamples = hasBrdfSamples ? vk::True : vk::False,
        .infiniteExact = isInfiniteExact ? 1u : 0u,
        .hasSpotLights = hasSpotLights ? vk::True : vk::False,
        .gameStbn = useStbn ? vk::True : vk::False,
        .gameDominantLights = hasDominantLights ? vk::True : vk::False,
        .gameNeeAt = hasNeeAt ? vk::True : vk::False,
        .gameEmissiveTailMode = emissiveTailMode,
    };
    const uint64_t key = (static_cast<uint64_t>(samplingMode) & 0x3u) | (hasBrdfSamples ? 1ull << 2 : 0ull) |
        (isInfiniteExact ? 1ull << 3 : 0ull) | (hasGlassShadow ? 1ull << 4 : 0ull) |
        (hasSpotLights ? 1ull << 5 : 0ull) | (useStbn ? 1ull << 6 : 0ull) | (hasDominantLights ? 1ull << 7 : 0ull) |
        (hasNeeAt ? 1ull << 8 : 0ull) | ((static_cast<uint64_t>(emissiveTailMode) & 0x3ull) << 9);
    return getOrCreateSpecialized(device, frameShaders.rtxdiStreamingRis, key,
                                  std::format("M{}_B{}_I{}_G{}_Sp{}_Bn{}_Dm{}_Na{}_Et{}", samplingMode,
                                              hasBrdfSamples ? 1 : 0, isInfiniteExact ? 1 : 0, hasGlassShadow ? 1 : 0,
                                              hasSpotLights ? 1 : 0, useStbn ? 1 : 0, hasDominantLights ? 1 : 0,
                                              hasNeeAt ? 1 : 0, emissiveTailMode),
                                  kEntries, &data, sizeof(data));
}

const vk::raii::ShaderEXT& ShaderObjects::getRtxdiInitialShader(uint32_t samplingMode, bool hasBrdfSamples,
                                                                bool isInfiniteExact, bool hasSpotLights, bool useStbn,
                                                                bool hasDiDecorrelation, bool hasDominantLights,
                                                                bool hasNeeAt, uint32_t emissiveTailMode) const
{
    struct InitialSpecData
    {
        vk::Bool32 debugRays = kDebugRays ? vk::True : vk::False;
        uint32_t samplingMode = 3u;
        vk::Bool32 brdfSamples = vk::True;
        uint32_t infiniteExact = 2u;
        vk::Bool32 hasSpotLights = vk::True;
        vk::Bool32 gameStbn = vk::False;
        vk::Bool32 gameDiDecorr = vk::False;
        vk::Bool32 gameDominantLights = vk::False;
        vk::Bool32 gameNeeAt = vk::False;
        uint32_t gameEmissiveTailMode = 0u;
    };
    constexpr std::array<vk::SpecializationMapEntry, 10> kEntries = {{
        {.constantID = 1, .offset = offsetof(InitialSpecData, debugRays), .size = sizeof(vk::Bool32)},
        {.constantID = 8, .offset = offsetof(InitialSpecData, samplingMode), .size = sizeof(uint32_t)},
        {.constantID = 9, .offset = offsetof(InitialSpecData, brdfSamples), .size = sizeof(vk::Bool32)},
        {.constantID = 10, .offset = offsetof(InitialSpecData, infiniteExact), .size = sizeof(uint32_t)},
        {.constantID = 21, .offset = offsetof(InitialSpecData, hasSpotLights), .size = sizeof(vk::Bool32)},
        {.constantID = 22, .offset = offsetof(InitialSpecData, gameStbn), .size = sizeof(vk::Bool32)},
        {.constantID = 23, .offset = offsetof(InitialSpecData, gameDiDecorr), .size = sizeof(vk::Bool32)},
        {.constantID = 24, .offset = offsetof(InitialSpecData, gameDominantLights), .size = sizeof(vk::Bool32)},
        {.constantID = 29, .offset = offsetof(InitialSpecData, gameNeeAt), .size = sizeof(vk::Bool32)},
        {.constantID = 32, .offset = offsetof(InitialSpecData, gameEmissiveTailMode), .size = sizeof(uint32_t)},
    }};
    const InitialSpecData data{
        .debugRays = kDebugRays ? vk::True : vk::False,
        .samplingMode = samplingMode,
        .brdfSamples = hasBrdfSamples ? vk::True : vk::False,
        .infiniteExact = isInfiniteExact ? 1u : 0u,
        .hasSpotLights = hasSpotLights ? vk::True : vk::False,
        .gameStbn = useStbn ? vk::True : vk::False,
        .gameDiDecorr = hasDiDecorrelation ? vk::True : vk::False,
        .gameDominantLights = hasDominantLights ? vk::True : vk::False,
        .gameNeeAt = hasNeeAt ? vk::True : vk::False,
        .gameEmissiveTailMode = emissiveTailMode,
    };
    const uint64_t key = (static_cast<uint64_t>(samplingMode) & 0x3u) | (hasBrdfSamples ? 1ull << 2 : 0ull) |
        (isInfiniteExact ? 1ull << 3 : 0ull) | (hasSpotLights ? 1ull << 4 : 0ull) |
        (useStbn ? 1ull << 5 : 0ull) | (hasDiDecorrelation ? 1ull << 6 : 0ull) |
        (hasDominantLights ? 1ull << 7 : 0ull) | (hasNeeAt ? 1ull << 8 : 0ull) |
        ((static_cast<uint64_t>(emissiveTailMode) & 0x3ull) << 9);
    return getOrCreateSpecialized(device, frameShaders.rtxdiInitial, key,
                                  std::format("M{}_B{}_I{}_Sp{}_St{}_Dc{}_Dm{}_Na{}_Et{}", samplingMode,
                                              hasBrdfSamples ? 1 : 0, isInfiniteExact ? 1 : 0, hasSpotLights ? 1 : 0,
                                              useStbn ? 1 : 0, hasDiDecorrelation ? 1 : 0, hasDominantLights ? 1 : 0,
                                              hasNeeAt ? 1 : 0, emissiveTailMode),
                                  kEntries, &data, sizeof(data));
}

const vk::raii::ShaderEXT& ShaderObjects::getRtxdiTemporalShader(uint32_t biasCorrectionMode, bool hasBoilingFilter,
                                                                 bool hasSpotLights, bool hasDominantLights) const
{
    struct TemporalSpecData
    {
        vk::Bool32 debugRays = kDebugRays ? vk::True : vk::False;
        uint32_t biasMode = 4u;
        uint32_t boilingFilter = 2u;
        vk::Bool32 hasSpotLights = vk::True;
        vk::Bool32 gameDominantLights = vk::False;
    };
    constexpr std::array<vk::SpecializationMapEntry, 5> kEntries = {{
        {.constantID = 1, .offset = offsetof(TemporalSpecData, debugRays), .size = sizeof(vk::Bool32)},
        {.constantID = 11, .offset = offsetof(TemporalSpecData, biasMode), .size = sizeof(uint32_t)},
        {.constantID = 12, .offset = offsetof(TemporalSpecData, boilingFilter), .size = sizeof(uint32_t)},
        {.constantID = 21, .offset = offsetof(TemporalSpecData, hasSpotLights), .size = sizeof(vk::Bool32)},
        {.constantID = 24, .offset = offsetof(TemporalSpecData, gameDominantLights), .size = sizeof(vk::Bool32)},
    }};
    const TemporalSpecData data{
        .debugRays = kDebugRays ? vk::True : vk::False,
        .biasMode = biasCorrectionMode,
        .boilingFilter = hasBoilingFilter ? 1u : 0u,
        .hasSpotLights = hasSpotLights ? vk::True : vk::False,
        .gameDominantLights = hasDominantLights ? vk::True : vk::False,
    };
    const uint64_t key = (static_cast<uint64_t>(biasCorrectionMode) & 0x3u) | (hasBoilingFilter ? 1ull << 2 : 0ull) |
        (hasSpotLights ? 1ull << 3 : 0ull) | (hasDominantLights ? 1ull << 4 : 0ull);
    return getOrCreateSpecialized(device, frameShaders.rtxdiTemporal, key,
                                  std::format("Bias{}_Boil{}_Sp{}_Dm{}", biasCorrectionMode, hasBoilingFilter ? 1 : 0,
                                              hasSpotLights ? 1 : 0, hasDominantLights ? 1 : 0),
                                  kEntries, &data, sizeof(data));
}

const vk::raii::ShaderEXT& ShaderObjects::getRtxdiShadeShader(bool isSpatialEnabled, uint32_t spatialBiasMode,
                                                              bool reuseFinalVisibility, bool isInfiniteExact,
                                                              bool hasGlassShadow, bool hasSpotLights, bool useStbn,
                                                              bool hasDiDecorrelation, bool hasDominantLights,
                                                              bool hasNeeAt) const
{
    struct ShadeSpecData
    {
        vk::Bool32 debugRays = kDebugRays ? vk::True : vk::False;
        vk::Bool32 glassShadow = vk::True;
        uint32_t infiniteExact = 2u;
        uint32_t spatial = 2u;
        uint32_t spatialBias = 4u;
        uint32_t reuseFinalVis = 2u;
        vk::Bool32 hasSpotLights = vk::True;
        vk::Bool32 gameStbn = vk::False;
        vk::Bool32 gameDiDecorr = vk::False;
        vk::Bool32 gameDominantLights = vk::False;
        vk::Bool32 gameNeeAt = vk::False;
    };
    constexpr std::array<vk::SpecializationMapEntry, 11> kEntries = {{
        {.constantID = 1, .offset = offsetof(ShadeSpecData, debugRays), .size = sizeof(vk::Bool32)},
        {.constantID = 7, .offset = offsetof(ShadeSpecData, glassShadow), .size = sizeof(vk::Bool32)},
        {.constantID = 10, .offset = offsetof(ShadeSpecData, infiniteExact), .size = sizeof(uint32_t)},
        {.constantID = 13, .offset = offsetof(ShadeSpecData, spatial), .size = sizeof(uint32_t)},
        {.constantID = 15, .offset = offsetof(ShadeSpecData, spatialBias), .size = sizeof(uint32_t)},
        {.constantID = 16, .offset = offsetof(ShadeSpecData, reuseFinalVis), .size = sizeof(uint32_t)},
        {.constantID = 21, .offset = offsetof(ShadeSpecData, hasSpotLights), .size = sizeof(vk::Bool32)},
        {.constantID = 22, .offset = offsetof(ShadeSpecData, gameStbn), .size = sizeof(vk::Bool32)},
        {.constantID = 23, .offset = offsetof(ShadeSpecData, gameDiDecorr), .size = sizeof(vk::Bool32)},
        {.constantID = 24, .offset = offsetof(ShadeSpecData, gameDominantLights), .size = sizeof(vk::Bool32)},
        {.constantID = 29, .offset = offsetof(ShadeSpecData, gameNeeAt), .size = sizeof(vk::Bool32)},
    }};
    const ShadeSpecData data{
        .debugRays = kDebugRays ? vk::True : vk::False,
        .glassShadow = hasGlassShadow ? vk::True : vk::False,
        .infiniteExact = isInfiniteExact ? 1u : 0u,
        .spatial = isSpatialEnabled ? 1u : 0u,
        .spatialBias = spatialBiasMode,
        .reuseFinalVis = reuseFinalVisibility ? 1u : 0u,
        .hasSpotLights = hasSpotLights ? vk::True : vk::False,
        .gameStbn = useStbn ? vk::True : vk::False,
        .gameDiDecorr = hasDiDecorrelation ? vk::True : vk::False,
        .gameDominantLights = hasDominantLights ? vk::True : vk::False,
        .gameNeeAt = hasNeeAt ? vk::True : vk::False,
    };
    const uint64_t key = (isSpatialEnabled ? 1ull : 0ull) | ((static_cast<uint64_t>(spatialBiasMode) & 0x3ull) << 1) |
        (reuseFinalVisibility ? 1ull << 3 : 0ull) | (isInfiniteExact ? 1ull << 4 : 0ull) |
        (hasGlassShadow ? 1ull << 5 : 0ull) | (hasSpotLights ? 1ull << 6 : 0ull) | (useStbn ? 1ull << 7 : 0ull) |
        (hasDiDecorrelation ? 1ull << 8 : 0ull) | (hasDominantLights ? 1ull << 9 : 0ull) |
        (hasNeeAt ? 1ull << 10 : 0ull);
    return getOrCreateSpecialized(device, frameShaders.rtxdiShade, key,
                                  std::format("S{}_B{}_RV{}_I{}_G{}_Sp{}_Bn{}_Dc{}_Dm{}_Na{}", isSpatialEnabled ? 1 : 0,
                                              spatialBiasMode, reuseFinalVisibility ? 1 : 0, isInfiniteExact ? 1 : 0,
                                              hasGlassShadow ? 1 : 0, hasSpotLights ? 1 : 0, useStbn ? 1 : 0,
                                              hasDiDecorrelation ? 1 : 0, hasDominantLights ? 1 : 0, hasNeeAt ? 1 : 0),
                                  kEntries, &data, sizeof(data));
}

void ShaderObjects::createResolveShaders()
{
    struct BinEntry
    {
        MaterialBin bin;
        const char* entry;
        std::string_view debugName;
    };
    constexpr std::array<BinEntry, kMaterialBinCount> kBinEntries = {{
        {MaterialBin::Background, "resolveBackgroundMain", "ResolveBackground"},
        {MaterialBin::Standard, "resolveStandardMain", "ResolveStandard"},
        {MaterialBin::Unlit, "resolveUnlitMain", "ResolveUnlit"},
    }};
    // C-E1-3: GPU-AV disables itself on any INDIRECT_BINDABLE shader; the per-bin path (GPU-AV, no DGC) drops it
    const vk::ShaderCreateFlagsEXT bindableFlags =
        isResolvePerBin ? vk::ShaderCreateFlagsEXT{} : vk::ShaderCreateFlagBitsEXT::eIndirectBindable;
    for (const BinEntry& binEntry : kBinEntries) {
        resolveShaders[std::to_underlying(binEntry.bin)] =
            createComputeShader("resolve.spv", binEntry.entry, binEntry.debugName, bindableFlags);
    }
}

void ShaderObjects::createRtShaders()
{
    rtShaders.writeInstances = createComputeShader("rt_instances.spv", "rtInstancesMain", "RtInstances");
}

vk::raii::ShaderEXT ShaderObjects::createComputeShader(std::string_view file, const char* entry,
                                                       std::string_view debugName,
                                                       vk::ShaderCreateFlagsEXT extraFlags) const
{
    return createComputeShader(readPassSpirv(file), entry, debugName, extraFlags);
}

vk::raii::ShaderEXT ShaderObjects::createComputeShader(const std::vector<char>& spirv, const char* entry,
                                                       std::string_view debugName,
                                                       vk::ShaderCreateFlagsEXT extraFlags) const
{
    // raytracing/trace.slang [vk::constant_id(1)]; a shader that declares no such constant ignores the entry
    constexpr uint32_t kDebugRaysConstantId = 1;
    const vk::Bool32 debugRays = kDebugRays ? vk::True : vk::False;
    const vk::SpecializationMapEntry debugRaysEntry{
        .constantID = kDebugRaysConstantId, .offset = 0, .size = sizeof(debugRays)};
    const vk::SpecializationInfo specialization{
        .mapEntryCount = 1, .pMapEntries = &debugRaysEntry, .dataSize = sizeof(debugRays), .pData = &debugRays};
    const vk::ShaderCreateInfoEXT createInfo{
        .flags = vk::ShaderCreateFlagBitsEXT::eDescriptorHeap | extraFlags,
        .stage = vk::ShaderStageFlagBits::eCompute,
        .codeType = vk::ShaderCodeTypeEXT::eSpirv,
        .codeSize = spirv.size(),
        .pCode = spirv.data(),
        .pName = entry,
        .pSpecializationInfo = &specialization,
    };
    vk::raii::ShaderEXT shader = device.createShaderEXT(createInfo);
    setDebugName(device, shader, std::format("ShaderObject_{}_Compute", debugName));
    return shader;
}

void ShaderObjects::bindComputeShader(const vk::raii::CommandBuffer& cmd, const vk::raii::ShaderEXT& shader)
{
    constexpr vk::ShaderStageFlagBits stage = vk::ShaderStageFlagBits::eCompute;
    cmd.bindShadersEXT(stage, *shader);
}

ShaderObjects::MeshShaderPair ShaderObjects::createMeshShaderPair(const MeshShaderSource& source) const
{
    const auto meshSpirv = readPassSpirv(source.meshFile);
    const auto fragSpirv = source.fragmentFile == source.meshFile ? meshSpirv : readPassSpirv(source.fragmentFile);

    // link stage lets the driver optimize the mesh->fragment interface like a monolithic pipeline;
    // heap mode runs without set layouts or push constant ranges
    constexpr vk::ShaderCreateFlagsEXT linkFlags =
        vk::ShaderCreateFlagBitsEXT::eLinkStage | vk::ShaderCreateFlagBitsEXT::eDescriptorHeap;

    const std::array createInfos = {
        // mesh-only: no task stage, no vertex input
        vk::ShaderCreateInfoEXT{
            .flags = linkFlags | vk::ShaderCreateFlagBitsEXT::eNoTaskShader,
            .stage = vk::ShaderStageFlagBits::eMeshEXT,
            .nextStage = vk::ShaderStageFlagBits::eFragment,
            .codeType = vk::ShaderCodeTypeEXT::eSpirv,
            .codeSize = meshSpirv.size(),
            .pCode = meshSpirv.data(),
            .pName = source.meshEntry,
        },
        vk::ShaderCreateInfoEXT{
            .flags = linkFlags,
            .stage = vk::ShaderStageFlagBits::eFragment,
            .codeType = vk::ShaderCodeTypeEXT::eSpirv,
            .codeSize = fragSpirv.size(),
            .pCode = fragSpirv.data(),
            .pName = source.fragmentEntry,
        },
    };

    // linked stages must be created in one call
    std::vector<vk::raii::ShaderEXT> shaders = device.createShadersEXT(createInfos);
    MeshShaderPair result{.mesh = std::move(shaders[0]), .fragment = std::move(shaders[1])};
    setDebugName(device, result.mesh, std::format("ShaderObject_{}_Mesh", source.debugName));
    setDebugName(device, result.fragment, std::format("ShaderObject_{}_Fragment", source.debugName));
    return result;
}

void ShaderObjects::bindMeshState(const vk::raii::CommandBuffer& cmd, RasterBin bin) const
{
    bindShaderPair(cmd, meshShaders(bin));
    setRasterState(cmd, vk::CullModeFlagBits::eBack, true);
}

void ShaderObjects::bindHiZViewState(const vk::raii::CommandBuffer& cmd) const { setFullscreenState(cmd, hizView); }

void ShaderObjects::bindPresentState(const vk::raii::CommandBuffer& cmd) const { setFullscreenState(cmd, present); }

void ShaderObjects::setFullscreenState(const vk::raii::CommandBuffer& cmd, const MeshShaderPair& shaderPair)
{
    bindShaderPair(cmd, shaderPair);
    setRasterState(cmd, vk::CullModeFlagBits::eNone, false);
}

void ShaderObjects::bindShaderPair(const vk::raii::CommandBuffer& cmd, const MeshShaderPair& shaderPair)
{
    // with meshShader/taskShader/geometryShader enabled every graphics stage must be bound explicitly
    constexpr std::array stages = {
        vk::ShaderStageFlagBits::eVertex, vk::ShaderStageFlagBits::eGeometry, vk::ShaderStageFlagBits::eTaskEXT,
        vk::ShaderStageFlagBits::eMeshEXT, vk::ShaderStageFlagBits::eFragment,
    };
    const std::array<vk::ShaderEXT, stages.size()> shaders = {nullptr, nullptr, nullptr, *shaderPair.mesh,
                                                              *shaderPair.fragment};
    cmd.bindShadersEXT(stages, shaders);
}

void ShaderObjects::setRasterState(const vk::raii::CommandBuffer& cmd, vk::CullModeFlags cullMode,
                                   bool isDepthEnabled)
{
    // rasterization
    cmd.setRasterizerDiscardEnable(vk::False);
    cmd.setPolygonModeEXT(vk::PolygonMode::eFill);
    cmd.setCullMode(cullMode);
    cmd.setFrontFace(vk::FrontFace::eCounterClockwise);
    cmd.setDepthBiasEnable(vk::False);
    // pipelineFragmentShadingRate is enabled, so the rate is required state
    cmd.setFragmentShadingRateKHR({1, 1}, {vk::FragmentShadingRateCombinerOpKHR::eKeep,
                                           vk::FragmentShadingRateCombinerOpKHR::eKeep});

    // multisample
    constexpr vk::SampleMask allSamples = ~0u;
    cmd.setRasterizationSamplesEXT(vk::SampleCountFlagBits::e1);
    cmd.setSampleMaskEXT(vk::SampleCountFlagBits::e1, allSamples);
    cmd.setAlphaToCoverageEnableEXT(vk::False);

    // depth / stencil
    cmd.setDepthTestEnable(isDepthEnabled ? vk::True : vk::False);
    cmd.setDepthWriteEnable(isDepthEnabled ? vk::True : vk::False);
    // reverse Z (core/culling.slang kClipNear, farthestDepth)
    cmd.setDepthCompareOp(vk::CompareOp::eGreater);
    cmd.setStencilTestEnable(vk::False);

    // color attachment 0
    cmd.setColorBlendEnableEXT(0, vk::False);
    cmd.setColorWriteMaskEXT(0, vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                                    vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA);
}
