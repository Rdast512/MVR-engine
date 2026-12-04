#pragma once

#include <vulkan/vulkan_raii.hpp>
#include "../core/types.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// Debug builds count the ray-query candidates the ray contract rules out (raytracing/trace.slang kDebugRays,
// spec/m6/d4_ray_contract.md); compute shaders are specialized with it
#ifdef NDEBUG
inline constexpr bool kDebugRays = false;
#else
inline constexpr bool kDebugRays = true;
#endif

// SPIR-V of a file under ENGINE_SHADER_DIR; throws when it cannot be opened
[[nodiscard]] std::vector<char> readShaderSpirv(const std::filesystem::path& relativePath);
// SPIR-V of a file under ENGINE_SHADER_DIR/passes
[[nodiscard]] std::vector<char> readPassSpirv(std::string_view file);

// TEMPORARY (considerations C-E1-3): ENGINE_GPUAV_RESOLVE_PER_BIN=1 creates the resolve bin shaders without
// INDIRECT_BINDABLE and dispatches each bin with vkCmdDispatchIndirect instead of the DGC execution set, so GPU-AV can
// run. Only for GPU-AV runs, never the shipped path (engine spec §9.2); bench mode refuses it. Remove with C-E1-3
[[nodiscard]] bool isGpuAvResolvePerBinRequested();
// default: no DGC command (spec/features/planned/dgc_toggle.md, faster on the RTX 5070). Raster draws with
// vkCmdDrawMeshTasksIndirectCountEXT, the resolve takes the per-bin path above. ENGINE_DGC=1: the DGC path
[[nodiscard]] bool isDgcRequested();

// linked mesh + fragment VK_EXT_shader_object pairs plus the unlinked compute shaders; all raster state is dynamic
class ShaderObjects
{
public:
    explicit ShaderObjects(const vk::raii::Device& device);
    ~ShaderObjects() = default;

    void init();
    void createMeshShaders();
    void createCullShaders();
    void createHiZShaders();
    void createFrameShaders();
    void createResolveShaders();
    void createRtShaders();

    // the bin's vis-buffer raster pair and every state a monolithic pipeline would bake; viewport/scissor stay with
    // the caller. The bins differ only in their shaders
    void bindMeshState(const vk::raii::CommandBuffer& cmd, RasterBin bin) const;
    // fullscreen Hi-Z mip view: no culling, no depth; push HiZViewPushData, then draw one mesh task
    void bindHiZViewState(const vk::raii::CommandBuffer& cmd) const;
    // fullscreen display image -> swapchain: no culling, no depth; push PresentPushData, then draw one mesh task
    void bindPresentState(const vk::raii::CommandBuffer& cmd) const;
    static void bindComputeShader(const vk::raii::CommandBuffer& cmd, const vk::raii::ShaderEXT& shader);
    // descriptor-heap compute shader with the debug-rays specialization; extraFlags: on top of eDescriptorHeap
    [[nodiscard]] vk::raii::ShaderEXT createComputeShader(const std::vector<char>& spirv, const char* entry,
                                                          std::string_view debugName,
                                                          vk::ShaderCreateFlagsEXT extraFlags = {}) const;
    // file under ENGINE_SHADER_DIR/passes
    [[nodiscard]] vk::raii::ShaderEXT createComputeShader(std::string_view file, const char* entry,
                                                          std::string_view debugName,
                                                          vk::ShaderCreateFlagsEXT extraFlags = {}) const;

    const vk::raii::Device& device;
    struct MeshShaderPair
    {
        vk::raii::ShaderEXT mesh = nullptr;
        vk::raii::ShaderEXT fragment = nullptr;
    };

    // passes/mesh_raster.slang meshMain + passes/mesh_fragment.slang
    MeshShaderPair visRaster;
    // passes/mesh_raster.slang meshAlphaMain + passes/mesh_alpha_fragment.slang (spec/m6/d3_alpha_raster_bin.md)
    MeshShaderPair visRasterAlpha;
    [[nodiscard]] const MeshShaderPair& meshShaders(RasterBin bin) const
    {
        return bin == RasterBin::AlphaTested ? visRasterAlpha : visRaster;
    }

    // passes/meshlet_cull.slang
    struct CullShaders
    {
        vk::raii::ShaderEXT cullInstances = nullptr;
        vk::raii::ShaderEXT cullMeshlets = nullptr;
        vk::raii::ShaderEXT cullRejectedMeshlets = nullptr;
        vk::raii::ShaderEXT buildMeshSequences = nullptr;
    };
    CullShaders cullShaders;

    // passes/hiz_build.slang
    struct HiZShaders
    {
        vk::raii::ShaderEXT build = nullptr;
    };
    HiZShaders hizShaders;
    // passes/hiz_view.slang
    MeshShaderPair hizView;
    // passes/present.slang
    MeshShaderPair present;

    // FramePushData compute passes after the late raster
    struct FrameShaders
    {
        // passes/classify.slang: material bin per pixel and tile lists, then the resolve's DGC sequences
        vk::raii::ShaderEXT classify = nullptr;
        vk::raii::ShaderEXT binArgs = nullptr;
        // passes/debug_view.slang
        vk::raii::ShaderEXT debugView = nullptr;
        // passes/light_world.slang; async compute, before the TLAS build
        vk::raii::ShaderEXT lightWorld = nullptr;
        // passes/light_dominant.slang (M9F.1): async compute fixture update + world-space cascade top-K dominant lights
        vk::raii::ShaderEXT dominantSelect = nullptr;
        vk::raii::ShaderEXT dominantAssign = nullptr;
        // passes/light_nee_at.slang (M9F.2): async compute visibility-guided tail distribution builder
        vk::raii::ShaderEXT lightNeeAt = nullptr;
        // passes/psr.slang (M9.2): wave-early-out mirror Primary Surface Replacement reflection guides
        vk::raii::ShaderEXT psr = nullptr;
        // passes/guide_finalize.slang: bilateral repair for SingleLobe / ReSTIR GI hit-distance holes
        vk::raii::ShaderEXT guideFinalize = nullptr;
        // passes/light_pdf_mips.slang (LightPdfMipsPushData) and passes/rtxdi_presample.slang: the local light PDF's
        // mips, Power_RIS tiles and ReGIR cells, async compute after light_world
        vk::raii::ShaderEXT lightPdfMips = nullptr;
        vk::raii::ShaderEXT rtxdiPresample = nullptr;
        vk::raii::ShaderEXT rtxdiPresampleRegir = nullptr;
        // passes/rtxdi_streaming_ris.slang, rtxdi_initial.slang, rtxdi_temporal.slang, rtxdi_shade.slang,
        // indirect.slang, nrc_update.slang, sharc_update.slang, rtxdi_gi_shade.slang: specialized on demand by
        // active mode and glass shadow transmittance (constant IDs 1..13)
        enum class IndirectVariant : uint8_t
        {
            RawPtOff = 0,
            RawPtNrc,
            RawPtSharcQ1,
            RawPtSharcQ2,
            RestirGiOff,
            RestirGiNrc,
            RestirGiSharc,
            General,
            Count,
        };
        static constexpr size_t kIndirectVariantCount = std::to_underlying(IndirectVariant::Count);
        struct SpecializedCache
        {
            std::vector<char> spirv;
            const char* entry = nullptr;
            std::string debugName;
            mutable std::unordered_map<uint64_t, vk::raii::ShaderEXT> variants;
        };
        SpecializedCache rtxdiStreamingRis;
        SpecializedCache rtxdiInitial;
        SpecializedCache rtxdiTemporal;
        SpecializedCache rtxdiShade;
        SpecializedCache indirect;
        SpecializedCache nrcUpdate;
        SpecializedCache sharcUpdate;
        SpecializedCache giTemporal;
        SpecializedCache giShade;
        // passes/nrc_resolve.slang: NRC's cache term into the GI reservoirs
        vk::raii::ShaderEXT nrcResolve = nullptr;
        // passes/sharc_resolve.slang: SHaRC radiance cache (M8.4)
        vk::raii::ShaderEXT sharcResolve = nullptr;
        // passes/rtxdi_gi_duplication.slang: the duplication map for history reduction
        vk::raii::ShaderEXT giDuplication = nullptr;
        // passes/combine.slang: noisyColor, the DLSS-RR color input (M9F SO-6/C8/C9 specialized)
        SpecializedCache combine;
        // passes/nrd_prepare.slang & passes/nrd_composite.slang: NRD RELAX front-end pack + back-end re-modulation
        vk::raii::ShaderEXT nrdPrepare = nullptr;
        vk::raii::ShaderEXT nrdComposite = nullptr;
        // passes/glass.slang: thin-walled glass layers over noisyColor (m8 I13), specialized on active mode
        SpecializedCache glass;
        // passes/accumulate.slang: running mean of noisyColor while the denoiser is off (Accumulation AA)
        vk::raii::ShaderEXT accumulate = nullptr;
        // passes/exposure.slang: luminance histogram of the post input, then the adapted exposure
        vk::raii::ShaderEXT exposureHistogram = nullptr;
        vk::raii::ShaderEXT exposureAdapt = nullptr;
        // passes/post.slang: exposure + tonemap into the post target
        vk::raii::ShaderEXT post = nullptr;
    };
    FrameShaders frameShaders;

    [[nodiscard]] const vk::raii::ShaderEXT& getCombineShader(bool isDirectEnabled, bool isIndirectEnabled,
                                                              bool hasSoftClamp, bool isCheckerboardIndirect,
                                                              bool hasAccumulation) const;
    [[nodiscard]] const vk::raii::ShaderEXT& getIndirectShader(
        FrameShaders::IndirectVariant variant, bool hasGlassShadow, uint32_t samplingMode, bool isPathInfiniteExact,
        bool hasSpotLights, bool useStbn = false, uint32_t indirectSplitMode = 0u, bool isMultiBounce = false,
        bool isPathRoughnessReg = false, uint32_t sharcOptions = 0u, bool hasSecondaryDominant = false,
        bool hasNeeAt = false, bool isSecondaryDiffuseOnly = false, uint32_t emissiveTailMode = 0u,
        bool isEarlyCacheDiffuse = false, bool isFastSecondaryHit = false, bool isCheckerboardIndirect = false) const;
    [[nodiscard]] const vk::raii::ShaderEXT& getNrcUpdateShader(bool hasGlassShadow, uint32_t samplingMode,
                                                                bool isPathInfiniteExact, bool hasSpotLights) const;
    [[nodiscard]] const vk::raii::ShaderEXT& getSharcUpdateShader(
        bool hasGlassShadow, uint32_t samplingMode, bool isPathInfiniteExact, bool hasSpotLights,
        uint32_t sharcOptions = 0u, bool hasDominantLights = false, bool hasNeeAt = false,
        bool isSecondaryDiffuseOnly = false, uint32_t emissiveTailMode = 0u, bool isFastSecondaryHit = false) const;
    [[nodiscard]] const vk::raii::ShaderEXT& getGiTemporalShader(uint32_t biasCorrectionMode, bool hasBoilingFilter,
                                                                 bool hasDuplicationMap) const;
    [[nodiscard]] const vk::raii::ShaderEXT& getGiShadeShader(bool hasGlassShadow, bool isReuseEnabled,
                                                              uint32_t spatialBiasMode, uint32_t decorrelationSpec,
                                                              bool hasDuplicationMap, bool isFinalVisEnabled,
                                                              bool isFinalMisEnabled) const;
    [[nodiscard]] const vk::raii::ShaderEXT& getGlassShader(bool hasGlassShadow, bool isSecondaryResampling,
                                                            uint32_t samplingMode, bool isPathInfiniteExact,
                                                            bool hasSpotLights, bool useStbn = false,
                                                            bool hasDominantLights = false,
                                                            bool hasSecondaryDominant = false,
                                                            bool hasNeeAt = false, uint32_t emissiveTailMode = 0u,
                                                            uint32_t glassMode = 0u) const;
    [[nodiscard]] const vk::raii::ShaderEXT& getRtxdiStreamingRisShader(uint32_t samplingMode, bool hasBrdfSamples,
                                                                        bool isInfiniteExact, bool hasGlassShadow,
                                                                        bool hasSpotLights, bool useStbn = false,
                                                                        bool hasDominantLights = false,
                                                                        bool hasNeeAt = false,
                                                                        uint32_t emissiveTailMode = 0u) const;
    [[nodiscard]] const vk::raii::ShaderEXT& getRtxdiInitialShader(uint32_t samplingMode, bool hasBrdfSamples,
                                                                   bool isInfiniteExact, bool hasSpotLights,
                                                                   bool useStbn = false,
                                                                   bool hasDiDecorrelation = false,
                                                                   bool hasDominantLights = false,
                                                                   bool hasNeeAt = false,
                                                                   uint32_t emissiveTailMode = 0u) const;
    [[nodiscard]] const vk::raii::ShaderEXT& getRtxdiTemporalShader(uint32_t biasCorrectionMode,
                                                                    bool hasBoilingFilter, bool hasSpotLights,
                                                                    bool hasDominantLights = false) const;
    [[nodiscard]] const vk::raii::ShaderEXT& getRtxdiShadeShader(bool isSpatialEnabled, uint32_t spatialBiasMode,
                                                                 bool reuseFinalVisibility, bool isInfiniteExact,
                                                                 bool hasGlassShadow, bool hasSpotLights,
                                                                 bool useStbn = false, bool hasDiDecorrelation = false,
                                                                 bool hasDominantLights = false,
                                                                 bool hasNeeAt = false) const;

    // passes/resolve.slang, one per MaterialBin: the resolve's DGC execution set (ResolvePushData)
    std::array<vk::raii::ShaderEXT, kMaterialBinCount> resolveShaders = {nullptr, nullptr, nullptr};
    // false: visRaster / visRasterAlpha use the indirect mesh entries; declared before isResolvePerBin
    bool isDgcEnabled = isDgcRequested();
    // GPU-AV (C-E1-3) or no DGC: resolve shaders not indirect-bindable, binArgs from binArgsPerBinMain, no exec set
    bool isResolvePerBin = isGpuAvResolvePerBinRequested() || !isDgcEnabled;

    // async compute RT scene passes
    struct RtShaders
    {
        // passes/rt_instances.slang, RtInstancesPushData
        vk::raii::ShaderEXT writeInstances = nullptr;
    };
    RtShaders rtShaders;

private:
    struct MeshShaderSource
    {
        // files under ENGINE_SHADER_DIR/passes; both stages may share one module
        std::string_view meshFile;
        std::string_view fragmentFile;
        const char* meshEntry;
        const char* fragmentEntry;
        std::string_view debugName;
    };

    [[nodiscard]] MeshShaderPair createMeshShaderPair(const MeshShaderSource& source) const;
    static void bindShaderPair(const vk::raii::CommandBuffer& cmd, const MeshShaderPair& shaderPair);
    // every state a monolithic pipeline would bake, except viewport/scissor
    static void setRasterState(const vk::raii::CommandBuffer& cmd, vk::CullModeFlags cullMode, bool isDepthEnabled);
    // fullscreen triangle into the swapchain
    static void setFullscreenState(const vk::raii::CommandBuffer& cmd, const MeshShaderPair& shaderPair);
};
