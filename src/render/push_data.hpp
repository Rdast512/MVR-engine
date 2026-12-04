#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <glm/vec3.hpp>
#include <vulkan/vulkan.hpp>

#include "core/types.hpp"

// one DGC sequence: everything else is reached through the frame root
struct MeshPushData {
    vk::DeviceAddress frameRoot;
    // row of GpuFrameRoot::visibleMeshlets drawn by mesh workgroup 0
    uint32_t firstVisible;
    // groups in this batch
    uint32_t meshletCount;
};

// MeshPushData must match shaders/types.slang MeshPushData (16 bytes).
static_assert(std::is_trivially_copyable_v<MeshPushData>);
static_assert(offsetof(MeshPushData, frameRoot) == 0);
static_assert(offsetof(MeshPushData, firstVisible) == 8);
static_assert(offsetof(MeshPushData, meshletCount) == 12);
static_assert(sizeof(MeshPushData) == 16);

// written by buildMeshSequences (shaders/types.slang MeshDgcSequence); packed size is 28, the 32 B stride keeps
// the frame root BDA in pushData 8-byte aligned for every sequence
struct alignas(16) MeshDgcSequence
{
    MeshPushData pushData;
    vk::DrawMeshTasksIndirectCommandEXT draw;
};

static_assert(std::is_trivially_copyable_v<MeshDgcSequence>);
static_assert(offsetof(MeshDgcSequence, pushData) == 0);
static_assert(offsetof(MeshDgcSequence, draw) == sizeof(MeshPushData));
static_assert(sizeof(MeshDgcSequence) == 32);

// one material bin's resolve shader (passes/resolve.slang); must match shaders/types.slang ResolvePushData
struct ResolvePushData {
    vk::DeviceAddress frameRoot;
    // uint[tileCount] of the bin: tile x in the low 16 bits, y in the high
    vk::DeviceAddress tileList;
};

static_assert(std::is_trivially_copyable_v<ResolvePushData>);
static_assert(sizeof(ResolvePushData) == 16);

// written by passes/classify.slang binArgsMain (shaders/types.slang ResolveDgcSequence): EXECUTION_SET + PUSH_DATA +
// DISPATCH; the 40 B stride keeps the push data's addresses 8-byte aligned behind the 16 B GpuMaterialBins counts
struct ResolveDgcSequence
{
    // MaterialBin: index into the resolve execution set
    uint32_t executionSetIndex;
    uint32_t pad0;
    ResolvePushData pushData;
    vk::DispatchIndirectCommand dispatch;
    uint32_t pad1;
};

static_assert(std::is_trivially_copyable_v<ResolveDgcSequence>);
static_assert(offsetof(ResolveDgcSequence, pushData) == 8);
static_assert(offsetof(ResolveDgcSequence, dispatch) == 24);
static_assert(sizeof(ResolveDgcSequence) == 40);

// head of RenderTargets' material-bin buffer, followed by kMaterialBinCount tile lists + 1 PSR tile list of one entry
// per render tile each; must match shaders/types.slang GpuMaterialBins. Counts are cleared by a fill before classify
struct GpuMaterialBins
{
    std::array<uint32_t, kMaterialBinCount> tileCount;
    // DGC sequenceCountAddress: one sequence per non-empty bin
    uint32_t sequenceCount;
    std::array<ResolveDgcSequence, kMaterialBinCount> sequences;
    // M9F SO-3: VkDispatchIndirectCommand for tile-indirect Mirror PSR (populated by resolveStandardMain)
    vk::DispatchIndirectCommand psrDispatch;
    uint32_t pad0;
};

static_assert(std::is_trivially_copyable_v<GpuMaterialBins>);
static_assert(offsetof(GpuMaterialBins, sequenceCount) == 12);
static_assert(offsetof(GpuMaterialBins, sequences) == 16);
static_assert(offsetof(GpuMaterialBins, psrDispatch) == 136);
static_assert(sizeof(GpuMaterialBins) == 152);
// the counts the fill clears
inline constexpr vk::DeviceSize kMaterialBinCountBytes = offsetof(GpuMaterialBins, sequences);

// meshlet cull dispatches; must match shaders/types.slang CullPushData
struct CullPushData {
    vk::DeviceAddress frameRoot;
    // GpuCullView of the frame slot
    vk::DeviceAddress cullView;
};

static_assert(std::is_trivially_copyable_v<CullPushData>);
static_assert(sizeof(CullPushData) == 16);

// rt_instances pass; must match shaders/types.slang RtInstancesPushData
struct RtInstancesPushData {
    vk::DeviceAddress frameRoot;
    // GpuRayInstanceBuild[count], parallel to GpuFrameRoot::rayInstances
    vk::DeviceAddress buildRows;
    // VkPartitionedAccelerationStructureWriteInstanceDataNV[count], the PTLAS write-instance arguments
    vk::DeviceAddress writeInfos;
    // the slot's VkBuildPartitionedAccelerationStructureIndirectCommandNV; the pass appends to its argCount
    vk::DeviceAddress operation;
    // one state row per instance (the transform the PTLAS holds), kept with the PTLAS across frames
    vk::DeviceAddress ptlasState;
    uint32_t count;
    uint32_t flags; // RtInstancesFlag
};

static_assert(std::is_trivially_copyable_v<RtInstancesPushData>);
static_assert(offsetof(RtInstancesPushData, count) == 40);
static_assert(sizeof(RtInstancesPushData) == 48);

namespace RtInstancesFlag
{
    // the PTLAS is built from nothing: every row writes its instance and resets its state
    inline constexpr uint32_t FullBuild = 1u << 0;
} // namespace RtInstancesFlag

// matches shaders/passes/hiz_build.slang
inline constexpr uint32_t kHiZLevelsPerDispatch = 3;

// resolve, debug view and present; must match shaders/types.slang FramePushData
struct FramePushData {
    vk::DeviceAddress frameRoot;
};

static_assert(sizeof(FramePushData) == 8);

// light_world pass; must match shaders/types.slang LightWorldPushData
struct LightWorldPushData {
    vk::DeviceAddress frameRoot;
    // world space, the direction the sun's light travels (glTF: L = -direction)
    glm::vec3 sunDirection;
    // lux
    float sunIlluminance;
    glm::vec3 sunColor;
    // rows of the light asset buffer, with the triangle region after their point and spot rows; the sun, when
    // enabled, follows them
    uint32_t assetLightCount;
    // GpuTriangleLightRef[triangleLightRefCount] (RayTracingScene)
    vk::DeviceAddress triangleLightRefs;
    uint32_t triangleLightRefCount;
    // resource heap: storage view of the local light PDF's mip 0 (RtxdiContext)
    uint32_t lightPdf;
    // texels of lightPdf's mip 0, each written every frame: a local light's power at its Z-curve texel, 0 past them
    uint32_t lightPdfTexelCount;
    float sunTanAngularRadius;
};

static_assert(sizeof(LightWorldPushData) == 64);
static_assert(offsetof(LightWorldPushData, sunDirection) == 8);
static_assert(offsetof(LightWorldPushData, assetLightCount) == 36);
static_assert(offsetof(LightWorldPushData, triangleLightRefs) == 40);
static_assert(offsetof(LightWorldPushData, lightPdf) == 52);

// light_dominant pass (M9F.1); must match shaders/types.slang DominantLightsPushData
struct DominantLightsPushData {
    vk::DeviceAddress frameRoot;
    vk::DeviceAddress grid;
    glm::vec3 fineOrigin;
    float fineCellSize;
    glm::vec3 coarseOrigin;
    float coarseCellSize;
    uint32_t dominantCount;
    uint32_t fixtureCount;
};

static_assert(std::is_trivially_copyable_v<DominantLightsPushData>);
static_assert(offsetof(DominantLightsPushData, fineOrigin) == 16);
static_assert(offsetof(DominantLightsPushData, coarseOrigin) == 32);
static_assert(offsetof(DominantLightsPushData, dominantCount) == 48);
static_assert(offsetof(DominantLightsPushData, fixtureCount) == 52);
static_assert(sizeof(DominantLightsPushData) == 56);

// light_nee_at pass (M9F.2); must match shaders/types.slang NeeAtPushData
struct NeeAtPushData {
    vk::DeviceAddress frameRoot;
    vk::DeviceAddress prevState;
    vk::DeviceAddress curState;
    vk::DeviceAddress curCells;
    vk::DeviceAddress prevFeedback;
    vk::DeviceAddress prevVisCounters;
    vk::DeviceAddress curFeedback;
    vk::DeviceAddress curVisCounters;
    glm::ivec3 fineShift;
    uint32_t isHistoryReset;
    glm::ivec3 coarseShift;
    uint32_t dominantCount;
};

static_assert(std::is_trivially_copyable_v<NeeAtPushData>);
static_assert(offsetof(NeeAtPushData, prevFeedback) == 32);
static_assert(offsetof(NeeAtPushData, fineShift) == 64);
static_assert(offsetof(NeeAtPushData, coarseShift) == 80);
static_assert(offsetof(NeeAtPushData, dominantCount) == 92);
static_assert(sizeof(NeeAtPushData) == 96);

// matches shaders/passes/light_pdf_mips.slang
inline constexpr uint32_t kLightPdfMipsPerDispatch = 4;

// light_pdf_mips pass, up to 4 levels per dispatch; must match shaders/types.slang LightPdfMipsPushData
struct LightPdfMipsPushData {
    // resource heap: storage views of the read mip and written mips (first levelCount valid)
    uint32_t srcImage;
    std::array<uint32_t, kLightPdfMipsPerDispatch> dstImages;
    uint32_t levelCount;
    // side length of dstImages[0] (square power of two)
    uint32_t dstSide;
};

static_assert(std::is_trivially_copyable_v<LightPdfMipsPushData>);
static_assert(sizeof(LightPdfMipsPushData) == 28);

// passes/nrd_prepare.slang; must match shaders/types.slang NrdPreparePushData
struct NrdPreparePushData {
    vk::DeviceAddress frameRoot;
    uint32_t outViewZ;
    uint32_t outNormalRoughness;
    uint32_t outMotion;
    uint32_t outDiffRadianceHitDist;
    uint32_t outSpecRadianceHitDist;
    float preExposure;
    float defaultHitDistance;
    uint32_t isDirectEnabled;
    uint32_t isIndirectEnabled;
    uint32_t pad0;
};

static_assert(std::is_trivially_copyable_v<NrdPreparePushData>);
static_assert(sizeof(NrdPreparePushData) == 48);

// passes/nrd_composite.slang; must match shaders/types.slang NrdCompositePushData
struct NrdCompositePushData {
    vk::DeviceAddress frameRoot;
    uint32_t inDiffSampled;
    uint32_t inSpecSampled;
    float invPreExposure;
    uint32_t pad0;
};

static_assert(std::is_trivially_copyable_v<NrdCompositePushData>);
static_assert(sizeof(NrdCompositePushData) == 24);

// passes/exposure.slang (both entries); must match shaders/types.slang ExposurePushData
struct ExposurePushData {
    vk::DeviceAddress frameRoot;
    // uint2[kExposureHistogramBins]
    vk::DeviceAddress histogram;
    // GpuExposureReadback of the frame slot
    vk::DeviceAddress readback;
    float deltaSeconds;
    float compensationEv;
    float manualEv;
    float minEv;
    float maxEv;
    float adaptationSpeedUp;
    float adaptationSpeedDown;
    uint32_t flags; // ExposureFlag
    // resource heap, sampled: the metered image at the display extent (DLSS-RR output, noisyColor or accumulated)
    uint32_t input;
    uint32_t pad0;
};

static_assert(std::is_trivially_copyable_v<ExposurePushData>);
static_assert(offsetof(ExposurePushData, deltaSeconds) == 24);
static_assert(offsetof(ExposurePushData, adaptationSpeedUp) == 44);
static_assert(offsetof(ExposurePushData, flags) == 52);
static_assert(offsetof(ExposurePushData, input) == 56);
static_assert(sizeof(ExposurePushData) == 64);

// passes/post.slang; must match shaders/types.slang PostPushData
struct PostPushData {
    vk::DeviceAddress frameRoot;
    // resource heap, sampled: the tonemapped image, as ExposurePushData::input
    uint32_t input;
    uint32_t pad0;
};

static_assert(sizeof(PostPushData) == 16);

// passes/accumulate.slang; must match shaders/types.slang AccumulatePushData
struct AccumulatePushData {
    // resource heap: noisyColor, sampled
    uint32_t input;
    // resource heap: the RGBA32F running mean, storage
    uint32_t accumulated;
    vk::Extent2D size;
    // 1 / frames averaged: 1 copies the input
    float weight;
    uint32_t pad0;
};

static_assert(sizeof(AccumulatePushData) == 24);

// ExposurePushData::flags; must match shaders/types.slang kExposureFlag*
namespace ExposureFlag
{
    inline constexpr uint32_t Auto = 1u << 0;
    // jump to the target instead of adapting
    inline constexpr uint32_t Snap = 1u << 1;
} // namespace ExposureFlag

// present pass; must match shaders/types.slang PresentPushData
struct PresentPushData {
    vk::DeviceAddress frameRoot;
    // swapchain extent
    vk::Extent2D displaySize;
};

static_assert(sizeof(PresentPushData) == 16);

// hi-z build dispatches; must match shaders/types.slang HiZPushData
struct HiZPushData {
    // resource heap: depth for mip 0, the pyramid's full-chain view otherwise
    uint32_t srcImage;
    // resource heap: storage views of the written mips, first levelCount valid
    std::array<uint32_t, kHiZLevelsPerDispatch> dstImages;
    // pyramid mip the first written level halves; unused from depth
    uint32_t srcMip;
    uint32_t isFromDepth;
    uint32_t levelCount;
    uint32_t pad0;
    vk::Extent2D srcSize;
    // first written level
    vk::Extent2D dstSize;
};

static_assert(std::is_trivially_copyable_v<HiZPushData>);
static_assert(offsetof(HiZPushData, srcSize) == 32);
static_assert(sizeof(HiZPushData) == 48);

// Hi-Z pyramid debug view; must match shaders/types.slang HiZViewPushData
struct HiZViewPushData {
    // resource heap, full mip chain
    uint32_t pyramid;
    uint32_t mip;
    float nearZ;
    float farZ;
    vk::Extent2D screenSize;
};

static_assert(std::is_trivially_copyable_v<HiZViewPushData>);
static_assert(sizeof(HiZViewPushData) == 24);

// largest push block of any pass; checked against maxPushDataSize at startup
inline constexpr size_t kMaxPushDataBytes =
    std::max({sizeof(MeshPushData), sizeof(CullPushData), sizeof(HiZPushData), sizeof(HiZViewPushData),
              sizeof(FramePushData), sizeof(ResolvePushData), sizeof(PresentPushData), sizeof(RtInstancesPushData),
              sizeof(ExposurePushData), sizeof(LightWorldPushData), sizeof(LightPdfMipsPushData)});
