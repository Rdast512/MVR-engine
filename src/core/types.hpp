#pragma once

#include "pbr.hpp"

#include <array>
#include <string>
#include <utility>
#include <vector>

struct TextureAsset
{
    vk::raii::Image textureImage = nullptr;
    vk::raii::ImageView textureImageView = nullptr;
    VmaAllocation textureImageMemory = nullptr;
    uint32_t descriptorHeapIndex = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};


// GPU-friendly meshlet header (CPU layout matches types.slang GpuMeshletDesc / SSBO).
struct alignas(16) GpuMeshletDesc
{
    uint32_t vertexOffset = 0; // into meshletVertices
    uint32_t triangleOffset = 0; // into meshletTriangles (first corner index)
    uint32_t vertexCount = 0;
    uint32_t triangleCount = 0;
    glm::vec4 boundingSphere{0.0f}; // xyz = center, w = radius (object space)
};
static_assert(sizeof(GpuMeshletDesc) == 32, "GpuMeshletDesc must match types.slang (4x uint + float4, 32 B)");

// Packed flag bits in GpuMeshletBounds::primitiveLocalIndex (bits 30..31) so culling needs zero extra indirections.
namespace GpuMeshletBoundFlag
{
    inline constexpr uint32_t PrimIndexMask = 0x3fffffffu;
    inline constexpr uint32_t DoubleSided = 1u << 30;
    inline constexpr uint32_t AlphaTested = 1u << 31;
} // namespace GpuMeshletBoundFlag

// Per-meshlet tight AABB + packed backface normal cone + model-relative primitive index & material flags (32 B).
struct alignas(16) GpuMeshletBounds
{
    glm::vec3 aabbMin{0.0f};
    uint32_t primitiveLocalIndex = 0; // low 30 bits = primitive index; high 2 bits = GpuMeshletBoundFlag
    glm::vec3 aabbMax{0.0f};
    // packed 4x int8_t from meshopt_computeMeshletBounds: [coneAxis.xyz, coneCutoff] (cutoff >= 127 disables cull)
    uint32_t coneAxisCutoff = 0x7f000000u;
};
static_assert(sizeof(GpuMeshletBounds) == 32);
static_assert(offsetof(GpuMeshletBounds, primitiveLocalIndex) == 12);
static_assert(offsetof(GpuMeshletBounds, aabbMax) == 16);
static_assert(offsetof(GpuMeshletBounds, coneAxisCutoff) == 28);

// Contiguous cluster group within a single primitive (<= 32 meshlets, 32 B).
struct alignas(16) GpuMeshletGroup
{
    glm::vec3 aabbMin{0.0f};
    uint32_t firstMeshlet = 0; // model-relative index into GpuModel::meshlets / meshletBounds
    glm::vec3 aabbMax{0.0f};
    uint32_t meshletCount = 0; // <= 32
};
static_assert(sizeof(GpuMeshletGroup) == 32);
static_assert(offsetof(GpuMeshletGroup, firstMeshlet) == 12);
static_assert(offsetof(GpuMeshletGroup, aabbMax) == 16);
static_assert(offsetof(GpuMeshletGroup, meshletCount) == 28);

// Per-entity range into the global meshlet arrays.
struct MeshletDraw
{
    uint32_t firstMeshlet = 0;
    uint32_t meshletCount = 0;
};

// CPU catalog row; the shaders read the GpuPrimitive mirror
struct PrimitiveDraw
{
    MeshletDraw meshlets;
    uint32_t firstGroup = 0;
    uint32_t groupCount = 0;
    uint32_t materialId = kNoneIndex;
    uint32_t firstVertex = 0;
    uint32_t vertexCount = 0;
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
};

namespace NodeFlag
{
    // mirrored transform (det < 0): the mesh shader swaps triangle winding
    inline constexpr uint32_t FlipWinding = 1u << 0;
} // namespace NodeFlag

// one placement of a mesh inside its model; the mesh's primitives are stored once and shared by its nodes
struct NodeDraw
{
    glm::mat4 localToModel{1.0f};
    // model space: the mesh's sphere moved by localToModel
    glm::vec4 boundingSphere{0.0f};
    // catalog-absolute row of the mesh's first PrimitiveDraw
    uint32_t firstPrimitive = 0;
    uint32_t primitiveCount = 0;
    uint32_t flags = 0;
};

// GPU mirror of one primitive. Values are relative to the owning model's slices (GpuModel)
namespace GpuPrimitiveBlasFlag
{
    inline constexpr uint32_t Opaque = 1u << 0;
    inline constexpr uint32_t AlphaMask = 1u << 1;
    inline constexpr uint32_t DoubleSided = 1u << 2;
} // namespace GpuPrimitiveBlasFlag

struct GpuPrimitive
{
    uint32_t firstMeshlet = 0;
    uint32_t meshletCount = 0;
    uint32_t firstGroup = 0;
    uint32_t groupCount = 0;
    // absolute row of the shared material table; kNoneIndex selects the default material, row 0
    uint32_t materialId = kNoneIndex;
    uint32_t firstVertex = 0;
    uint32_t vertexCount = 0;
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    uint32_t blasFlags = 0; // GpuPrimitiveBlasFlag bits
    vk::DeviceAddress blasDeviceAddress = 0; // cluster BLAS BDA (0 when empty)
};
static_assert(sizeof(GpuPrimitive) == 48);
static_assert(offsetof(GpuPrimitive, blasFlags) == 36);
static_assert(offsetof(GpuPrimitive, blasDeviceAddress) == 40);

// GPU mirror of NodeDraw, model-relative; read by culling and ray tracing, the raster path uses GpuNodeInstance
struct GpuNode
{
    // rows of the affine localToModel
    std::array<glm::vec4, 3> localToModel{glm::vec4{1, 0, 0, 0}, glm::vec4{0, 1, 0, 0}, glm::vec4{0, 0, 1, 0}};
    glm::vec4 boundingSphere{0.0f};
    // model-relative row of the mesh's first GpuPrimitive
    uint32_t firstPrimitive = 0;
    uint32_t primitiveCount = 0;
    uint32_t flags = 0;
    uint32_t pad0 = 0;
};
static_assert(sizeof(GpuNode) == 80);
static_assert(offsetof(GpuNode, firstPrimitive) == 64);

// one entity x node, rewritten every frame: transforms are precomputed so shaders read one matrix
struct GpuNodeInstance
{
    glm::mat4 worldMatrix{1.0f};
    glm::mat4 prevWorldMatrix{1.0f};
    glm::vec4 boundingSphere{0.0f}; // world space
    uint32_t entityIndex = 0;
    uint32_t modelIndex = 0;
    uint32_t nodeIndex = 0; // model-relative
    uint32_t flags = 0; // NodeFlag
};
static_assert(sizeof(GpuNodeInstance) == 160);
static_assert(offsetof(GpuNodeInstance, entityIndex) == 144);

// static link row written on scene load/unload; scene_update.slang expands this into GpuNodeInstance on GPU
struct GpuNodeInstanceLink
{
    uint32_t entityIndex = 0;
    uint32_t modelIndex = 0;
    uint32_t nodeIndex = 0; // model-relative
    uint32_t pad0 = 0;
};
static_assert(sizeof(GpuNodeInstanceLink) == 16);

// one visible meshlet emitted by GPU culling (8 B); read by mesh raster / visbuffer resolve
struct GpuVisibleMeshlet
{
    uint32_t nodeInstanceIndex = 0;
    uint32_t meshletRow = 0; // model-relative index into GpuModel::meshlets / meshletBounds
};
static_assert(sizeof(GpuVisibleMeshlet) == 8);

// one cluster group work item emitted by cull_instances for cull_groups (8 B)
struct GpuGroupWork
{
    uint32_t nodeInstanceIndex = 0;
    uint32_t groupRow = 0; // model-relative index into GpuModel::meshletGroups
};
static_assert(sizeof(GpuGroupWork) == 8);

// one Phase 1 Hi-Z rejected cluster group with per-cluster bitmask (<= 32 bits, 16 B)
struct GpuGroupReject
{
    uint32_t nodeInstanceIndex = 0;
    uint32_t groupRow = 0;
    uint32_t clusterMask = 0; // bit i = 1 iff cluster i was occluded in Phase 1
    uint32_t pad0 = 0;
};
static_assert(sizeof(GpuGroupReject) == 16);

// one draw: a meshlet batch of one primitive placed by one node instance; written by DGC fill, later by culling
struct GpuDrawRecord
{
    uint32_t nodeInstanceIndex = 0;
    uint32_t primitiveIndex = 0; // absolute row of GpuFrameRoot.primitives
    uint32_t meshletOffset = 0; // first meshlet of the batch, relative to the primitive
    uint32_t pad0 = 0;
};
static_assert(sizeof(GpuDrawRecord) == 16);

// GpuRayInstance::flags bits; mirrored in shaders/types.slang
namespace GpuRayInstanceFlag
{
    inline constexpr uint32_t Active = 1u << 0;
    inline constexpr uint32_t Opaque = 1u << 1;
    inline constexpr uint32_t AlphaMask = 1u << 2;
    inline constexpr uint32_t DoubleSided = 1u << 3;
    inline constexpr uint32_t FlipWinding = 1u << 4;
} // namespace GpuRayInstanceFlag

// GPU-written metadata row per PTLAS instance (16 B); indexed by CommittedInstanceIndex()
struct GpuRayInstance
{
    uint32_t nodeInstanceIndex = 0; // row in GpuFrameRoot::nodeInstances
    uint32_t primitiveIndex = 0; // absolute row in GpuFrameRoot::primitives
    uint32_t partitionIndex = 0; // assigned PTLAS partition (~0u = global)
    uint32_t flags = 0; // GpuRayInstanceFlag bits
};
static_assert(sizeof(GpuRayInstance) == 16);

struct LightDef
{
    uint8_t type = 1;
    glm::vec3 color{1.0f};
    float intensity = 1.0f;
    float range = 0.0f;
    float innerCone = 0.0f;
    float outerCone = 0.785398163f;
};

// model space: the same space as the model's baked vertices
struct LightInstance
{
    uint32_t defIndex = kNoneIndex;
    glm::vec3 position{0.0f};
    glm::vec3 direction{0.0f, 0.0f, -1.0f};
};

namespace GpuLightType
{
    inline constexpr uint32_t Directional = 0;
    inline constexpr uint32_t Point = 1;
    inline constexpr uint32_t Spot = 2;
    inline constexpr uint32_t Triangle = 3;
} // namespace GpuLightType

namespace GpuWorldLightFlag
{
    inline constexpr uint32_t Active = 1u << 0;
    inline constexpr uint32_t DoubleSided = 1u << 1;
    inline constexpr uint32_t HasEmissiveTex = 1u << 2;
} // namespace GpuWorldLightFlag

// folded LightDef + LightInstance for the light SSBO (RT/PT later).
// model space; light_world.slang transforms it into per-frame world-space GpuWorldLight[]
struct alignas(16) GpuLight
{
    glm::vec3 position{0.0f};
    float range = 0.0f;
    glm::vec3 direction{0.0f, 0.0f, -1.0f};
    float intensity = 1.0f;
    glm::vec3 color{1.0f};
    uint32_t type = GpuLightType::Point;
    float innerCone = 0.0f;
    float outerCone = 0.785398163f;
    // owning entity, absolute: shifts down on unload like every entity id
    uint32_t instanceIndex = 0;
    float pad0 = 0.0f;
};
static_assert(sizeof(GpuLight) == 64, "GpuLight must stay 64 B");

// World-space light written on async compute by light_world.slang (112 B, 16-byte aligned).
// Layout in buffer: [0..punctualLocal) = point/spot, [punctualLocal..localCount) = emissive triangles,
// [localCount..localCount+infiniteCount) = directional (+ fallback sun).
struct alignas(16) GpuWorldLight
{
    glm::vec3 position{0.0f}; // punctual: world pos; triangle: world v0
    float range = 0.0f; // punctual: range; triangle: world area (m^2)
    glm::vec3 direction{0.0f, -1.0f, 0.0f}; // punctual: emission dir; triangle: edge1 (w1 - w0)
    float intensity = 1.0f; // punctual: intensity; triangle: unused (flux holds total radiant power)
    glm::vec3 color{1.0f}; // punctual: color; triangle: emissiveFactor (emissiveStrength pre-folded)
    uint32_t type = GpuLightType::Point;
    float cosInner = 1.0f; // spot: cos(innerCone); directional: angular radius (radians)
    float cosOuter = 0.70710678f; // spot: cos(outerCone)
    uint32_t flags = 0; // GpuWorldLightFlag bits
    float flux = 0.0f; // total emitted radiant power (M6.3 light_pdf_mips / Power-RIS)
    glm::vec3 edge2{0.0f}; // triangle: edge2 (w2 - w0)
    uint32_t emissiveTex = kNoneIndex; // triangle: emissive texture heap index (kNoneIndex if untextured)
    glm::vec2 uv0{0.0f}; // triangle: pre-transformed emissive UV at v0
    glm::vec2 uv1{0.0f}; // triangle: pre-transformed emissive UV at v1
    glm::vec2 uv2{0.0f}; // triangle: pre-transformed emissive UV at v2
    uint32_t emissiveSamp = kNoneIndex; // triangle: emissive sampler heap index
    uint32_t pad0 = 0;
};
static_assert(sizeof(GpuWorldLight) == 112, "GpuWorldLight must stay 112 B");
static_assert(offsetof(GpuWorldLight, direction) == 16);
static_assert(offsetof(GpuWorldLight, color) == 32);
static_assert(offsetof(GpuWorldLight, cosInner) == 48);
static_assert(offsetof(GpuWorldLight, edge2) == 64);
static_assert(offsetof(GpuWorldLight, uv0) == 80);
static_assert(offsetof(GpuWorldLight, uv2) == 96);

// Compact model-relative emissive triangle extracted at model load (16 B, DeviceOnly).
struct GpuEmissiveTriangle
{
    uint32_t v0 = 0;
    uint32_t v1 = 0;
    uint32_t v2 = 0;
    uint32_t materialId = 0; // absolute row in GpuFrameRoot::materials
};
static_assert(sizeof(GpuEmissiveTriangle) == 16);

// Per-(entity, node, emissive-primitive) expansion descriptor consumed by light_world.slang (32 B).
struct GpuEmissiveLightBatch
{
    uint32_t entityIndex = 0;
    uint32_t modelIndex = 0;
    uint32_t nodeIndex = 0; // model-relative node index
    uint32_t firstEmissiveTri = 0; // model-relative offset in model.emissiveTriangles
    uint32_t triCount = 0;
    uint32_t firstWorldLight = 0; // offset within the emissive subrange [0 .. emissiveCount)
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(GpuEmissiveLightBatch) == 32);

namespace LightPresampleMode
{
    inline constexpr uint32_t Uniform = 0;
    inline constexpr uint32_t PowerRis = 1;
    inline constexpr uint32_t RegirRis = 2;
} // namespace LightPresampleMode

// Per-frame presampled light parameters consumed by RTXDI direct & bounce NEE (64 B, 16-byte aligned).
struct alignas(16) GpuLightPresampleParams
{
    vk::DeviceAddress risBuffer = 0; // uint2[risBufferCapacity] (Power_RIS tiles + optional ReGIR cells)
    vk::DeviceAddress regirParams = 0; // ReGIR_Parameters* (0 when ReGIR inactive)
    uint32_t risBufferCapacity = 0;
    uint32_t localLightSamplingMode = LightPresampleMode::Uniform;
    uint32_t localLightCount = 0; // [0 .. localLightCount) local; [localLightCount .. totalLightCount) infinite
    uint32_t totalLightCount = 0;
    uint32_t localRisBufferOffset = 0;
    uint32_t localRisTileSize = 0;
    uint32_t localRisTileCount = 0;
    uint32_t pdfTextureSampled = kNoneIndex; // sampled heap index of local light PDF mip texture
    uint32_t pdfTopMip = 0; // mip level of 1x1 top texel (avgFlux)
    uint32_t pdfTexelCount = 0; // pdfWidth * pdfHeight (totalLocalFlux = topMipVal * pdfTexelCount)
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(GpuLightPresampleParams) == 64);
static_assert(offsetof(GpuLightPresampleParams, risBufferCapacity) == 16);
static_assert(offsetof(GpuLightPresampleParams, localRisBufferOffset) == 32);
static_assert(offsetof(GpuLightPresampleParams, pdfTopMip) == 48);

namespace AuxOwnerKind
{
    inline constexpr uint32_t Model = 0;
    inline constexpr uint32_t Asset = 1;
    inline constexpr uint32_t Mesh = 2;
    inline constexpr uint32_t Primitive = 3;
    inline constexpr uint32_t Material = 4;
    inline constexpr uint32_t Sampler = 5;
    inline constexpr uint32_t Texture = 6;
    inline constexpr uint32_t Image = 7;
    inline constexpr uint32_t Light = 8;
} // namespace AuxOwnerKind

struct AuxBlob
{
    uint32_t ownerKind = 0;
    uint32_t ownerIndex = 0;
    std::string extrasJson;
    std::vector<std::pair<std::string, std::string>> extensions;
};


struct alignas(16) GpuCameraData
{
    // Primary Matrices
    glm::mat4 view;
    glm::mat4 proj;
    glm::mat4 viewProj;

    // Inverses (for ray tracing, deferred depth reconstruction, world-space position calculation)
    glm::mat4 invView;
    glm::mat4 invProj;
    glm::mat4 invViewProj;

    // Temporal (for Motion Vectors / TAA / ReSTIR previous-frame world reconstruction)
    glm::mat4 prevViewProj;
    glm::mat4 prevInvView;
    glm::mat4 prevInvProj;

    // Position & View Parameters
    glm::vec3 cameraPos; // World-space camera position (for specular/lighting calculations)
    float nearZ; // Near clipping plane

    glm::vec3 prevCameraPos; // Previous-frame world-space camera position
    float prevNearZ;

    glm::vec2 renderTargetSize; // Width, Height in pixels
    glm::vec2 invRenderTargetSize; // 1.0 / Width, 1.0 / Height

    glm::vec2 jitterOffset; // TAA/DLSS subpixel jitter offset in [-0.5, +0.5] px
    float farZ; // Far clipping plane
    float frameDeltaTime; // Delta time in seconds
    glm::vec4 cameraParams; // reserved

    // Jittered projection matrices (raster + primary barycentrics + RT primary-hit reconstruction)
    glm::mat4 jitteredProj;
    glm::mat4 jitteredViewProj;
    glm::mat4 jitteredInvProj;
    glm::mat4 prevJitteredInvProj;
    glm::vec2 prevJitterOffset;
    glm::vec2 padJitter;
};
static_assert(sizeof(GpuCameraData) == 928);
static_assert(offsetof(GpuCameraData, prevViewProj) == 384);
static_assert(offsetof(GpuCameraData, prevInvView) == 448);
static_assert(offsetof(GpuCameraData, prevInvProj) == 512);
static_assert(offsetof(GpuCameraData, cameraPos) == 576);
static_assert(offsetof(GpuCameraData, prevCameraPos) == 592);
static_assert(offsetof(GpuCameraData, renderTargetSize) == 608);
static_assert(offsetof(GpuCameraData, cameraParams) == 640);
static_assert(offsetof(GpuCameraData, jitteredProj) == 656);
static_assert(offsetof(GpuCameraData, jitteredViewProj) == 720);
static_assert(offsetof(GpuCameraData, jitteredInvProj) == 784);
static_assert(offsetof(GpuCameraData, prevJitteredInvProj) == 848);
static_assert(offsetof(GpuCameraData, prevJitterOffset) == 912);

// one row per entity in the per-frame instance buffer
struct alignas(16) GpuObjectUB
{
    glm::mat4 modelMatrix;
    // previous frame, for motion vectors
    glm::mat4 prevModelMatrix;
    // world space: xyz = center, w = radius
    glm::vec4 boundingSphere;
    // row in GpuFrameRoot::models
    uint32_t modelIndex;
    uint32_t instanceFlags;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(GpuObjectUB) == 160);
static_assert(offsetof(GpuObjectUB, modelIndex) == 144);

// GpuModel::attributeMask bits
namespace GpuModelAttribute
{
    inline constexpr uint32_t Normals = 1u << 0;
    inline constexpr uint32_t Tangents = 1u << 1;
    inline constexpr uint32_t Uv0 = 1u << 2;
    inline constexpr uint32_t Uv1 = 1u << 3;
    inline constexpr uint32_t Colors = 1u << 4;
    inline constexpr uint32_t Indices = 1u << 5;
    inline constexpr uint32_t Uv0Float32 = 1u << 6; // uv0 stored as float2 (8 B) instead of packed half2 (4 B)
    inline constexpr uint32_t Uv1Float32 = 1u << 7; // uv1 stored as float2 (8 B) instead of packed half2 (4 B)
} // namespace GpuModelAttribute

// slice addresses of one loaded model; data inside a slice is model-relative. 0 = stream absent
struct GpuModel
{
    vk::DeviceAddress positions = 0; // float3[vertexCount] (12 B, direct CLAS input)
    vk::DeviceAddress meshlets = 0; // GpuMeshletDesc[] (32 B)
    vk::DeviceAddress meshletVertices = 0; // uint32_t[]
    vk::DeviceAddress meshletTriangles = 0; // uint8_t[]
    vk::DeviceAddress meshletBounds = 0; // GpuMeshletBounds[] (32 B)
    vk::DeviceAddress meshletGroups = 0; // GpuMeshletGroup[] (32 B)
    vk::DeviceAddress normals = 0; // uint32_t oct16[] (4 B)
    vk::DeviceAddress tangents = 0; // uint32_t oct16+sign[] (4 B)
    vk::DeviceAddress uv0 = 0; // uint32_t half2[] (4 B) or float2[] (8 B) when Uv0Float32
    vk::DeviceAddress uv1 = 0; // uint32_t half2[] (4 B) or float2[] (8 B) when Uv1Float32
    vk::DeviceAddress colors = 0; // uint32_t unorm8x4[] (4 B, optional)
    vk::DeviceAddress indices = 0; // uint32_t[]
    vk::DeviceAddress nodes = 0; // GpuNode[nodeCount]
    vk::DeviceAddress emissiveTriangles = 0; // GpuEmissiveTriangle[emissiveTriangleCount]
    uint32_t attributeMask = 0;
    uint32_t nodeCount = 0;
    uint32_t meshletGroupCount = 0;
    uint32_t firstPrimitive = 0; // absolute first row in GpuFrameRoot::primitives
    uint32_t emissiveTriangleCount = 0;
    uint32_t padModel = 0;
};
static_assert(sizeof(GpuModel) == 136);
static_assert(offsetof(GpuModel, meshletBounds) == 32);
static_assert(offsetof(GpuModel, meshletGroups) == 40);
static_assert(offsetof(GpuModel, uv0) == 64);
static_assert(offsetof(GpuModel, emissiveTriangles) == 104);
static_assert(offsetof(GpuModel, attributeMask) == 112);

// per-frame debug visualization state packed into GpuFrameRoot; matches shaders/types.slang GpuDebugView
struct GpuDebugView
{
    uint32_t mode = 0; // DebugView id (0 = Lit)
    uint32_t flags = 0; // kDebugFlag* bits + DebugViewChannel in bits [4..7]
    float scale = 1.0f; // exposure / range / motion-vector / heatmap multiplier
    uint32_t param = 0; // view-specific index (mip level, bounce, cascade)
};
static_assert(sizeof(GpuDebugView) == 16);
static_assert(offsetof(GpuDebugView, mode) == 0);
static_assert(offsetof(GpuDebugView, flags) == 4);
static_assert(offsetof(GpuDebugView, scale) == 8);
static_assert(offsetof(GpuDebugView, param) == 12);

// Render-resolution guide & composite image heap indices (112 B, mirrors shaders/types.slang GpuTargets).
struct alignas(16) GpuTargets
{
    uint32_t normalRoughnessStorage = kNoneIndex;
    uint32_t diffuseAlbedoStorage = kNoneIndex;
    uint32_t specAlbedoStorage = kNoneIndex;
    uint32_t emissiveStorage = kNoneIndex;
    uint32_t motionStorage = kNoneIndex;
    uint32_t surfaceStorage = kNoneIndex;
    uint32_t resolvedColorStorage = kNoneIndex;
    uint32_t visBufferSampled = kNoneIndex;

    uint32_t depthSampled = kNoneIndex;
    uint32_t normalRoughnessSampled = kNoneIndex;
    uint32_t diffuseAlbedoSampled = kNoneIndex;
    uint32_t specAlbedoSampled = kNoneIndex;
    uint32_t emissiveSampled = kNoneIndex;
    uint32_t motionSampled = kNoneIndex;
    uint32_t surfaceSampled = kNoneIndex;
    uint32_t resolvedColorSampled = kNoneIndex;

    uint32_t prevNormalRoughnessSampled = kNoneIndex;
    uint32_t prevDiffuseAlbedoSampled = kNoneIndex;
    uint32_t prevSpecAlbedoSampled = kNoneIndex;
    uint32_t prevEmissiveSampled = kNoneIndex;
    uint32_t prevMotionSampled = kNoneIndex;
    uint32_t prevSurfaceSampled = kNoneIndex;

    uint32_t renderWidth = 0;
    uint32_t renderHeight = 0;
    uint32_t displayWidth = 0;
    uint32_t displayHeight = 0;
    float mipLodBias = 0.0f;
    uint32_t denoisedColorSampled = kNoneIndex;
    uint32_t noisyColorSampled = kNoneIndex;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
    uint32_t pad2 = 0;
};
static_assert(sizeof(GpuTargets) == 128);
static_assert(offsetof(GpuTargets, depthSampled) == 32);
static_assert(offsetof(GpuTargets, prevNormalRoughnessSampled) == 64);
static_assert(offsetof(GpuTargets, renderWidth) == 88);
static_assert(offsetof(GpuTargets, mipLodBias) == 104);
static_assert(offsetof(GpuTargets, denoisedColorSampled) == 108);
static_assert(offsetof(GpuTargets, noisyColorSampled) == 112);

// GPU auto-exposure state written by auto_exposure.slang and read by composite.slang (32 B).
struct alignas(16) GpuExposure
{
    float exposure = 1.0f;
    float avgLuminance = 0.18f;
    float targetExposure = 1.0f;
    float adaptedLogLum = -2.473931f; // log2(0.18)
    uint32_t validPixelCount = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
    uint32_t pad2 = 0;
};
static_assert(sizeof(GpuExposure) == 32);
static_assert(offsetof(GpuExposure, exposure) == 0);
static_assert(offsetof(GpuExposure, avgLuminance) == 4);
static_assert(offsetof(GpuExposure, targetExposure) == 8);
static_assert(offsetof(GpuExposure, adaptedLogLum) == 12);
static_assert(offsetof(GpuExposure, validPixelCount) == 16);

// per-frame entry point for every shader: the only address the push data carries
struct GpuFrameRoot
{
    vk::DeviceAddress camera = 0;
    // GpuObjectUB[entity]
    vk::DeviceAddress instances = 0;
    // GpuModel[model]
    vk::DeviceAddress models = 0;
    // GpuPrimitive[], absolute rows
    vk::DeviceAddress primitives = 0;
    // whole GpuMaterial[] buffer, shared by all models; GpuPrimitive::materialId indexes it
    vk::DeviceAddress materials = 0;
    // sparse GpuMaterialExtension[] buffer, indexed by GpuMaterial::extensionIndex
    vk::DeviceAddress pbrExtensions = 0;
    vk::DeviceAddress lights = 0;
    // raw acceleration structure address, 0 until RT exists
    vk::DeviceAddress tlas = 0;
    // GpuNodeInstance[nodeInstanceCount] of this frame slot
    vk::DeviceAddress nodeInstances = 0;
    // GpuTargets block holding render/guide/history heap indices and extents
    vk::DeviceAddress targets = 0;
    // GpuVisibleMeshlet[] written by GPU culling (0 when culling is inactive)
    vk::DeviceAddress visibleMeshlets = 0;
    // GpuRayInstance[rayInstanceCount] written on GPU alongside PTLAS ops (0 when no RT instances)
    vk::DeviceAddress rayInstances = 0;
    // GpuExposure in DeviceOnly memory written by auto_exposure.slang (0 when post-processing is inactive)
    vk::DeviceAddress exposureBuffer = 0;
    uint32_t lightCount = 0;
    uint32_t instanceCount = 0;
    uint32_t primitiveCount = 0;
    uint32_t nodeInstanceCount = 0;
    uint32_t rayInstanceCount = 0;
    uint32_t frameIndex = 0;
    GpuDebugView debugView{};
};
static_assert(sizeof(GpuFrameRoot) == 144);
static_assert(offsetof(GpuFrameRoot, targets) == 72);
static_assert(offsetof(GpuFrameRoot, visibleMeshlets) == 80);
static_assert(offsetof(GpuFrameRoot, rayInstances) == 88);
static_assert(offsetof(GpuFrameRoot, exposureBuffer) == 96);
static_assert(offsetof(GpuFrameRoot, lightCount) == 104);
static_assert(offsetof(GpuFrameRoot, rayInstanceCount) == 120);
static_assert(offsetof(GpuFrameRoot, frameIndex) == 124);
static_assert(offsetof(GpuFrameRoot, debugView) == 128);
