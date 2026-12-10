#pragma once

#include "pbr.hpp"

#include <array>
#include <string>
#include <utility>
#include <vector>

struct TextureAsset {
    vk::raii::Image textureImage = nullptr;
    vk::raii::ImageView textureImageView = nullptr;
    VmaAllocation textureImageMemory = nullptr;
    uint32_t descriptorHeapIndex = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};


// Tight packing: pos@0, color@12, texCoord@24, sizeof==32 (glm). Mesh BDA path requires
// device scalarBlockLayout + slangc -fvk-use-scalar-layout so SPIR-V matches this layout.
struct GpuVertex
{
    glm::vec3 pos;
    glm::vec3 color;
    glm::vec2 texCoord;

    bool operator==(const GpuVertex& other) const
    {
        return pos == other.pos && color == other.color && texCoord == other.texCoord;
    }
};
static_assert(sizeof(GpuVertex) == 32, "GpuVertex must stay 32 B for mesh BDA / scalar layout");
static_assert(offsetof(GpuVertex, color) == 12);
static_assert(offsetof(GpuVertex, texCoord) == 24);


// GPU-friendly meshlet header (CPU layout matches mesh.slang GpuMeshletDesc / SSBO).
struct alignas(16) GpuMeshletDesc
{
    uint32_t vertexOffset = 0; // into meshletVertices
    uint32_t triangleOffset = 0; // into meshletTriangles (first corner index)
    uint32_t vertexCount = 0;
    uint32_t triangleCount = 0;
    glm::vec4 boundingSphere{0.0f}; // xyz = center, w = radius (object space)
};
static_assert(sizeof(GpuMeshletDesc) == 32, "GpuMeshletDesc must match mesh.slang (4x uint + float4, 32 B)");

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
struct GpuPrimitive
{
    uint32_t firstMeshlet = 0;
    uint32_t meshletCount = 0;
    // absolute row of the shared material table; kNoneIndex selects the default material, row 0
    uint32_t materialId = kNoneIndex;
    uint32_t firstVertex = 0;
    uint32_t vertexCount = 0;
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
};
static_assert(sizeof(GpuPrimitive) == 28);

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
    uint32_t flags = 0;     // NodeFlag
};
static_assert(sizeof(GpuNodeInstance) == 160);
static_assert(offsetof(GpuNodeInstance, entityIndex) == 144);

// one draw: a meshlet batch of one primitive placed by one node instance; written by DGC fill, later by culling
struct GpuDrawRecord
{
    uint32_t nodeInstanceIndex = 0;
    uint32_t primitiveIndex = 0; // absolute row of GpuFrameRoot.primitives
    uint32_t meshletOffset = 0;  // first meshlet of the batch, relative to the primitive
    uint32_t pad0 = 0;
};
static_assert(sizeof(GpuDrawRecord) == 16);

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

// folded LightDef + LightInstance for the light SSBO (RT/PT later).
// model space; shaders move it to world space with instances[instanceIndex].modelMatrix
struct alignas(16) GpuLight
{
    glm::vec3 position{0.0f};
    float range = 0.0f;
    glm::vec3 direction{0.0f, 0.0f, -1.0f};
    float intensity = 1.0f;
    glm::vec3 color{1.0f};
    uint32_t type = 1;
    float innerCone = 0.0f;
    float outerCone = 0.785398163f;
    // owning entity, absolute: shifts down on unload like every entity id
    uint32_t instanceIndex = 0;
    float pad0 = 0.0f;
};
static_assert(sizeof(GpuLight) == 64, "GpuLight must stay 64 B");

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


struct alignas(16) GpuCameraData {
    // Primary Matrices
    glm::mat4 view;
    glm::mat4 proj;
    glm::mat4 viewProj;

    // Inverses (for ray tracing, deferred depth reconstruction, world-space position calculation)
    glm::mat4 invView;
    glm::mat4 invProj;
    glm::mat4 invViewProj;

    // Temporal (for Motion Vectors / TAA / Velocity Buffers)
    glm::mat4 prevViewProj;

    // Position & View Parameters
    glm::vec3 cameraPos;       // World-space camera position (for specular/lighting calculations)
    float nearZ;               // Near clipping plane

    glm::vec2 renderTargetSize;// Width, Height in pixels
    glm::vec2 invRenderTargetSize; // 1.0 / Width, 1.0 / Height

    glm::vec2 jitterOffset;    // TAA subpixel jitter offset
    float farZ;                // Far clipping plane
    float frameDeltaTime;      // Delta time in seconds
    glm::vec4 cameraParams; // reserved
};
static_assert(sizeof(GpuCameraData) == 512);
static_assert(offsetof(GpuCameraData, prevViewProj) == 384);
static_assert(offsetof(GpuCameraData, cameraPos) == 448);
static_assert(offsetof(GpuCameraData, renderTargetSize) == 464);
static_assert(offsetof(GpuCameraData, cameraParams) == 496);

// one row per entity in the per-frame instance buffer
struct alignas(16) GpuObjectUB {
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
    inline constexpr uint32_t Uv1 = 1u << 2;
    inline constexpr uint32_t Indices = 1u << 3;
} // namespace GpuModelAttribute

// slice addresses of one loaded model; data inside a slice is model-relative. 0 = stream absent
struct GpuModel
{
    vk::DeviceAddress vertices = 0;
    vk::DeviceAddress meshlets = 0;
    vk::DeviceAddress meshletVertices = 0;
    vk::DeviceAddress meshletTriangles = 0;
    vk::DeviceAddress normals = 0;
    vk::DeviceAddress tangents = 0;
    vk::DeviceAddress uv1 = 0;
    vk::DeviceAddress indices = 0;
    vk::DeviceAddress nodes = 0;
    uint32_t attributeMask = 0;
    uint32_t nodeCount = 0;
};
static_assert(sizeof(GpuModel) == 80);
static_assert(offsetof(GpuModel, attributeMask) == 72);

// per-frame debug visualization state packed into GpuFrameRoot; matches shaders/types.slang GpuDebugView
struct GpuDebugView
{
    uint32_t mode = 0;  // DebugView id (0 = Lit)
    uint32_t flags = 0; // kDebugFlag* bits + DebugViewChannel in bits [4..7]
    float scale = 1.0f; // exposure / range / motion-vector / heatmap multiplier
    uint32_t param = 0; // view-specific index (mip level, bounce, cascade)
};
static_assert(sizeof(GpuDebugView) == 16);
static_assert(offsetof(GpuDebugView, mode) == 0);
static_assert(offsetof(GpuDebugView, flags) == 4);
static_assert(offsetof(GpuDebugView, scale) == 8);
static_assert(offsetof(GpuDebugView, param) == 12);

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
    // GpuDrawRecord[drawRecordCount] of this frame slot; MeshPushData::drawIndex indexes it
    vk::DeviceAddress drawRecords = 0;
    uint32_t lightCount = 0;
    uint32_t instanceCount = 0;
    uint32_t primitiveCount = 0;
    uint32_t nodeInstanceCount = 0;
    uint32_t drawRecordCount = 0;
    uint32_t pad0 = 0;
    GpuDebugView debugView{};
};
static_assert(sizeof(GpuFrameRoot) == 120);
static_assert(offsetof(GpuFrameRoot, lightCount) == 80);
static_assert(offsetof(GpuFrameRoot, debugView) == 104);


struct HardwareCapabilities
{
    // Core/core-promoted properties
    vk::PhysicalDeviceProperties2 properties2;
    vk::PhysicalDeviceVulkan11Properties vulkan11;
    vk::PhysicalDeviceVulkan12Properties vulkan12;
    vk::PhysicalDeviceVulkan13Properties vulkan13;
    vk::PhysicalDeviceVulkan14Properties vulkan14;

    // Extension / advanced properties
    vk::PhysicalDeviceDescriptorHeapPropertiesEXT descriptorHeap;
    vk::PhysicalDeviceDescriptorIndexingPropertiesEXT descriptorIndexing;
    vk::PhysicalDeviceMeshShaderPropertiesEXT meshShader;
    vk::PhysicalDeviceDeviceGeneratedCommandsPropertiesEXT deviceGeneratedCommands;
    vk::PhysicalDeviceMemoryDecompressionPropertiesEXT memoryDecompression;
    vk::PhysicalDeviceHostImageCopyPropertiesEXT hostImageCopy;
    std::vector<vk::ImageLayout> hostImageCopySrcLayouts;
    std::vector<vk::ImageLayout> hostImageCopyDstLayouts;
    vk::PhysicalDeviceTexelBufferAlignmentPropertiesEXT texelBufferAlignment;

    // KHR / NV properties
    vk::PhysicalDeviceAccelerationStructurePropertiesKHR accelerationStructure;
    vk::PhysicalDeviceDepthStencilResolveProperties depthStencilResolve;
    vk::PhysicalDeviceDriverProperties driverProperties;
    vk::PhysicalDeviceMaintenance3Properties maintenance3;
    vk::PhysicalDeviceMaintenance4Properties maintenance4;
    vk::PhysicalDeviceMaintenance5Properties maintenance5;
    vk::PhysicalDeviceMaintenance6Properties maintenance6;
    vk::PhysicalDeviceMaintenance7PropertiesKHR maintenance7;
    vk::PhysicalDeviceMaintenance9PropertiesKHR maintenance9;
    vk::PhysicalDeviceMaintenance10PropertiesKHR maintenance10;
    vk::PhysicalDeviceRayTracingPipelinePropertiesKHR rayTracingPipeline;
    vk::PhysicalDeviceClusterAccelerationStructurePropertiesNV clusterAccelerationStructure;
    vk::PhysicalDevicePartitionedAccelerationStructurePropertiesNV partitionedAccelerationStructure;

    // driver-gated extensions: enabled automatically when supported by the installed driver
    bool hasComputeOccupancyPriority = false;
    bool hasCooperativeVector = false;
    bool hasBinaryImport = false;
    bool hasMaintenance11 = false;
};
