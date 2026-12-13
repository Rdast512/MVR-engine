#ifndef ENGINE_TYPES_SLANG
#define ENGINE_TYPES_SLANG

// scalar layout: must match src/core/types.hpp + MeshPushData (slangc -fvk-use-scalar-layout)

static const uint kNoneIndex = 0xffffffffu;
static const uint kMaxMeshletVertices = 64;
static const uint kMaxMeshletTriangles = 126;
static const uint kGroupSize = 32;

struct GpuCameraData
{
    float4x4 view;
    float4x4 proj;
    float4x4 viewProj;

    float4x4 invView;
    float4x4 invProj;
    float4x4 invViewProj;

    float4x4 prevViewProj;
    float4x4 prevInvView;
    float4x4 prevInvProj;

    float3 cameraPos;
    float nearZ;

    float3 prevCameraPos;
    float prevNearZ;

    float2 renderTargetSize;
    float2 invRenderTargetSize;

    float2 jitterOffset;
    float farZ;
    float frameDeltaTime;

    float4 cameraParams;

    float4x4 jitteredProj;
    float4x4 jitteredViewProj;
    float4x4 jitteredInvProj;
    float4x4 prevJitteredInvProj;
    float2 prevJitterOffset;
    float2 padJitter;
};

struct GpuObjectUB
{
    float4x4 modelMatrix;
    float4x4 prevModelMatrix;

    float4 boundingSphere;

    uint modelIndex;
    uint instanceFlags;
    uint pad0;
    uint pad1;
};

// slice addresses of one model; data inside a slice is model-relative
// GpuModel.attributeMask bits; must match GpuModelAttribute in src/core/types.hpp
static const uint kModelAttrNormals    = 1u << 0;
static const uint kModelAttrTangents   = 1u << 1;
static const uint kModelAttrUv0        = 1u << 2;
static const uint kModelAttrUv1        = 1u << 3;
static const uint kModelAttrColors     = 1u << 4;
static const uint kModelAttrIndices    = 1u << 5;
static const uint kModelAttrUv0Float32 = 1u << 6;
static const uint kModelAttrUv1Float32 = 1u << 7;

struct GpuModel
{
    uint64_t positions;        // float3[] (12 B)
    uint64_t meshlets;         // GpuMeshletDesc[] (32 B)
    uint64_t meshletVertices;  // uint[]
    uint64_t meshletTriangles; // uint8_t[]
    uint64_t meshletBounds;    // GpuMeshletBounds[] (32 B)
    uint64_t meshletGroups;    // GpuMeshletGroup[] (32 B)
    uint64_t normals;          // uint oct16[] (4 B)
    uint64_t tangents;         // uint oct16+sign[] (4 B)
    uint64_t uv0;              // uint half2[] or float2[] if kModelAttrUv0Float32
    uint64_t uv1;              // uint half2[] or float2[] if kModelAttrUv1Float32
    uint64_t colors;           // uint unorm8x4[] (4 B, optional)
    uint64_t indices;           // uint[]
    uint64_t nodes;             // GpuNode[nodeCount]
    uint64_t emissiveTriangles; // GpuEmissiveTriangle[emissiveTriangleCount]
    uint attributeMask;
    uint nodeCount;
    uint meshletGroupCount;
    uint firstPrimitive;
    uint emissiveTriangleCount;
    uint padModel;
};

static const uint kNodeFlagFlipWinding = 1u;

// GpuDebugView.mode; must match enum class DebugView in src/render/debug_view.hpp
static const uint kDebugViewLit                  = 0u;
// geometry
static const uint kDebugViewMeshlets             = 1u;
static const uint kDebugViewTriangles            = 2u;
static const uint kDebugViewPrimitives           = 3u;
static const uint kDebugViewNodeInstances        = 4u;
// culling
static const uint kDebugViewHiZPyramid           = 5u;
static const uint kDebugViewClusterLod           = 6u;
// material / g-buffer
static const uint kDebugViewBaseColor            = 7u;
static const uint kDebugViewWorldNormals         = 8u;
static const uint kDebugViewMetallicRoughness    = 9u;
static const uint kDebugViewEmissive             = 10u;
static const uint kDebugViewDepth                = 11u;
// ray tracing
static const uint kDebugViewRtDirect             = 12u;
static const uint kDebugViewRtIndirect           = 13u;
static const uint kDebugViewRtHitDistance        = 14u;
static const uint kDebugViewRtRayHeatmap         = 15u;
static const uint kDebugViewRtClusters           = 16u;
// global illumination
static const uint kDebugViewSharcCache           = 17u;
static const uint kDebugViewNrcCache             = 18u;
// upscaling / dlss-rr
static const uint kDebugViewDlssInput            = 19u;
static const uint kDebugViewDlssMotionVectors    = 20u;
static const uint kDebugViewDlssDiffuseAlbedo    = 21u;
static const uint kDebugViewDlssSpecularAlbedo   = 22u;
static const uint kDebugViewDlssNormalsRoughness = 23u;

// GpuDebugView.flags; must match DebugViewFlag / DebugViewChannel in src/render/debug_view.hpp
static const uint kDebugFlagEdges        = 1u << 0;
static const uint kDebugFlagRemapSigned  = 1u << 1;
static const uint kDebugChannelShift     = 4u;
static const uint kDebugChannelMask      = 0xfu;

static const uint kDebugChannelRgb       = 0u;
static const uint kDebugChannelR         = 1u;
static const uint kDebugChannelG         = 2u;
static const uint kDebugChannelB         = 3u;
static const uint kDebugChannelA         = 4u;
static const uint kDebugChannelLuma      = 5u;

// per-frame debug visualization state, matches GpuDebugView in src/core/types.hpp
struct GpuDebugView
{
    uint mode;
    uint flags;
    float scale;
    uint param;
};

// one mesh placement inside its model, model-relative
struct GpuNode
{
    float4 localToModel[3]; // affine rows
    float4 boundingSphere;  // model space
    uint firstPrimitive;
    uint primitiveCount;
    uint flags;
    uint pad0;
};

// one entity x node, transforms precomputed per frame
struct GpuNodeInstance
{
    float4x4 worldMatrix;
    float4x4 prevWorldMatrix;
    float4 boundingSphere; // world space
    uint entityIndex;
    uint modelIndex;
    uint nodeIndex;
    uint flags;
};

struct GpuNodeInstanceLink
{
    uint entityIndex;
    uint modelIndex;
    uint nodeIndex;
    uint pad0;
};

struct GpuVisibleMeshlet
{
    uint nodeInstanceIndex;
    uint meshletRow; // model-relative index into GpuModel.meshlets / meshletBounds
};

struct GpuGroupWork
{
    uint nodeInstanceIndex;
    uint groupRow; // model-relative index into GpuModel.meshletGroups
};

struct GpuGroupReject
{
    uint nodeInstanceIndex;
    uint groupRow;
    uint clusterMask;
    uint pad0;
};

struct GpuDrawRecord
{
    uint nodeInstanceIndex;
    uint primitiveIndex; // absolute row of GpuFrameRoot.primitives
    uint meshletOffset;  // relative to the primitive
    uint pad0;
};

// GpuRayInstance.flags bits; must match GpuRayInstanceFlag in src/core/types.hpp
static const uint kRayInstanceFlagActive      = 1u << 0;
static const uint kRayInstanceFlagOpaque      = 1u << 1;
static const uint kRayInstanceFlagAlphaMask   = 1u << 2;
static const uint kRayInstanceFlagDoubleSided = 1u << 3;
static const uint kRayInstanceFlagFlipWinding = 1u << 4;

// GPU-written metadata row per PTLAS instance (16 B); indexed by CommittedInstanceIndex()
struct GpuRayInstance
{
    uint nodeInstanceIndex;
    uint primitiveIndex;
    uint partitionIndex;
    uint flags;
};

// GpuPrimitive.blasFlags bits; must match GpuPrimitiveBlasFlag in src/core/types.hpp
static const uint kPrimBlasFlagOpaque      = 1u << 0;
static const uint kPrimBlasFlagAlphaMask   = 1u << 1;
static const uint kPrimBlasFlagDoubleSided = 1u << 2;

// values are relative to the owning model's slices (48 B)
struct GpuPrimitive
{
    uint firstMeshlet;
    uint meshletCount;
    uint firstGroup;
    uint groupCount;
    uint materialId; // absolute row of GpuFrameRoot.materials, kNoneIndex = default material (row 0)
    uint firstVertex;
    uint vertexCount;
    uint firstIndex;
    uint indexCount;
    uint blasFlags;
    uint64_t blasDeviceAddress;
};

struct GpuMeshletDesc
{
    uint vertexOffset;
    uint triangleOffset;
    uint vertexCount;
    uint triangleCount;
    float4 boundingSphere;
};

// Packed flag bits in GpuMeshletBounds.primitiveLocalIndex; must match GpuMeshletBoundFlag in src/core/types.hpp
static const uint kMeshletBoundPrimMask        = 0x3fffffffu;
static const uint kMeshletBoundFlagDoubleSided = 1u << 30;
static const uint kMeshletBoundFlagAlphaTested = 1u << 31;

struct GpuMeshletBounds
{
    float3 aabbMin;
    uint primitiveLocalIndex; // low 30 bits = primitive index; bits 30..31 = kMeshletBoundFlag*
    float3 aabbMax;
    uint coneAxisCutoff; // 4x snorm8: coneAxis.xyz + coneCutoff (cutoff >= 127 disables cull)
};

struct GpuMeshletGroup
{
    float3 aabbMin;
    uint firstMeshlet;
    float3 aabbMax;
    uint meshletCount; // <= 32
};

// GpuMaterial.flags; must match GpuMaterialFlag in src/core/pbr.hpp
static const uint kMaterialFlagAlphaOpaque = 0u;
static const uint kMaterialFlagAlphaMask = 1u;
static const uint kMaterialFlagAlphaBlend = 2u;
static const uint kMaterialFlagAlphaModeMask = 3u;
static const uint kMaterialFlagDoubleSided = 1u << 2;
static const uint kMaterialFlagUnlit = 1u << 3;
static const uint kMaterialFlagSpecularGlossiness = 1u << 4;
static const uint kMaterialUvSlotCount = 5;

// GpuMaterialExtension.flags; must match MaterialExtFlag in src/core/pbr.hpp
static const uint kMaterialExtFlagUnlit = 1u << 0;
static const uint kMaterialExtFlagClearcoat = 1u << 1;
static const uint kMaterialExtFlagSheen = 1u << 2;
static const uint kMaterialExtFlagTransmission = 1u << 3;
static const uint kMaterialExtFlagVolume = 1u << 4;
static const uint kMaterialExtFlagIor = 1u << 5;
static const uint kMaterialExtFlagSpecular = 1u << 6;
static const uint kMaterialExtFlagIridescence = 1u << 7;
static const uint kMaterialExtFlagAnisotropy = 1u << 8;
static const uint kMaterialExtFlagEmissiveStrength = 1u << 9;
static const uint kMaterialExtFlagDispersion = 1u << 10;
static const uint kMaterialExtFlagDiffuseTransmission = 1u << 11;
static const uint kMaterialExtFlagUvTransformBaseColor = 1u << 12;
static const uint kMaterialExtFlagUvTransformMetalRough = 1u << 13;
static const uint kMaterialExtFlagUvTransformNormal = 1u << 14;
static const uint kMaterialExtFlagUvTransformOcclusion = 1u << 15;
static const uint kMaterialExtFlagUvTransformEmissive = 1u << 16;

// GpuTextureRef.uvAndFlags bit layout; must match src/core/pbr.hpp
static const uint kTextureRefUvMask = 0xffu;
static const uint kTextureRefFlagUvTransform = 1u << 8;

struct GpuUvMatrix
{
    float3 row0;
    float3 row1;
};

struct GpuMaterial
{
    float4 baseColorFactor;
    float3 emissiveFactor;
    float metallicFactor;
    float roughnessFactor;
    float normalScale;
    float occlusionStrength;
    float alphaCutoff;
    uint flags;

    uint baseColorTex;
    uint metalRoughTex;
    uint normalTex;
    uint occlusionTex;
    uint emissiveTex;

    uint baseColorSamp;
    uint metalRoughSamp;
    uint normalSamp;
    uint occlusionSamp;
    uint emissiveSamp;

    uint8_t baseColorUv;
    uint8_t metalRoughUv;
    uint8_t normalUv;
    uint8_t occlusionUv;
    uint8_t emissiveUv;

    // C++ alignas(16) stride is 128 B
    uint8_t pad0;
    uint8_t pad1;
    uint8_t pad2;
    // read only under kMaterialFlagSpecularGlossiness
    float3 specularFactor;
    float glossinessFactor;
    // sparse row in GpuFrameRoot.pbrExtensions; kNoneIndex when absent
    uint extensionIndex;
    uint2 pad3;
};

static const uint kLightTypeDirectional = 0u;
static const uint kLightTypePoint       = 1u;
static const uint kLightTypeSpot        = 2u;
static const uint kLightTypeTriangle    = 3u;

static const uint kWorldLightFlagActive         = 1u << 0;
static const uint kWorldLightFlagDoubleSided    = 1u << 1;
static const uint kWorldLightFlagHasEmissiveTex = 1u << 2;

// model space; light_world.slang moves it to world space through its owning instance
struct GpuLight
{
    float3 position;
    float range;
    float3 direction;
    float intensity;
    float3 color;
    uint type;
    float innerCone;
    float outerCone;
    uint instanceIndex;
    float pad0;
};

// world-space light written on async compute by light_world.slang (112 B, 16-byte aligned)
struct GpuWorldLight
{
    float3 position;   // punctual: world pos; triangle: world v0
    float range;       // punctual: range; triangle: world area (m^2)
    float3 direction;  // punctual: emission dir; triangle: edge1 (w1 - w0)
    float intensity;   // punctual: intensity; triangle: unused
    float3 color;      // punctual: color; triangle: emissiveFactor (emissiveStrength pre-folded)
    uint type;
    float cosInner;    // spot: cos(innerCone); directional: angular radius in radians
    float cosOuter;    // spot: cos(outerCone)
    uint flags;        // kWorldLightFlag*
    float flux;        // total emitted radiant power
    float3 edge2;      // triangle: edge2 (w2 - w0)
    uint emissiveTex;  // triangle: emissive texture heap index (kNoneIndex if untextured)
    float2 uv0;        // triangle: pre-transformed emissive UV at v0
    float2 uv1;        // triangle: pre-transformed emissive UV at v1
    float2 uv2;        // triangle: pre-transformed emissive UV at v2
    uint emissiveSamp; // triangle: emissive sampler heap index
    uint pad0;
};

struct GpuEmissiveTriangle
{
    uint v0;
    uint v1;
    uint v2;
    uint materialId;
};

struct GpuEmissiveLightBatch
{
    uint entityIndex;
    uint modelIndex;
    uint nodeIndex;
    uint firstEmissiveTri;
    uint triCount;
    uint firstWorldLight;
    uint pad0;
    uint pad1;
};

static const uint kLightPresampleUniform  = 0u;
static const uint kLightPresamplePowerRis = 1u;
static const uint kLightPresampleRegirRis = 2u;

struct GpuLightPresampleParams
{
    uint64_t risBuffer;
    uint64_t regirParams;
    uint risBufferCapacity;
    uint localLightSamplingMode;
    uint localLightCount;
    uint totalLightCount;
    uint localRisBufferOffset;
    uint localRisTileSize;
    uint localRisTileCount;
    uint pdfTextureSampled;
    uint pdfTopMip;
    uint pdfTexelCount;
    uint pad0;
    uint pad1;
};

struct GpuTextureRef
{
    uint tex;        // kNoneIndex = absent
    uint samp;
    uint uvAndFlags; // low 8 bits: UV set; kTextureRefFlagUvTransform marks non-identity uvMatrix
    GpuUvMatrix uvMatrix;
};

// 752 B, 16 B aligned, sparse; indexed by GpuMaterial.extensionIndex
struct GpuMaterialExtension
{
    uint flags;
    float ior;
    float dispersion;
    float specularFactor;

    float3 specularColorFactor;
    float clearcoatFactor;

    float clearcoatRoughnessFactor;
    float clearcoatNormalScale;
    float sheenRoughnessFactor;
    float transmissionFactor;

    float3 sheenColorFactor;
    float thicknessFactor;

    float3 attenuationColor;
    float attenuationDistance; // 0 = infinite

    float iridescenceFactor;
    float iridescenceIor;
    float iridescenceThicknessMin;
    float iridescenceThicknessMax;

    float3 diffuseTransmissionColorFactor;
    float diffuseTransmissionFactor;

    float anisotropyStrength;
    float anisotropyRotation;

    GpuUvMatrix uvMatrices[kMaterialUvSlotCount];

    GpuTextureRef specular;
    GpuTextureRef specularColor;
    GpuTextureRef clearcoat;
    GpuTextureRef clearcoatRoughness;
    GpuTextureRef clearcoatNormal;
    GpuTextureRef sheenColor;
    GpuTextureRef sheenRoughness;
    GpuTextureRef transmission;
    GpuTextureRef thickness;
    GpuTextureRef iridescence;
    GpuTextureRef iridescenceThickness;
    GpuTextureRef anisotropy;
    GpuTextureRef diffuseTransmission;
    GpuTextureRef diffuseTransmissionColor;

    uint2 pad0;
};

// MeshPushData: 16 B, matches src/render/push_data.hpp
struct MeshPushData
{
    uint64_t frameRoot;
    uint drawIndex;    // row of GpuFrameRoot.drawRecords
    uint meshletCount; // groups in this batch
};

// MeshCulledPushData: 24 B, matches src/render/push_data.hpp
struct MeshCulledPushData
{
    uint64_t frameRoot;
    uint64_t dispatchArgs;
    uint phase; // 0 = phase 1, 1 = phase 2
    uint pad0;
};

struct MeshVertexOut
{
    float4 pos          : SV_Position;
    float3 fragColor    : COLOR;
    float2 fragTexCoord : TEXCOORD;
};

struct MeshPrimitiveOut
{
    nointerpolation uint drawIndex : DRAW_INDEX;
};

// Render-resolution guide & composite image heap indices (112 B, matches GpuTargets in src/core/types.hpp)
struct GpuTargets
{
    uint normalRoughnessStorage;
    uint diffuseAlbedoStorage;
    uint specAlbedoStorage;
    uint emissiveStorage;
    uint motionStorage;
    uint surfaceStorage;
    uint resolvedColorStorage;
    uint visBufferSampled;

    uint depthSampled;
    uint normalRoughnessSampled;
    uint diffuseAlbedoSampled;
    uint specAlbedoSampled;
    uint emissiveSampled;
    uint motionSampled;
    uint surfaceSampled;
    uint resolvedColorSampled;

    uint prevNormalRoughnessSampled;
    uint prevDiffuseAlbedoSampled;
    uint prevSpecAlbedoSampled;
    uint prevEmissiveSampled;
    uint prevMotionSampled;
    uint prevSurfaceSampled;

    uint renderWidth;
    uint renderHeight;
    uint displayWidth;
    uint displayHeight;
    float mipLodBias;
    uint denoisedColorSampled;
    uint noisyColorSampled;
    uint pad0;
    uint pad1;
    uint pad2;
};

// GPU auto-exposure state written by auto_exposure.slang (32 B, matches GpuExposure in src/core/types.hpp)
struct GpuExposure
{
    float exposure;
    float avgLuminance;
    float targetExposure;
    float adaptedLogLum;
    uint validPixelCount;
    uint pad0;
    uint pad1;
    uint pad2;
};

// per-frame root, matches GpuFrameRoot in src/core/types.hpp (144 B)
struct GpuFrameRoot
{
    uint64_t camera;
    uint64_t instances;       // GpuObjectUB[entity]
    uint64_t models;          // GpuModel[model]
    uint64_t primitives;      // GpuPrimitive[], absolute rows
    uint64_t materials;       // whole GpuMaterial[], shared by all models
    uint64_t pbrExtensions;   // sparse GpuMaterialExtension[], indexed by GpuMaterial.extensionIndex
    uint64_t lights;          // GpuLight[lightCount]
    uint64_t tlas;
    uint64_t nodeInstances;   // GpuNodeInstance[nodeInstanceCount]
    uint64_t targets;         // GpuTargets (guide/composite heap indices + extents)
    uint64_t visibleMeshlets; // GpuVisibleMeshlet[] written by GPU culling
    uint64_t rayInstances;    // GpuRayInstance[rayInstanceCount] written alongside PTLAS ops
    uint64_t exposureBuffer;  // GpuExposure in DeviceOnly memory
    uint lightCount;
    uint instanceCount;
    uint primitiveCount;
    uint nodeInstanceCount;
    uint rayInstanceCount;
    uint frameIndex;
    GpuDebugView debugView;
};

#endif
