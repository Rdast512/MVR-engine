#pragma once

#include "texture_color_space.hpp"
#include "types.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

// One primitive's meshlets and cluster groups before they are appended to the store:
// offsets are local to this build, vertex ids are already scratch-absolute.
struct MeshletBuild
{
    std::vector<GpuMeshletDesc> meshlets;
    std::vector<GpuMeshletBounds> bounds;
    std::vector<GpuMeshletGroup> groups;
    std::vector<uint32_t> vertices;
    std::vector<uint8_t> triangles;
};

struct MeshletGroupRange
{
    MeshletDraw meshlets;
    uint32_t firstGroup = 0;
    uint32_t groupCount = 0;
};

// Scratch UNORM8 alpha plane retained during load only for AlphaMask/AlphaBlend baseColor textures.
struct AlphaTexturePlane
{
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> alpha;
};

// Scratch glTF sampler parameters retained during load for OMM CPU baking.
struct SamplerOmmParams
{
    int32_t minFilter = -1;
    int32_t magFilter = -1;
    int32_t wrapS = 10497; // glTF default REPEAT
    int32_t wrapT = 10497;
};

// Scratch texture source retained during cold load for M7.2 background BC7/BC5 + GDeflate .ecache writing.
struct CacheTextureSource
{
    std::string cacheKey;
    std::string filePath; // non-empty for disk PNG/JPG/KTX2
    std::vector<uint8_t> encodedBytes; // non-empty for embedded PNG/JPG (data URI / GLB bufferView)
    std::vector<uint8_t> decodedRgba; // non-empty only when tinygltf provided raw pixels
    uint32_t width = 0;
    uint32_t height = 0;
    TextureColorSpace colorSpace = TextureColorSpace::Srgb;
    bool isNormalMap = false; // true only when used exclusively as a normal map (encodes to BC5)
};

// streams one primitive lacks and must get generated
struct ShadingAttributeRequest
{
    bool needsNormals = false;
    bool needsTangents = false;
    // UV set of the normal texture, 0 or 1
    uint32_t tangentUvSet = 0;
};

class GeometryStore
{
public:
    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> normals;
    std::vector<glm::vec4> tangents;
    std::vector<glm::vec2> uv0;
    std::vector<glm::vec2> uv1;
    std::vector<glm::vec4> colors;
    std::vector<uint32_t> indices;

    std::vector<GpuMeshletDesc> meshlets;
    std::vector<GpuMeshletBounds> meshletBounds;
    std::vector<GpuMeshletGroup> meshletGroups;
    std::vector<uint32_t> meshletVertices;
    std::vector<uint8_t> meshletTriangles;
    std::vector<PrimitiveDraw> primitiveDraws;
    // mesh placements; a mesh's primitives appear once in primitiveDraws however many nodes place it
    std::vector<NodeDraw> nodeDraws;

    std::vector<AuxBlob> auxBlobs;
    std::vector<std::string> extensionsUsed;
    std::vector<std::string> extensionsRequired;
    // texture heap indices the loaded model retains; the flush hands them to its ModelAllocation
    std::vector<uint32_t> textureRefs;
    // load-scratch UNORM8 alpha planes keyed by texture heap index (AlphaMask/AlphaBlend baseColor only)
    std::unordered_map<uint32_t, AlphaTexturePlane> alphaPlanes;
    // load-scratch glTF sampler wrap/filter params keyed by sampler heap index
    std::unordered_map<uint32_t, SamplerOmmParams> samplerOmmParams;
    // load-scratch texture source records keyed by texture heap index (M7.2 .ecache background write)
    std::unordered_map<uint32_t, CacheTextureSource> cacheTextureSources;

    // GpuModelAttribute bits of the optional streams any primitive of this load provided;
    // absent streams stay zero-filled in scratch and are not uploaded
    uint32_t presentStreams = 0;

    // catalog watermarks: entries below these are GPU-absolute
    uint32_t flushedPrimitiveCount = 0;
    uint32_t flushedAuxBlobCount = 0;
    uint32_t flushedNodeCount = 0;

    // grow SoA streams to newCount; new verts get default unit normal/tangent and white color
    void resizeVertices(uint32_t newCount);
    // capacity for extraVertices more in all per-vertex arrays, and extraIndices more indices
    void reserveGeometry(size_t extraVertices, size_t extraIndices);

    // enclosing sphere of positions [firstVertex, +vertexCount); zero when empty
    [[nodiscard]] glm::vec4 boundingSphere(uint32_t firstVertex, uint32_t vertexCount) const;
    // enclosing sphere of the node spheres [firstNode, +nodeCount); zero when empty
    [[nodiscard]] glm::vec4 nodeBoundingSphere(uint32_t firstNode, uint32_t nodeCount) const;

    // generates the requested streams for the last primitive's vertices [firstVertex, end). Vertices split on seams
    // and unused ones drop, so localIndices are rewritten; returns the new vertex count
    [[nodiscard]] uint32_t generateShadingAttributes(uint32_t firstVertex, std::vector<uint32_t>& localIndices,
                                                     const ShadingAttributeRequest& request);

    // Reorder each primitive's vertices in final grouped meshlet order (meshopt_optimizeVertexFetchRemap), compacting
    // unreferenced vertices within each primitive and remapping meshletVertices, indices, and all CPU vertex streams.
    void optimizeVertexFetch(uint32_t firstPrimitive);

    // Pure: only reads indices/positions, so ranges may be built concurrently.
    // Spatial 64V/126T meshlets -> level-1 optimize -> partitionClusters(24, max 32) -> AABBs + cones.
    [[nodiscard]] MeshletBuild buildMeshlets(uint32_t firstIndex, uint32_t indexCount, uint32_t firstVertex,
                                             uint32_t vertexCount, uint32_t primitiveLocalIndex = 0) const;
    // rebases a build onto the meshlet/group arrays; call in primitive order for deterministic offsets
    [[nodiscard]] MeshletGroupRange appendMeshlets(MeshletBuild&& build);
    [[nodiscard]] MeshletGroupRange buildMeshletsForRange(uint32_t firstIndex, uint32_t indexCount,
                                                          uint32_t firstVertex, uint32_t vertexCount,
                                                          uint32_t primitiveLocalIndex = 0);

    // quantized SoA stream packers for GPU upload (called by AssetBuffers::flushGpuAssets)
    [[nodiscard]] std::vector<uint32_t> packQuantizedNormals() const;
    [[nodiscard]] std::vector<uint32_t> packQuantizedTangents() const;
    [[nodiscard]] static std::vector<uint32_t> packQuantizedUv(const std::vector<glm::vec2>& uvs, bool& outFloat32);
    [[nodiscard]] std::vector<uint32_t> packQuantizedColors() const;

    // drop load scratch after GPU append; catalog (primitiveDraws, nodeDraws, aux) stays
    void clearScratch();
    // failed load: catalog entries past the watermarks go too
    void discardScratch();
};
