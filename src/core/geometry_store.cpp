#include "geometry_store.hpp"

#include "../static_headers/logger.hpp"
#include "../util/vk_tracy.hpp"

#include <meshoptimizer.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>

namespace
{
    constexpr size_t kMeshletMaxVertices = 64;
    constexpr size_t kMeshletMaxTriangles = 126;
    constexpr size_t kMeshletMinTriangles = kMeshletMaxTriangles / 3;
    constexpr float kMeshletFillWeight = 0.75f;
    constexpr int kMeshletOptimizeLevel = 1;
    constexpr size_t kClusterGroupTargetSize = 24;
    constexpr size_t kClusterGroupMaxSize = 32;
    constexpr float kHalfUvMaxError = 1e-3f;

    [[nodiscard]] glm::vec2 octEncode(glm::vec3 n) noexcept
    {
        const float invL1 = 1.0f / (std::abs(n.x) + std::abs(n.y) + std::abs(n.z) + 1e-12f);
        glm::vec2 p{n.x * invL1, n.y * invL1};
        if (n.z < 0.0f) {
            const float ox = (1.0f - std::abs(p.y)) * (p.x >= 0.0f ? 1.0f : -1.0f);
            const float oy = (1.0f - std::abs(p.x)) * (p.y >= 0.0f ? 1.0f : -1.0f);
            p = {ox, oy};
        }
        return p;
    }

    [[nodiscard]] uint32_t packOct16Normal(glm::vec3 n) noexcept
    {
        const float len = glm::length(n);
        const glm::vec2 p = octEncode(len > 1e-8f ? (n / len) : glm::vec3{0.0f, 0.0f, 1.0f});
        const auto qx = static_cast<uint16_t>(static_cast<int16_t>(meshopt_quantizeSnorm(p.x, 16)));
        const auto qy = static_cast<uint16_t>(static_cast<int16_t>(meshopt_quantizeSnorm(p.y, 16)));
        return static_cast<uint32_t>(qx) | (static_cast<uint32_t>(qy) << 16u);
    }

    [[nodiscard]] uint32_t packOct16Tangent(glm::vec4 t) noexcept
    {
        const glm::vec3 dir{t.x, t.y, t.z};
        const float len = glm::length(dir);
        const glm::vec2 p = octEncode(len > 1e-8f ? (dir / len) : glm::vec3{1.0f, 0.0f, 0.0f});
        const auto qx = static_cast<uint16_t>(static_cast<int16_t>(meshopt_quantizeSnorm(p.x, 16)));
        // 15-bit snorm Y shifted left by 1; bit 0 stores handedness (1 = -1.0, 0 = +1.0)
        const int32_t qy15 = meshopt_quantizeSnorm(p.y, 15);
        const uint16_t qyEncoded = static_cast<uint16_t>((static_cast<uint32_t>(qy15) << 1u) | (t.w < 0.0f ? 1u : 0u));
        return static_cast<uint32_t>(qx) | (static_cast<uint32_t>(qyEncoded) << 16u);
    }

    [[nodiscard]] uint32_t packUnorm8x4(glm::vec4 c) noexcept
    {
        const uint32_t r = static_cast<uint32_t>(meshopt_quantizeUnorm(c.r, 8));
        const uint32_t g = static_cast<uint32_t>(meshopt_quantizeUnorm(c.g, 8));
        const uint32_t b = static_cast<uint32_t>(meshopt_quantizeUnorm(c.b, 8));
        const uint32_t a = static_cast<uint32_t>(meshopt_quantizeUnorm(c.a, 8));
        return r | (g << 8u) | (b << 16u) | (a << 24u);
    }

    [[nodiscard]] uint32_t packConeAxisCutoff(const signed char coneAxis[3], signed char coneCutoff) noexcept
    {
        const auto b0 = static_cast<uint32_t>(static_cast<uint8_t>(coneAxis[0]));
        const auto b1 = static_cast<uint32_t>(static_cast<uint8_t>(coneAxis[1]));
        const auto b2 = static_cast<uint32_t>(static_cast<uint8_t>(coneAxis[2]));
        const auto b3 = static_cast<uint32_t>(static_cast<uint8_t>(coneCutoff));
        return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }

    template <typename T>
    std::vector<T> expandToCorners(const std::vector<T>& stream, uint32_t firstVertex,
                                   const std::vector<uint32_t>& localIndices)
    {
        std::vector<T> corners;
        corners.reserve(localIndices.size());
        for (const uint32_t local : localIndices) {
            corners.push_back(stream[firstVertex + local]);
        }
        return corners;
    }

    template <typename T>
    void weldStream(std::vector<T>& stream, uint32_t firstVertex, size_t uniqueCount, const std::vector<T>& corners,
                    const std::vector<unsigned int>& remap)
    {
        stream.resize(firstVertex + uniqueCount);
        meshopt_remapVertexBuffer(stream.data() + firstVertex, corners.data(), corners.size(), sizeof(T), remap.data());
    }

    // experimental in meshoptimizer v1.3: the only call site
    void generateFlatNormals(std::vector<glm::vec3>& cornerNormals, const std::vector<glm::vec3>& cornerPositions)
    {
        constexpr float kFlatCreaseAngle = 0.0f;
        constexpr float kNoSmoothing = 0.0f;
        meshopt_generateNormals(&cornerNormals[0].x, nullptr, cornerNormals.size(), &cornerPositions[0].x,
                                cornerPositions.size(), sizeof(glm::vec3), kFlatCreaseAngle, kNoSmoothing);
    }

    // glTF v points down, normal maps +Y up: only 1 - v gives w of file-provided tangents
    void generateCompatibleTangents(std::vector<glm::vec4>& cornerTangents,
                                    const std::vector<glm::vec3>& cornerPositions,
                                    const std::vector<glm::vec3>& cornerNormals, std::vector<glm::vec2> uvs)
    {
        for (glm::vec2& uv : uvs) {
            uv.y = 1.0f - uv.y;
        }
        meshopt_generateTangents(&cornerTangents[0].x, nullptr, cornerTangents.size(), &cornerPositions[0].x,
                                 cornerPositions.size(), sizeof(glm::vec3), &cornerNormals[0].x, sizeof(glm::vec3),
                                 &uvs[0].x, sizeof(glm::vec2), meshopt_TangentCompatible);
    }
} // namespace

uint32_t GeometryStore::generateShadingAttributes(uint32_t firstVertex, std::vector<uint32_t>& localIndices,
                                                  const ShadingAttributeRequest& request)
{
    std::vector<glm::vec3> cornerPositions = expandToCorners(positions, firstVertex, localIndices);
    std::vector<glm::vec3> cornerNormals = expandToCorners(normals, firstVertex, localIndices);
    std::vector<glm::vec4> cornerTangents = expandToCorners(tangents, firstVertex, localIndices);
    std::vector<glm::vec2> cornerUv0 = expandToCorners(uv0, firstVertex, localIndices);
    std::vector<glm::vec2> cornerUv1 = expandToCorners(uv1, firstVertex, localIndices);
    std::vector<glm::vec4> cornerColors = expandToCorners(colors, firstVertex, localIndices);

    if (request.needsNormals) {
        generateFlatNormals(cornerNormals, cornerPositions);
        presentStreams |= GpuModelAttribute::Normals;
    }
    if (request.needsTangents) {
        generateCompatibleTangents(cornerTangents, cornerPositions, cornerNormals,
                                   request.tangentUvSet == 0 ? cornerUv0 : cornerUv1);
        presentStreams |= GpuModelAttribute::Tangents;
    }

    const size_t cornerCount = localIndices.size();
    const std::array streams = {
        meshopt_Stream{cornerPositions.data(), sizeof(glm::vec3), sizeof(glm::vec3)},
        meshopt_Stream{cornerNormals.data(), sizeof(glm::vec3), sizeof(glm::vec3)},
        meshopt_Stream{cornerTangents.data(), sizeof(glm::vec4), sizeof(glm::vec4)},
        meshopt_Stream{cornerUv0.data(), sizeof(glm::vec2), sizeof(glm::vec2)},
        meshopt_Stream{cornerUv1.data(), sizeof(glm::vec2), sizeof(glm::vec2)},
        meshopt_Stream{cornerColors.data(), sizeof(glm::vec4), sizeof(glm::vec4)},
    };
    std::vector<unsigned int> remap(cornerCount);
    const size_t uniqueCount = meshopt_generateVertexRemapMulti(remap.data(), nullptr, cornerCount, cornerCount,
                                                                streams.data(), streams.size());

    weldStream(positions, firstVertex, uniqueCount, cornerPositions, remap);
    weldStream(normals, firstVertex, uniqueCount, cornerNormals, remap);
    weldStream(tangents, firstVertex, uniqueCount, cornerTangents, remap);
    weldStream(uv0, firstVertex, uniqueCount, cornerUv0, remap);
    weldStream(uv1, firstVertex, uniqueCount, cornerUv1, remap);
    weldStream(colors, firstVertex, uniqueCount, cornerColors, remap);

    localIndices.assign(remap.begin(), remap.end());
    return static_cast<uint32_t>(uniqueCount);
}

void GeometryStore::resizeVertices(uint32_t newCount)
{
    const uint32_t oldCount = static_cast<uint32_t>(positions.size());
    if (newCount <= oldCount) {
        return;
    }

    positions.resize(newCount, glm::vec3{0.0f});
    // default valid unit normal & tangent so shading buffers stay orthonormal even without glTF attributes
    normals.resize(newCount, glm::vec3{0.0f, 0.0f, 1.0f});
    tangents.resize(newCount, glm::vec4{1.0f, 0.0f, 0.0f, 1.0f});
    uv0.resize(newCount, glm::vec2{0.0f});
    uv1.resize(newCount, glm::vec2{0.0f});
    colors.resize(newCount, glm::vec4{1.0f});
}

void GeometryStore::reserveGeometry(size_t extraVertices, size_t extraIndices)
{
    const size_t vertexTarget = positions.size() + extraVertices;
    positions.reserve(vertexTarget);
    normals.reserve(vertexTarget);
    tangents.reserve(vertexTarget);
    uv0.reserve(vertexTarget);
    uv1.reserve(vertexTarget);
    colors.reserve(vertexTarget);
    indices.reserve(indices.size() + extraIndices);
}

glm::vec4 GeometryStore::boundingSphere(uint32_t firstVertex, uint32_t vertexCount) const
{
    if (vertexCount == 0) {
        return glm::vec4{0.0f};
    }
    const meshopt_Bounds bounds =
        meshopt_computeSphereBounds(&positions[firstVertex].x, vertexCount, sizeof(glm::vec3), nullptr, 0);
    return glm::vec4{bounds.center[0], bounds.center[1], bounds.center[2], bounds.radius};
}

glm::vec4 GeometryStore::nodeBoundingSphere(uint32_t firstNode, uint32_t nodeCount) const
{
    if (nodeCount == 0) {
        return glm::vec4{0.0f};
    }
    // centers and radii are read in place from the NodeDraw rows
    const glm::vec4& firstSphere = nodeDraws[firstNode].boundingSphere;
    const meshopt_Bounds bounds =
        meshopt_computeSphereBounds(&firstSphere.x, nodeCount, sizeof(NodeDraw), &firstSphere.w, sizeof(NodeDraw));
    return glm::vec4{bounds.center[0], bounds.center[1], bounds.center[2], bounds.radius};
}

void GeometryStore::optimizeVertexFetch(uint32_t firstPrimitive)
{
    ZoneScopedN("GeometryStore::optimizeVertexFetch");
    const uint32_t oldTotalVerts = static_cast<uint32_t>(positions.size());
    if (oldTotalVerts == 0 || firstPrimitive >= primitiveDraws.size()) {
        return;
    }

    std::vector<glm::vec3> newPositions;
    std::vector<glm::vec3> newNormals;
    std::vector<glm::vec4> newTangents;
    std::vector<glm::vec2> newUv0;
    std::vector<glm::vec2> newUv1;
    std::vector<glm::vec4> newColors;
    newPositions.reserve(oldTotalVerts);
    newNormals.reserve(oldTotalVerts);
    newTangents.reserve(oldTotalVerts);
    newUv0.reserve(oldTotalVerts);
    newUv1.reserve(oldTotalVerts);
    newColors.reserve(oldTotalVerts);

    std::vector<unsigned int> localMeshletVerts;
    std::vector<unsigned int> remap;

    auto appendRemapped =
        [&](auto& dst, const auto& src, uint32_t oldFirst, uint32_t oldCount, uint32_t newFirst, size_t uniqueCount)
    {
        dst.resize(newFirst + uniqueCount);
        if (uniqueCount > 0) {
            meshopt_remapVertexBuffer(dst.data() + newFirst, src.data() + oldFirst, oldCount, sizeof(dst[0]),
                                      remap.data());
        }
    };

    for (uint32_t p = firstPrimitive; p < primitiveDraws.size(); ++p) {
        PrimitiveDraw& draw = primitiveDraws[p];
        const uint32_t oldFirstVertex = draw.firstVertex;
        const uint32_t oldVertexCount = draw.vertexCount;
        const uint32_t newFirstVertex = static_cast<uint32_t>(newPositions.size());

        if (oldVertexCount == 0) {
            draw.firstVertex = newFirstVertex;
            continue;
        }

        if (draw.meshlets.meshletCount == 0) {
            newPositions.insert(newPositions.end(), positions.begin() + oldFirstVertex,
                                positions.begin() + oldFirstVertex + oldVertexCount);
            newNormals.insert(newNormals.end(), normals.begin() + oldFirstVertex,
                              normals.begin() + oldFirstVertex + oldVertexCount);
            newTangents.insert(newTangents.end(), tangents.begin() + oldFirstVertex,
                               tangents.begin() + oldFirstVertex + oldVertexCount);
            newUv0.insert(newUv0.end(), uv0.begin() + oldFirstVertex, uv0.begin() + oldFirstVertex + oldVertexCount);
            newUv1.insert(newUv1.end(), uv1.begin() + oldFirstVertex, uv1.begin() + oldFirstVertex + oldVertexCount);
            newColors.insert(newColors.end(), colors.begin() + oldFirstVertex,
                             colors.begin() + oldFirstVertex + oldVertexCount);
            const int64_t delta = static_cast<int64_t>(newFirstVertex) - static_cast<int64_t>(oldFirstVertex);
            for (uint32_t i = draw.firstIndex; i < draw.firstIndex + draw.indexCount; ++i) {
                indices[i] = static_cast<uint32_t>(static_cast<int64_t>(indices[i]) + delta);
            }
            draw.firstVertex = newFirstVertex;
            continue;
        }

        // visit vertices in grouped meshlet order so sequential meshlets stream contiguous vertex runs
        localMeshletVerts.clear();
        for (uint32_t m = draw.meshlets.firstMeshlet; m < draw.meshlets.firstMeshlet + draw.meshlets.meshletCount;
             ++m) {
            const GpuMeshletDesc& meshlet = meshlets[m];
            for (uint32_t vi = 0; vi < meshlet.vertexCount; ++vi) {
                localMeshletVerts.push_back(meshletVertices[meshlet.vertexOffset + vi] - oldFirstVertex);
            }
        }

        remap.resize(oldVertexCount);
        const size_t uniqueCount = meshopt_optimizeVertexFetchRemap(remap.data(), localMeshletVerts.data(),
                                                                    localMeshletVerts.size(), oldVertexCount);

        appendRemapped(newPositions, positions, oldFirstVertex, oldVertexCount, newFirstVertex, uniqueCount);
        appendRemapped(newNormals, normals, oldFirstVertex, oldVertexCount, newFirstVertex, uniqueCount);
        appendRemapped(newTangents, tangents, oldFirstVertex, oldVertexCount, newFirstVertex, uniqueCount);
        appendRemapped(newUv0, uv0, oldFirstVertex, oldVertexCount, newFirstVertex, uniqueCount);
        appendRemapped(newUv1, uv1, oldFirstVertex, oldVertexCount, newFirstVertex, uniqueCount);
        appendRemapped(newColors, colors, oldFirstVertex, oldVertexCount, newFirstVertex, uniqueCount);

        for (uint32_t m = draw.meshlets.firstMeshlet; m < draw.meshlets.firstMeshlet + draw.meshlets.meshletCount;
             ++m) {
            const GpuMeshletDesc& meshlet = meshlets[m];
            for (uint32_t vi = 0; vi < meshlet.vertexCount; ++vi) {
                uint32_t& v = meshletVertices[meshlet.vertexOffset + vi];
                v = newFirstVertex + remap[v - oldFirstVertex];
            }
        }
        for (uint32_t i = draw.firstIndex; i < draw.firstIndex + draw.indexCount; ++i) {
            const uint32_t mapped = remap[indices[i] - oldFirstVertex];
            indices[i] = mapped != ~0u ? newFirstVertex + mapped : newFirstVertex;
        }

        draw.firstVertex = newFirstVertex;
        draw.vertexCount = static_cast<uint32_t>(uniqueCount);
    }

    const uint32_t newTotalVerts = static_cast<uint32_t>(newPositions.size());
    positions = std::move(newPositions);
    normals = std::move(newNormals);
    tangents = std::move(newTangents);
    uv0 = std::move(newUv0);
    uv1 = std::move(newUv1);
    colors = std::move(newColors);

    logDebug(std::format("Vertex fetch remap: {} -> {} vertices", oldTotalVerts, newTotalVerts), "AssetLoader");
}

MeshletBuild GeometryStore::buildMeshlets(uint32_t firstIndex, uint32_t indexCount, uint32_t firstVertex,
                                          uint32_t vertexCount, uint32_t primitiveLocalIndex) const
{
    ZoneScopedN("GeometryStore::buildMeshlets");
    if (indexCount == 0 || vertexCount == 0 || firstIndex + indexCount > indices.size() ||
        firstVertex + vertexCount > positions.size()) {
        return {};
    }

    // meshopt tables scale with vertex_count; feed only this primitive's range
    std::vector<unsigned int> rangeIndices(indexCount);
    for (uint32_t i = 0; i < indexCount; ++i) {
        const uint32_t index = indices[firstIndex + i];
        if (index < firstVertex || index - firstVertex >= vertexCount) {
            return {};
        }
        rangeIndices[i] = index - firstVertex;
    }
    const float* rangePositions = &positions[firstVertex].x;

    // the Spatial bound uses min_triangles: meshlets may be that small
    const size_t maxMeshlets = meshopt_buildMeshletsBound(indexCount, kMeshletMaxVertices, kMeshletMinTriangles);
    std::vector<meshopt_Meshlet> built(maxMeshlets);
    std::vector<unsigned int> localVertices(indexCount);
    std::vector<unsigned char> localTriangles(indexCount);

    const size_t meshletCount =
        meshopt_buildMeshletsSpatial(built.data(), localVertices.data(), localTriangles.data(), rangeIndices.data(),
                                     indexCount, rangePositions, vertexCount, sizeof(glm::vec3), kMeshletMaxVertices,
                                     kMeshletMinTriangles, kMeshletMaxTriangles, kMeshletFillWeight);

    if (meshletCount == 0) {
        return {};
    }

    const meshopt_Meshlet& last = built[meshletCount - 1];
    localVertices.resize(last.vertex_offset + last.vertex_count);
    localTriangles.resize(last.triangle_offset + last.triangle_count * 3);

    // optimize every meshlet before partitioning and bounds computation
    for (size_t i = 0; i < meshletCount; ++i) {
        const meshopt_Meshlet& m = built[i];
        meshopt_optimizeMeshletLevel(localVertices.data() + m.vertex_offset, m.vertex_count,
                                     localTriangles.data() + m.triangle_offset, m.triangle_count,
                                     kMeshletOptimizeLevel);
    }

    // partition this primitive's meshlets into spatially coherent groups (target 24, hard cap <= 32)
    std::vector<unsigned int> clusterPart(meshletCount, 0u);
    size_t partitionCount = 1;
    if (meshletCount > 1) {
        std::vector<unsigned int> clusterIndices;
        clusterIndices.reserve(localVertices.size());
        std::vector<unsigned int> clusterIndexCounts(meshletCount, 0u);
        for (size_t i = 0; i < meshletCount; ++i) {
            const meshopt_Meshlet& m = built[i];
            clusterIndexCounts[i] = m.vertex_count;
            clusterIndices.insert(clusterIndices.end(), localVertices.begin() + m.vertex_offset,
                                  localVertices.begin() + m.vertex_offset + m.vertex_count);
        }
        partitionCount = meshopt_partitionClusters(clusterPart.data(), clusterIndices.data(), clusterIndices.size(),
                                                   clusterIndexCounts.data(), meshletCount, rangePositions, vertexCount,
                                                   sizeof(glm::vec3), kClusterGroupTargetSize);
        partitionCount = std::max<size_t>(partitionCount, 1);
    }

    std::vector<std::vector<uint32_t>> partBuckets(partitionCount);
    for (size_t i = 0; i < meshletCount; ++i) {
        const size_t partId = std::min<size_t>(clusterPart[i], partitionCount - 1);
        partBuckets[partId].push_back(static_cast<uint32_t>(i));
    }

    MeshletBuild build{.meshlets = {},
                       .bounds = {},
                       .groups = {},
                       .vertices = std::move(localVertices),
                       .triangles = std::move(localTriangles)};
    build.meshlets.reserve(meshletCount);
    build.bounds.reserve(meshletCount);
    build.groups.reserve(partitionCount);

    // emit meshlets and bounds contiguously by group; split any bucket > 32 so cull_groups stays 1 wave/group
    for (const std::vector<uint32_t>& bucket : partBuckets) {
        for (size_t offset = 0; offset < bucket.size(); offset += kClusterGroupMaxSize) {
            const size_t chunkSize = std::min(kClusterGroupMaxSize, bucket.size() - offset);
            const uint32_t groupFirstMeshlet = static_cast<uint32_t>(build.meshlets.size());
            glm::vec3 groupMin(std::numeric_limits<float>::infinity());
            glm::vec3 groupMax(-std::numeric_limits<float>::infinity());

            for (size_t k = 0; k < chunkSize; ++k) {
                const meshopt_Meshlet& m = built[bucket[offset + k]];
                const meshopt_Bounds bounds = meshopt_computeMeshletBounds(
                    build.vertices.data() + m.vertex_offset, build.triangles.data() + m.triangle_offset,
                    m.triangle_count, rangePositions, vertexCount, sizeof(glm::vec3));

                glm::vec3 aabbMin(std::numeric_limits<float>::infinity());
                glm::vec3 aabbMax(-std::numeric_limits<float>::infinity());
                for (uint32_t vi = 0; vi < m.vertex_count; ++vi) {
                    const glm::vec3& p = positions[firstVertex + build.vertices[m.vertex_offset + vi]];
                    aabbMin = glm::min(aabbMin, p);
                    aabbMax = glm::max(aabbMax, p);
                }

                build.meshlets.push_back(GpuMeshletDesc{
                    .vertexOffset = m.vertex_offset,
                    .triangleOffset = m.triangle_offset,
                    .vertexCount = m.vertex_count,
                    .triangleCount = m.triangle_count,
                    .boundingSphere = glm::vec4{bounds.center[0], bounds.center[1], bounds.center[2], bounds.radius},
                });
                build.bounds.push_back(GpuMeshletBounds{
                    .aabbMin = aabbMin,
                    .primitiveLocalIndex = primitiveLocalIndex,
                    .aabbMax = aabbMax,
                    .coneAxisCutoff = packConeAxisCutoff(bounds.cone_axis_s8, bounds.cone_cutoff_s8),
                });

                groupMin = glm::min(groupMin, aabbMin);
                groupMax = glm::max(groupMax, aabbMax);
            }

            build.groups.push_back(GpuMeshletGroup{
                .aabbMin = groupMin,
                .firstMeshlet = groupFirstMeshlet,
                .aabbMax = groupMax,
                .meshletCount = static_cast<uint32_t>(chunkSize),
            });
        }
    }

    // rebase range-local vertex ids to scratch-absolute after optimize/bounds used them
    for (uint32_t& vertex : build.vertices) {
        vertex += firstVertex;
    }

    logDebug(
        std::format("Built {} meshlets in {} groups for index range [{}, {}) ({} meshlet verts, {} local tri corners)",
                    build.meshlets.size(), build.groups.size(), firstIndex, firstIndex + indexCount,
                    build.vertices.size(), build.triangles.size()),
        "AssetLoader");
    return build;
}

MeshletGroupRange GeometryStore::appendMeshlets(MeshletBuild&& build)
{
    if (build.meshlets.empty()) {
        return {};
    }
    const uint32_t baseMeshlet = static_cast<uint32_t>(meshlets.size());
    const uint32_t baseGroup = static_cast<uint32_t>(meshletGroups.size());
    const uint32_t baseVertexOffset = static_cast<uint32_t>(meshletVertices.size());
    const uint32_t baseTriangleOffset = static_cast<uint32_t>(meshletTriangles.size());
    const MeshletGroupRange range{
        .meshlets =
            {
                .firstMeshlet = baseMeshlet,
                .meshletCount = static_cast<uint32_t>(build.meshlets.size()),
            },
        .firstGroup = baseGroup,
        .groupCount = static_cast<uint32_t>(build.groups.size()),
    };

    meshletVertices.insert(meshletVertices.end(), build.vertices.begin(), build.vertices.end());
    meshletTriangles.insert(meshletTriangles.end(), build.triangles.begin(), build.triangles.end());
    for (GpuMeshletDesc& meshlet : build.meshlets) {
        meshlet.vertexOffset += baseVertexOffset;
        meshlet.triangleOffset += baseTriangleOffset;
    }
    for (GpuMeshletGroup& group : build.groups) {
        group.firstMeshlet += baseMeshlet;
    }
    meshlets.insert(meshlets.end(), build.meshlets.begin(), build.meshlets.end());
    meshletBounds.insert(meshletBounds.end(), build.bounds.begin(), build.bounds.end());
    meshletGroups.insert(meshletGroups.end(), build.groups.begin(), build.groups.end());
    return range;
}

MeshletGroupRange GeometryStore::buildMeshletsForRange(uint32_t firstIndex, uint32_t indexCount, uint32_t firstVertex,
                                                       uint32_t vertexCount, uint32_t primitiveLocalIndex)
{
    return appendMeshlets(buildMeshlets(firstIndex, indexCount, firstVertex, vertexCount, primitiveLocalIndex));
}

std::vector<uint32_t> GeometryStore::packQuantizedNormals() const
{
    ZoneScopedN("GeometryStore::packQuantizedNormals");
    std::vector<uint32_t> packed(normals.size());
    for (size_t i = 0; i < normals.size(); ++i) {
        packed[i] = packOct16Normal(normals[i]);
    }
    return packed;
}

std::vector<uint32_t> GeometryStore::packQuantizedTangents() const
{
    ZoneScopedN("GeometryStore::packQuantizedTangents");
    std::vector<uint32_t> packed(tangents.size());
    for (size_t i = 0; i < tangents.size(); ++i) {
        packed[i] = packOct16Tangent(tangents[i]);
    }
    return packed;
}

std::vector<uint32_t> GeometryStore::packQuantizedUv(const std::vector<glm::vec2>& uvs, bool& outFloat32)
{
    ZoneScopedN("GeometryStore::packQuantizedUv");
    outFloat32 = false;
    if (uvs.empty()) {
        return {};
    }

    std::vector<uint32_t> packedHalf(uvs.size());
    for (size_t i = 0; i < uvs.size(); ++i) {
        const glm::vec2 uv = uvs[i];
        const uint16_t hu = meshopt_quantizeHalf(uv.x);
        const uint16_t hv = meshopt_quantizeHalf(uv.y);
        const float du = meshopt_dequantizeHalf(hu);
        const float dv = meshopt_dequantizeHalf(hv);
        if (!std::isfinite(du) || !std::isfinite(dv) || std::abs(uv.x - du) > kHalfUvMaxError ||
            std::abs(uv.y - dv) > kHalfUvMaxError) {
            outFloat32 = true;
            break;
        }
        packedHalf[i] = static_cast<uint32_t>(hu) | (static_cast<uint32_t>(hv) << 16u);
    }

    if (!outFloat32) {
        return packedHalf;
    }

    // fallback: store raw float2 as 2x uint32_t per vertex so fixed 4 B buffer stride stays intact
    std::vector<uint32_t> packedFloat(uvs.size() * 2);
    std::memcpy(packedFloat.data(), uvs.data(), uvs.size() * sizeof(glm::vec2));
    return packedFloat;
}

std::vector<uint32_t> GeometryStore::packQuantizedColors() const
{
    ZoneScopedN("GeometryStore::packQuantizedColors");
    std::vector<uint32_t> packed(colors.size());
    for (size_t i = 0; i < colors.size(); ++i) {
        packed[i] = packUnorm8x4(colors[i]);
    }
    return packed;
}

void GeometryStore::clearScratch()
{
    auto drop = [](auto& vec)
    {
        vec.clear();
        vec.shrink_to_fit();
    };
    drop(positions);
    drop(normals);
    drop(tangents);
    drop(uv0);
    drop(uv1);
    drop(colors);
    drop(indices);
    drop(meshlets);
    drop(meshletBounds);
    drop(meshletGroups);
    drop(meshletVertices);
    drop(meshletTriangles);
    presentStreams = 0;
    textureRefs = {};
    alphaPlanes.clear();
    samplerOmmParams.clear();
    cacheTextureSources.clear();
    flushedPrimitiveCount = static_cast<uint32_t>(primitiveDraws.size());
    flushedAuxBlobCount = static_cast<uint32_t>(auxBlobs.size());
    flushedNodeCount = static_cast<uint32_t>(nodeDraws.size());
}

void GeometryStore::discardScratch()
{
    primitiveDraws.resize(flushedPrimitiveCount);
    auxBlobs.resize(flushedAuxBlobCount);
    nodeDraws.resize(flushedNodeCount);
    clearScratch();
}
