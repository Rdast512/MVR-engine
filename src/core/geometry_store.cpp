#include "geometry_store.hpp"

#include "../static_headers/logger.hpp"
#include "../util/vk_tracy.hpp"

#include <meshoptimizer.h>

#include <array>
#include <format>

namespace
{
    constexpr size_t kMeshletMaxVertices = 64;
    constexpr size_t kMeshletMaxTriangles = 126;
    constexpr size_t kMeshletMinTriangles = kMeshletMaxTriangles / 3;
    constexpr float kMeshletFillWeight = 0.75f;
    constexpr int kMeshletOptimizeLevel = 1;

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
    void generateCompatibleTangents(std::vector<glm::vec4>& cornerTangents, const std::vector<glm::vec3>& cornerPositions,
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
    vertices.resize(positions.size());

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
    normals.resize(newCount, glm::vec3{0.0f});
    tangents.resize(newCount, glm::vec4{0.0f});
    uv0.resize(newCount, glm::vec2{0.0f});
    uv1.resize(newCount, glm::vec2{0.0f});
    colors.resize(newCount, glm::vec4{1.0f});
    vertices.resize(newCount);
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
    vertices.reserve(vertexTarget);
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

void GeometryStore::packVertex(uint32_t v)
{
    GpuVertex packed{};
    packed.pos = positions[v];
    packed.color = glm::vec3{colors[v]};
    packed.texCoord = uv0[v];
    vertices[v] = packed;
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
    std::vector<GpuVertex> newVertices;
    newPositions.reserve(oldTotalVerts);
    newNormals.reserve(oldTotalVerts);
    newTangents.reserve(oldTotalVerts);
    newUv0.reserve(oldTotalVerts);
    newUv1.reserve(oldTotalVerts);
    newColors.reserve(oldTotalVerts);
    newVertices.reserve(oldTotalVerts);

    std::vector<unsigned int> localMeshletVerts;
    std::vector<unsigned int> remap;

    auto appendRemapped = [&](auto& dst, const auto& src, uint32_t oldFirst, uint32_t oldCount, uint32_t newFirst,
                              size_t uniqueCount) {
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
            newVertices.insert(newVertices.end(), vertices.begin() + oldFirstVertex,
                               vertices.begin() + oldFirstVertex + oldVertexCount);
            const int64_t delta = static_cast<int64_t>(newFirstVertex) - static_cast<int64_t>(oldFirstVertex);
            for (uint32_t i = draw.firstIndex; i < draw.firstIndex + draw.indexCount; ++i) {
                indices[i] = static_cast<uint32_t>(static_cast<int64_t>(indices[i]) + delta);
            }
            draw.firstVertex = newFirstVertex;
            continue;
        }

        // visit vertices in meshlet order so sequential meshlets stream contiguous vertex runs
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
        appendRemapped(newVertices, vertices, oldFirstVertex, oldVertexCount, newFirstVertex, uniqueCount);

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
    vertices = std::move(newVertices);

    logDebug(std::format("Vertex fetch remap: {} -> {} vertices", oldTotalVerts, newTotalVerts), "AssetLoader");
}

MeshletBuild GeometryStore::buildMeshlets(uint32_t firstIndex, uint32_t indexCount, uint32_t firstVertex,
                                          uint32_t vertexCount) const
{
    ZoneScopedN("GeometryStore::buildMeshlets");
    if (indexCount == 0 || vertexCount == 0 || firstIndex + indexCount > indices.size() ||
        firstVertex + vertexCount > vertices.size()) {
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
    const float* rangePositions = &vertices[firstVertex].pos.x;

    // the Spatial bound uses min_triangles: meshlets may be that small
    const size_t maxMeshlets = meshopt_buildMeshletsBound(indexCount, kMeshletMaxVertices, kMeshletMinTriangles);
    std::vector<meshopt_Meshlet> built(maxMeshlets);
    std::vector<unsigned int> localVertices(indexCount);
    std::vector<unsigned char> localTriangles(indexCount);

    const size_t meshletCount = meshopt_buildMeshletsSpatial(
        built.data(), localVertices.data(), localTriangles.data(), rangeIndices.data(), indexCount, rangePositions,
        vertexCount, sizeof(GpuVertex), kMeshletMaxVertices, kMeshletMinTriangles, kMeshletMaxTriangles,
        kMeshletFillWeight);

    if (meshletCount == 0) {
        return {};
    }

    const meshopt_Meshlet& last = built[meshletCount - 1];
    localVertices.resize(last.vertex_offset + last.vertex_count);
    localTriangles.resize(last.triangle_offset + last.triangle_count * 3);

    MeshletBuild build{.meshlets = {}, .vertices = std::move(localVertices), .triangles = std::move(localTriangles)};
    build.meshlets.reserve(meshletCount);

    for (size_t i = 0; i < meshletCount; ++i) {
        const meshopt_Meshlet& m = built[i];
        meshopt_optimizeMeshletLevel(build.vertices.data() + m.vertex_offset, m.vertex_count,
                                     build.triangles.data() + m.triangle_offset, m.triangle_count,
                                     kMeshletOptimizeLevel);

        const meshopt_Bounds bounds = meshopt_computeMeshletBounds(
            build.vertices.data() + m.vertex_offset, build.triangles.data() + m.triangle_offset, m.triangle_count,
            rangePositions, vertexCount, sizeof(GpuVertex));

        build.meshlets.push_back(GpuMeshletDesc{
            .vertexOffset = m.vertex_offset,
            .triangleOffset = m.triangle_offset,
            .vertexCount = m.vertex_count,
            .triangleCount = m.triangle_count,
            .boundingSphere = glm::vec4{bounds.center[0], bounds.center[1], bounds.center[2], bounds.radius},
        });
    }

    // rebase range-local vertex ids to scratch-absolute after optimize/bounds used them
    for (uint32_t& vertex : build.vertices) {
        vertex += firstVertex;
    }

    logDebug(std::format("Built {} meshlets for index range [{}, {}) ({} meshlet verts, {} local tri corners)",
                          build.meshlets.size(), firstIndex, firstIndex + indexCount, build.vertices.size(),
                          build.triangles.size()),
              "AssetLoader");
    return build;
}

MeshletDraw GeometryStore::appendMeshlets(MeshletBuild&& build)
{
    if (build.meshlets.empty()) {
        return {};
    }
    const uint32_t baseVertexOffset = static_cast<uint32_t>(meshletVertices.size());
    const uint32_t baseTriangleOffset = static_cast<uint32_t>(meshletTriangles.size());
    const MeshletDraw draw{
        .firstMeshlet = static_cast<uint32_t>(meshlets.size()),
        .meshletCount = static_cast<uint32_t>(build.meshlets.size()),
    };

    meshletVertices.insert(meshletVertices.end(), build.vertices.begin(), build.vertices.end());
    meshletTriangles.insert(meshletTriangles.end(), build.triangles.begin(), build.triangles.end());
    for (GpuMeshletDesc& meshlet : build.meshlets) {
        meshlet.vertexOffset += baseVertexOffset;
        meshlet.triangleOffset += baseTriangleOffset;
    }
    meshlets.insert(meshlets.end(), build.meshlets.begin(), build.meshlets.end());
    return draw;
}

MeshletDraw GeometryStore::buildMeshletsForRange(uint32_t firstIndex, uint32_t indexCount, uint32_t firstVertex,
                                                 uint32_t vertexCount)
{
    return appendMeshlets(buildMeshlets(firstIndex, indexCount, firstVertex, vertexCount));
}

void GeometryStore::clearScratch()
{
    auto drop = [](auto& vec) {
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
    drop(vertices);
    drop(meshlets);
    drop(meshletVertices);
    drop(meshletTriangles);
    presentStreams = 0;
    textureRefs = {};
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
