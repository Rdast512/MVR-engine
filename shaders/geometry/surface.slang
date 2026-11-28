module surface;

import types;
import core.binding;
import core.frame;
import core.math;
import core.culling;
import geometry.mesh;
import geometry.visbuffer;

// one triangle's surface at a pixel, rebuilt from (node instance, meshlet, triangle): the vis-buffer resolve here,
// ray hits (M2 decodeHit) with ray barycentrics and ray-cone gradients

// the triangle's corners as the rasterizer saw them
public struct TriangleCorners
{
    public uint3 vertexIndex; // model-relative, in meshlet order (not winding-adjusted)
    public float3 objectPos[3];
    // kept from the position load, so buildSurface does not fetch the vertices again
    public float3 color[3];
    public float2 texCoord[3];
    public float4 clip[3];      // jittered; zero for ray hits
    // front face of the winding the rasterizer received (FlipWinding applied), or the face a ray hit
    public bool isFrontFacing;
};

// per-primitive FP32 UV0 fallback when half2 precision is insufficient; otherwise unpack GpuVertex::texCoord
public float2 loadVertexUv0(DrawContext draw, uint vertexIndex, uint packedHalf)
{
    if (draw.primitive.uv0FloatOffset != kNoneIndex)
    {
        return bdaPtr<float2>(draw.model.uvFloat)[draw.primitive.uv0FloatOffset +
                                                  (vertexIndex - draw.primitive.firstVertex)];
    }
    return unpackHalf2x16(packedHalf);
}

// ids, positions and the attributes loaded with them; projection and facing are the caller's
public TriangleCorners loadCornerVertices(DrawContext draw, uint triangle)
{
    const GpuMeshletDesc meshlet = loadMeshlet(draw);
    const uint3 local = loadMeshletTriangle(draw, meshlet, triangle);
    TriangleCorners corners;
    [unroll]
    for (uint i = 0; i < 3; ++i)
    {
        const uint vertexIndex = loadMeshletVertexIndex(draw, meshlet, local[i]);
        corners.vertexIndex[i] = vertexIndex;
        const GpuVertex vertex = loadVertex(draw, vertexIndex);
        corners.objectPos[i] = vertex.pos;
        corners.color[i] = unpackColorUnorm8(vertex.color);
        corners.texCoord[i] = loadVertexUv0(draw, vertexIndex, vertex.texCoord);
        corners.clip[i] = float4(0.0, 0.0, 0.0, 0.0);
    }
    corners.isFrontFacing = true;
    return corners;
}

// ray-hit corners (m8 MG-P4): uses the hardware-fetched CLAS positions and skips reading GpuVertex::pos (36 B/hit)
public TriangleCorners loadRayCornerVertices(DrawContext draw, uint triangle, float3 objectPos[3])
{
    const GpuMeshletDesc meshlet = loadMeshlet(draw);
    const uint3 local = loadMeshletTriangle(draw, meshlet, triangle);
    GpuVertex* vertices = bdaPtr<GpuVertex>(draw.model.vertices);
    TriangleCorners corners;
    [unroll]
    for (uint i = 0; i < 3; ++i)
    {
        const uint vertexIndex = loadMeshletVertexIndex(draw, meshlet, local[i]);
        corners.vertexIndex[i] = vertexIndex;
        corners.objectPos[i] = objectPos[i];
        corners.color[i] = unpackColorUnorm8(vertices[vertexIndex].color);
        corners.texCoord[i] = loadVertexUv0(draw, vertexIndex, vertices[vertexIndex].texCoord);
        corners.clip[i] = float4(0.0, 0.0, 0.0, 0.0);
    }
    corners.isFrontFacing = true;
    return corners;
}

public TriangleCorners loadTriangleCorners(DrawContext draw, GpuCameraData camera, uint triangle)
{
    TriangleCorners corners = loadCornerVertices(draw, triangle);
    const float4x4 worldViewProj = objectToClip(camera, draw.nodeInstance.worldMatrix);
    [unroll]
    for (uint i = 0; i < 3; ++i)
    {
        corners.clip[i] = jitterClip(camera, mul(worldViewProj, float4(corners.objectPos[i], 1.0)));
    }
    const bool isFlipped = (draw.nodeInstance.flags & kNodeFlagFlipWinding) != 0;
    corners.isFrontFacing = isFlipped ? isFrontFacingHW(corners.clip[0], corners.clip[2], corners.clip[1])
                                      : isFrontFacingHW(corners.clip[0], corners.clip[1], corners.clip[2]);
    return corners;
}

public struct Surface
{
    public float3 position;     // world
    public float3 prevPosition; // world, previous instance transform
    public float3 geoNormal;    // world, toward the viewer's side for visible back faces
    public float3 normal;       // world vertex normal, facing-corrected; geoNormal when the mesh has none
    public float4 tangent;      // world xyz, w = bitangent sign; w = 0 when the mesh has none
    public float3 color;        // COLOR_0
    public float2 uv0;
    public float2 uv1;
    public float2 uv0Ddx;
    public float2 uv1Ddx;
    public float2 uv0Ddy;
    public float2 uv1Ddy;
    public bool isFrontFacing;
};

// a sentinel row in an optional stream means the primitive has no such attribute
float3 loadVertexNormal(DrawContext draw, uint vertexIndex)
{
    return (draw.model.attributeMask & kModelAttributeNormals) != 0
        ? unpackOct16OrZero(bdaPtr<uint>(draw.model.normals)[vertexIndex])
        : float3(0.0, 0.0, 0.0);
}

float4 loadVertexTangent(DrawContext draw, uint vertexIndex)
{
    return (draw.model.attributeMask & kModelAttributeTangents) != 0
        ? unpackTangent32(bdaPtr<uint>(draw.model.tangents)[vertexIndex])
        : float4(0.0, 0.0, 0.0, 0.0);
}

public float2 loadVertexUv1(DrawContext draw, uint vertexIndex)
{
    if (draw.primitive.uv1FloatOffset != kNoneIndex)
    {
        return bdaPtr<float2>(draw.model.uvFloat)[draw.primitive.uv1FloatOffset +
                                                  (vertexIndex - draw.primitive.firstVertex)];
    }
    return (draw.model.attributeMask & kModelAttributeUv1) != 0
        ? unpackHalf2x16(bdaPtr<uint>(draw.model.uv1)[vertexIndex])
        : float2(0.0, 0.0);
}

// below this normalize can return inf or NaN
static const float kMinGeoNormalLengthSq = 1e-30;
// degenerate triangle without vertex normals: any unit vector keeps the guides finite
static const float3 kFallbackNormal = float3(0.0, 0.0, 1.0);
// grazing hits: bounds the 1/sqrt(cos) growth of the ray-cone footprint
static const float kMinConeCosine = 1e-4;

// everything but the uv gradients, which raster and rays derive differently; bary.ddx/ddy are not read.
// uv1 holds the corners' second uv set for those gradients
Surface buildSurfaceAt(DrawContext draw, TriangleCorners corners, Barycentrics bary, out float2 uv1[3],
                       bool needsTangents, bool needsUv1)
{
    const float4x4 world = draw.nodeInstance.worldMatrix;
    const float3 objectPos = interpolate(bary, corners.objectPos[0], corners.objectPos[1], corners.objectPos[2]);

    Surface surface;
    surface.isFrontFacing = corners.isFrontFacing;
    surface.position = mul(world, float4(objectPos, 1.0)).xyz;
    surface.prevPosition = mul(draw.nodeInstance.prevWorldMatrix, float4(objectPos, 1.0)).xyz;

    float3 normals[3];
    float4 tangents[3];
    [unroll]
    for (uint i = 0; i < 3; ++i)
    {
        normals[i] = loadVertexNormal(draw, corners.vertexIndex[i]);
        tangents[i] = needsTangents ? loadVertexTangent(draw, corners.vertexIndex[i]) : float4(0.0, 0.0, 0.0, 0.0);
        uv1[i] = needsUv1 ? loadVertexUv1(draw, corners.vertexIndex[i]) : float2(0.0, 0.0);
    }

    // front faces wind counter-clockwise in object space; the normal matrix keeps it outward under mirroring
    const float3x3 toWorldNormal = normalMatrix(world);
    const float facing = corners.isFrontFacing ? 1.0 : -1.0;
    const float3 worldGeoNormal = mul(
        toWorldNormal, cross(corners.objectPos[1] - corners.objectPos[0], corners.objectPos[2] - corners.objectPos[0]));
    const float3 objectNormal = interpolate(bary, normals[0], normals[1], normals[2]);
    const float geoLenSq = dot(worldGeoNormal, worldGeoNormal);
    const bool hasGeoNormal = geoLenSq > kMinGeoNormalLengthSq;
    const bool hasVertexNormal = dot(objectNormal, objectNormal) > 0.0;
    const float3 vertexNormal =
        hasVertexNormal ? normalize(mul(toWorldNormal, objectNormal)) * facing : kFallbackNormal;
    // slivers underflow the cross product: the vertex normal stands in
    surface.geoNormal = hasGeoNormal ? worldGeoNormal * (rsqrt(geoLenSq) * facing) : vertexNormal;
    surface.normal = hasVertexNormal ? vertexNormal : surface.geoNormal;

    surface.tangent = float4(0.0, 0.0, 0.0, 0.0);
    if (needsTangents)
    {
        const float4 objectTangent = interpolate(bary, tangents[0], tangents[1], tangents[2]);
        if (dot(objectTangent.xyz, objectTangent.xyz) > 0.0)
        {
            // mirroring reverses the bitangent's handedness
            const bool isFlipped = (draw.nodeInstance.flags & kNodeFlagFlipWinding) != 0;
            const float sign = (objectTangent.w < 0.0 ? -1.0 : 1.0) * (isFlipped ? -1.0 : 1.0);
            surface.tangent = float4(normalize(mul((float3x3)world, objectTangent.xyz)), sign);
        }
    }

    surface.color = interpolate(bary, corners.color[0], corners.color[1], corners.color[2]);
    surface.uv0 = interpolate(bary, corners.texCoord[0], corners.texCoord[1], corners.texCoord[2]);
    surface.uv1 = needsUv1 ? interpolate(bary, uv1[0], uv1[1], uv1[2]) : float2(0.0, 0.0);
    return surface;
}

// vis-buffer pixel: exact screen gradients from the barycentric derivatives
public Surface buildSurface(DrawContext draw, TriangleCorners corners, Barycentrics bary,
                            bool needsTangents = true, bool needsUv1 = true)
{
    float2 uv1[3];
    Surface surface = buildSurfaceAt(draw, corners, bary, uv1, needsTangents, needsUv1);
    surface.uv0Ddx = interpolateDdx(bary, corners.texCoord[0], corners.texCoord[1], corners.texCoord[2]);
    surface.uv0Ddy = interpolateDdy(bary, corners.texCoord[0], corners.texCoord[1], corners.texCoord[2]);
    if (needsUv1)
    {
        surface.uv1Ddx = interpolateDdx(bary, uv1[0], uv1[1], uv1[2]);
        surface.uv1Ddy = interpolateDdy(bary, uv1[0], uv1[1], uv1[2]);
    }
    else
    {
        surface.uv1Ddx = float2(0.0, 0.0);
        surface.uv1Ddy = float2(0.0, 0.0);
    }
    return surface;
}

float uvAreaDouble(float2 uv[3])
{
    const float2 e1 = uv[1] - uv[0];
    const float2 e2 = uv[2] - uv[0];
    return abs(e1.x * e2.y - e1.y * e2.x);
}

// ray hit: uses hit objectToWorld / worldToObject directly, skips prevPosition and normalMatrix() cofactor ALU,
// and derives isotropic gradients from the ray-cone width
public Surface buildRaySurface(DrawContext draw, TriangleCorners corners, float2 hitBarycentrics, float coneWidth,
                               float3 rayDirection, float3x4 objectToWorld, float3x4 worldToObject,
                               bool needsTangents = true, bool needsUv1 = true, bool needsNormals = true)
{
    Barycentrics bary;
    bary.lambda = float3(1.0 - hitBarycentrics.x - hitBarycentrics.y, hitBarycentrics.x, hitBarycentrics.y);
    bary.ddx = float3(0.0, 0.0, 0.0);
    bary.ddy = float3(0.0, 0.0, 0.0);

    const float3 objectPos = interpolate(bary, corners.objectPos[0], corners.objectPos[1], corners.objectPos[2]);
    const float3x3 toWorld = (float3x3)objectToWorld;
    // inverse-transpose of objectToWorld: normalMatrix()'s direction, mirrored or not
    const float3x3 toWorldNormal = transpose((float3x3)worldToObject);
    const float3 edge1 = corners.objectPos[1] - corners.objectPos[0];
    const float3 edge2 = corners.objectPos[2] - corners.objectPos[0];
    const float3 worldGeoNormal = mul(toWorldNormal, cross(edge1, edge2));
    const bool isFrontFacing = dot(worldGeoNormal, rayDirection) < 0.0;
    const float facing = isFrontFacing ? 1.0 : -1.0;

    float3 normals[3];
    float4 tangents[3];
    float2 uv1[3];
    [unroll]
    for (uint i = 0; i < 3; ++i)
    {
        normals[i] = needsNormals ? loadVertexNormal(draw, corners.vertexIndex[i]) : float3(0.0, 0.0, 0.0);
        tangents[i] = needsTangents ? loadVertexTangent(draw, corners.vertexIndex[i]) : float4(0.0, 0.0, 0.0, 0.0);
        uv1[i] = needsUv1 ? loadVertexUv1(draw, corners.vertexIndex[i]) : float2(0.0, 0.0);
    }

    Surface surface;
    surface.isFrontFacing = isFrontFacing;
    surface.position = mul(objectToWorld, float4(objectPos, 1.0));
    surface.prevPosition = float3(0.0, 0.0, 0.0);

    const float geoLenSq = dot(worldGeoNormal, worldGeoNormal);
    const bool hasGeoNormal = geoLenSq > kMinGeoNormalLengthSq;
    float3 vertexNormal = kFallbackNormal;
    bool hasVertexNormal = false;
    if (needsNormals)
    {
        const float3 objectNormal = interpolate(bary, normals[0], normals[1], normals[2]);
        hasVertexNormal = dot(objectNormal, objectNormal) > 0.0;
        if (hasVertexNormal)
        {
            vertexNormal = normalize(mul(toWorldNormal, objectNormal)) * facing;
        }
    }
    surface.geoNormal = hasGeoNormal ? worldGeoNormal * (rsqrt(geoLenSq) * facing) : vertexNormal;
    surface.normal = hasVertexNormal ? vertexNormal : surface.geoNormal;

    surface.tangent = float4(0.0, 0.0, 0.0, 0.0);
    if (needsTangents)
    {
        const float4 objectTangent = interpolate(bary, tangents[0], tangents[1], tangents[2]);
        if (dot(objectTangent.xyz, objectTangent.xyz) > 0.0)
        {
            const bool isFlipped = (draw.nodeInstance.flags & kNodeFlagFlipWinding) != 0;
            const float sign = (objectTangent.w < 0.0 ? -1.0 : 1.0) * (isFlipped ? -1.0 : 1.0);
            surface.tangent = float4(normalize(mul(toWorld, objectTangent.xyz)), sign);
        }
    }

    surface.color = interpolate(bary, corners.color[0], corners.color[1], corners.color[2]);
    surface.uv0 = interpolate(bary, corners.texCoord[0], corners.texCoord[1], corners.texCoord[2]);
    surface.uv1 = needsUv1 ? interpolate(bary, uv1[0], uv1[1], uv1[2]) : float2(0.0, 0.0);

    float foot0 = 0.0;
    float foot1 = 0.0;
    if (coneWidth > 0.0)
    {
        const float worldArea = length(cross(mul(toWorld, edge1), mul(toWorld, edge2)));
        if (worldArea > 0.0)
        {
            // a tilted surface stretches the footprint along one axis by 1/cos: sqrt keeps the area
            const float cosine = max(abs(dot(rayDirection, surface.geoNormal)), kMinConeCosine);
            const float invFootScale = coneWidth * rsqrt(cosine * worldArea);
            foot0 = invFootScale * sqrt(uvAreaDouble(corners.texCoord));
            if (needsUv1)
            {
                foot1 = invFootScale * sqrt(uvAreaDouble(uv1));
            }
        }
    }
    surface.uv0Ddx = float2(foot0, 0.0);
    surface.uv0Ddy = float2(0.0, foot0);
    surface.uv1Ddx = float2(foot1, 0.0);
    surface.uv1Ddy = float2(0.0, foot1);
    return surface;
}
