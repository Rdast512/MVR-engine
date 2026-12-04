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

// the triangle's corners as the rasterizer saw them; scalar fields keep every corner in SSA registers (avoids Slang
// dynamic-indexed OpVariable Function arrays when inlined into ray loops)
public struct TriangleCorners
{
    public uint v0; // model-relative vertex indices, in meshlet order (not winding-adjusted)
    public uint v1;
    public uint v2;
    public float3 p0;
    public float3 p1;
    public float3 p2;
    // kept from the position load, so buildSurface does not fetch the vertices again
    public float3 c0;
    public float3 c1;
    public float3 c2;
    public float2 t0;
    public float2 t1;
    public float2 t2;
    public float4 clip0; // jittered; zero for ray hits
    public float4 clip1;
    public float4 clip2;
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

void loadCornerAttribute(DrawContext draw, GpuMeshletDesc meshlet, uint localCorner, out uint vertexIndex,
                         out float3 pos, out float3 color, out float2 texCoord)
{
    vertexIndex = loadMeshletVertexIndex(draw, meshlet, localCorner);
    const GpuVertex vertex = loadVertex(draw, vertexIndex);
    pos = vertex.pos;
    color = unpackColorUnorm8(vertex.color);
    texCoord = loadVertexUv0(draw, vertexIndex, vertex.texCoord);
}

void loadRayCornerAttribute(DrawContext draw, GpuMeshletDesc meshlet, GpuVertex* vertices, uint localCorner,
                            out uint vertexIndex, out float3 color, out float2 texCoord)
{
    vertexIndex = loadMeshletVertexIndex(draw, meshlet, localCorner);
    color = unpackColorUnorm8(vertices[vertexIndex].color);
    texCoord = loadVertexUv0(draw, vertexIndex, vertices[vertexIndex].texCoord);
}

// ids, positions and the attributes loaded with them; projection and facing are the caller's
public TriangleCorners loadCornerVertices(DrawContext draw, uint triangle)
{
    const GpuMeshletDesc meshlet = loadMeshlet(draw);
    const uint3 local = loadMeshletTriangle(draw, meshlet, triangle);
    TriangleCorners corners;
    loadCornerAttribute(draw, meshlet, local.x, corners.v0, corners.p0, corners.c0, corners.t0);
    loadCornerAttribute(draw, meshlet, local.y, corners.v1, corners.p1, corners.c1, corners.t1);
    loadCornerAttribute(draw, meshlet, local.z, corners.v2, corners.p2, corners.c2, corners.t2);
    corners.clip0 = float4(0.0, 0.0, 0.0, 0.0);
    corners.clip1 = float4(0.0, 0.0, 0.0, 0.0);
    corners.clip2 = float4(0.0, 0.0, 0.0, 0.0);
    corners.isFrontFacing = true;
    return corners;
}

// ray-hit corners (m8 MG-P4): uses the hardware-fetched CLAS positions and skips reading GpuVertex::pos (36 B/hit)
public TriangleCorners loadRayCornerVertices(DrawContext draw, uint triangle, float3 p0, float3 p1, float3 p2)
{
    const GpuMeshletDesc meshlet = loadMeshlet(draw);
    const uint3 local = loadMeshletTriangle(draw, meshlet, triangle);
    GpuVertex* vertices = bdaPtr<GpuVertex>(draw.model.vertices);
    TriangleCorners corners;
    loadRayCornerAttribute(draw, meshlet, vertices, local.x, corners.v0, corners.c0, corners.t0);
    loadRayCornerAttribute(draw, meshlet, vertices, local.y, corners.v1, corners.c1, corners.t1);
    loadRayCornerAttribute(draw, meshlet, vertices, local.z, corners.v2, corners.c2, corners.t2);
    corners.p0 = p0;
    corners.p1 = p1;
    corners.p2 = p2;
    corners.clip0 = float4(0.0, 0.0, 0.0, 0.0);
    corners.clip1 = float4(0.0, 0.0, 0.0, 0.0);
    corners.clip2 = float4(0.0, 0.0, 0.0, 0.0);
    corners.isFrontFacing = true;
    return corners;
}

public TriangleCorners loadTriangleCorners(DrawContext draw, GpuCameraData camera, uint triangle)
{
    TriangleCorners corners = loadCornerVertices(draw, triangle);
    const float4x4 worldViewProj = objectToClip(camera, draw.nodeInstance.worldMatrix);
    corners.clip0 = jitterClip(camera, mul(worldViewProj, float4(corners.p0, 1.0)));
    corners.clip1 = jitterClip(camera, mul(worldViewProj, float4(corners.p1, 1.0)));
    corners.clip2 = jitterClip(camera, mul(worldViewProj, float4(corners.p2, 1.0)));
    const bool isFlipped = (draw.nodeInstance.flags & kNodeFlagFlipWinding) != 0;
    corners.isFrontFacing = isFlipped ? isFrontFacingHW(corners.clip0, corners.clip2, corners.clip1)
                                      : isFrontFacingHW(corners.clip0, corners.clip1, corners.clip2);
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
    public float normalVariance; // screen-space tangential normal variance across the pixel (Specular AA)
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
// uv1_* hold the corners' second uv set for those gradients
Surface buildSurfaceAt(DrawContext draw, TriangleCorners corners, Barycentrics bary, out float2 uv1_0,
                       out float2 uv1_1, out float2 uv1_2, out float3 n0, out float3 n1, out float3 n2,
                       out float3 objectNormal, out float3x3 toWorldNormal, out bool hasVertexNormal,
                       bool needsTangents, bool needsUv1)
{
    const float4x4 world = draw.nodeInstance.worldMatrix;
    const float3 objectPos = interpolate(bary, corners.p0, corners.p1, corners.p2);

    Surface surface;
    surface.isFrontFacing = corners.isFrontFacing;
    surface.position = mul(world, float4(objectPos, 1.0)).xyz;
    surface.prevPosition = mul(draw.nodeInstance.prevWorldMatrix, float4(objectPos, 1.0)).xyz;

    n0 = loadVertexNormal(draw, corners.v0);
    n1 = loadVertexNormal(draw, corners.v1);
    n2 = loadVertexNormal(draw, corners.v2);
    const float4 tan0 = needsTangents ? loadVertexTangent(draw, corners.v0) : float4(0.0, 0.0, 0.0, 0.0);
    const float4 tan1 = needsTangents ? loadVertexTangent(draw, corners.v1) : float4(0.0, 0.0, 0.0, 0.0);
    const float4 tan2 = needsTangents ? loadVertexTangent(draw, corners.v2) : float4(0.0, 0.0, 0.0, 0.0);
    uv1_0 = needsUv1 ? loadVertexUv1(draw, corners.v0) : float2(0.0, 0.0);
    uv1_1 = needsUv1 ? loadVertexUv1(draw, corners.v1) : float2(0.0, 0.0);
    uv1_2 = needsUv1 ? loadVertexUv1(draw, corners.v2) : float2(0.0, 0.0);

    // front faces wind counter-clockwise in object space; the normal matrix keeps it outward under mirroring
    toWorldNormal = normalMatrix(world);
    const float facing = corners.isFrontFacing ? 1.0 : -1.0;
    const float3 worldGeoNormal = mul(toWorldNormal, cross(corners.p1 - corners.p0, corners.p2 - corners.p0));
    objectNormal = interpolate(bary, n0, n1, n2);
    const float geoLenSq = dot(worldGeoNormal, worldGeoNormal);
    const bool hasGeoNormal = geoLenSq > kMinGeoNormalLengthSq;
    hasVertexNormal = dot(objectNormal, objectNormal) > 0.0;
    const float3 vertexNormal =
        hasVertexNormal ? normalize(mul(toWorldNormal, objectNormal)) * facing : kFallbackNormal;
    // slivers underflow the cross product: the vertex normal stands in
    surface.geoNormal = hasGeoNormal ? worldGeoNormal * (rsqrt(geoLenSq) * facing) : vertexNormal;
    surface.normal = hasVertexNormal ? vertexNormal : surface.geoNormal;
    surface.normalVariance = 0.0;

    surface.tangent = float4(0.0, 0.0, 0.0, 0.0);
    if (needsTangents)
    {
        const float4 objectTangent = interpolate(bary, tan0, tan1, tan2);
        if (dot(objectTangent.xyz, objectTangent.xyz) > 0.0)
        {
            // mirroring reverses the bitangent's handedness
            const bool isFlipped = (draw.nodeInstance.flags & kNodeFlagFlipWinding) != 0;
            const float sign = (objectTangent.w < 0.0 ? -1.0 : 1.0) * (isFlipped ? -1.0 : 1.0);
            surface.tangent = float4(normalize(mul((float3x3)world, objectTangent.xyz)), sign);
        }
    }

    surface.color = interpolate(bary, corners.c0, corners.c1, corners.c2);
    surface.uv0 = interpolate(bary, corners.t0, corners.t1, corners.t2);
    surface.uv1 = needsUv1 ? interpolate(bary, uv1_0, uv1_1, uv1_2) : float2(0.0, 0.0);
    return surface;
}

// Scale-invariant screen-space tangential normal variance across one raster pixel (for geometric Specular AA).
float computeNormalVariance(float3x3 toWorldNormal, float3 objectNormal, float3 n0, float3 n1, float3 n2,
                            Barycentrics bary)
{
    const float3 centerW = mul(toWorldNormal, objectNormal);
    const float centerLenSq = dot(centerW, centerW);
    if (!(centerLenSq > 1.0e-12))
    {
        return 0.0;
    }
    const float invLen = rsqrt(centerLenSq);
    const float3 dndx = mul(toWorldNormal, interpolateDdx(bary, n0, n1, n2)) * invLen;
    const float3 dndy = mul(toWorldNormal, interpolateDdy(bary, n0, n1, n2)) * invLen;
    const float3 nUnit = centerW * invLen;
    const float3 tDndx = dndx - nUnit * dot(nUnit, dndx);
    const float3 tDndy = dndy - nUnit * dot(nUnit, dndy);
    return dot(tDndx, tDndx) + dot(tDndy, tDndy);
}

// vis-buffer pixel: exact screen gradients from the barycentric derivatives
public Surface buildSurface(DrawContext draw, TriangleCorners corners, Barycentrics bary,
                            bool needsTangents = true, bool needsUv1 = true)
{
    float2 uv1_0;
    float2 uv1_1;
    float2 uv1_2;
    float3 n0;
    float3 n1;
    float3 n2;
    float3 objectNormal;
    float3x3 toWorldNormal;
    bool hasVertexNormal;
    Surface surface = buildSurfaceAt(draw, corners, bary, uv1_0, uv1_1, uv1_2, n0, n1, n2, objectNormal,
                                     toWorldNormal, hasVertexNormal, needsTangents, needsUv1);
    surface.normalVariance =
        hasVertexNormal ? computeNormalVariance(toWorldNormal, objectNormal, n0, n1, n2, bary) : 0.0;
    surface.uv0Ddx = interpolateDdx(bary, corners.t0, corners.t1, corners.t2);
    surface.uv0Ddy = interpolateDdy(bary, corners.t0, corners.t1, corners.t2);
    if (needsUv1)
    {
        surface.uv1Ddx = interpolateDdx(bary, uv1_0, uv1_1, uv1_2);
        surface.uv1Ddy = interpolateDdy(bary, uv1_0, uv1_1, uv1_2);
    }
    else
    {
        surface.uv1Ddx = float2(0.0, 0.0);
        surface.uv1Ddy = float2(0.0, 0.0);
    }
    return surface;
}

float uvAreaDouble(float2 a, float2 b, float2 c)
{
    const float2 e1 = b - a;
    const float2 e2 = c - a;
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

    const float3 objectPos = interpolate(bary, corners.p0, corners.p1, corners.p2);
    const float3x3 toWorld = (float3x3)objectToWorld;
    // inverse-transpose of objectToWorld: normalMatrix()'s direction, mirrored or not
    const float3x3 toWorldNormal = transpose((float3x3)worldToObject);
    const float3 edge1 = corners.p1 - corners.p0;
    const float3 edge2 = corners.p2 - corners.p0;
    const float3 worldGeoNormal = mul(toWorldNormal, cross(edge1, edge2));
    const bool isFrontFacing = dot(worldGeoNormal, rayDirection) < 0.0;
    const float facing = isFrontFacing ? 1.0 : -1.0;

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
        const float3 n0 = loadVertexNormal(draw, corners.v0);
        const float3 n1 = loadVertexNormal(draw, corners.v1);
        const float3 n2 = loadVertexNormal(draw, corners.v2);
        const float3 objectNormal = interpolate(bary, n0, n1, n2);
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
        const float4 tan0 = loadVertexTangent(draw, corners.v0);
        const float4 tan1 = loadVertexTangent(draw, corners.v1);
        const float4 tan2 = loadVertexTangent(draw, corners.v2);
        const float4 objectTangent = interpolate(bary, tan0, tan1, tan2);
        if (dot(objectTangent.xyz, objectTangent.xyz) > 0.0)
        {
            const bool isFlipped = (draw.nodeInstance.flags & kNodeFlagFlipWinding) != 0;
            const float sign = (objectTangent.w < 0.0 ? -1.0 : 1.0) * (isFlipped ? -1.0 : 1.0);
            surface.tangent = float4(normalize(mul(toWorld, objectTangent.xyz)), sign);
        }
    }

    surface.color = interpolate(bary, corners.c0, corners.c1, corners.c2);
    surface.uv0 = interpolate(bary, corners.t0, corners.t1, corners.t2);

    float2 uv1_0 = float2(0.0, 0.0);
    float2 uv1_1 = float2(0.0, 0.0);
    float2 uv1_2 = float2(0.0, 0.0);
    if (needsUv1)
    {
        uv1_0 = loadVertexUv1(draw, corners.v0);
        uv1_1 = loadVertexUv1(draw, corners.v1);
        uv1_2 = loadVertexUv1(draw, corners.v2);
        surface.uv1 = interpolate(bary, uv1_0, uv1_1, uv1_2);
    }
    else
    {
        surface.uv1 = float2(0.0, 0.0);
    }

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
            foot0 = invFootScale * sqrt(uvAreaDouble(corners.t0, corners.t1, corners.t2));
            if (needsUv1)
            {
                foot1 = invFootScale * sqrt(uvAreaDouble(uv1_0, uv1_1, uv1_2));
            }
        }
    }
    surface.uv0Ddx = float2(foot0, 0.0);
    surface.uv0Ddy = float2(0.0, foot0);
    surface.uv1Ddx = float2(foot1, 0.0);
    surface.uv1Ddy = float2(0.0, foot1);
    surface.normalVariance = 0.0;
    return surface;
}
