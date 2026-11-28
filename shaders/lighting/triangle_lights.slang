module triangle_lights;

import types;
import core.binding;
import core.frame;
import core.math;
import geometry.hit;
import lighting.lights;

// emissive-triangle lights (spec/m7/e2_emissive_triangles.md): world rows of type Triangle, a ray hit -> the light it
// names, and the area sample RTXDI scores. The sampling follows TriangleLight in the RTXDI sample
// (reference/RTXDI/Samples/FullSample/Shaders/PolymorphicLight.hlsli, HelperFunctions.hlsli; NVIDIA RTX SDKs license),
// with one deviation: a double-sided material emits from both faces

// what a hit needs to name its light; filled once per dispatch
public struct TriangleLightTable
{
    public uint64_t rayInstances;      // GpuRayInstance[]
    public uint64_t rayInstanceLights; // uint[], parallel: first triangle-region row or kNoneIndex
    public uint64_t nodeInstances;
    public uint64_t models;
    public uint64_t primitives;
    public uint firstLight; // world row of triangle light 0
    public uint lightCount; // 0 while the triangle lights are not sampled: no hit names a light
};

public TriangleLightTable loadTriangleLightTable(GpuFrameRoot root)
{
    TriangleLightTable table;
    table.rayInstances = root.rayInstances;
    table.rayInstanceLights = root.rayInstanceLights;
    table.nodeInstances = root.nodeInstances;
    table.models = root.models;
    table.primitives = root.primitives;
    table.firstLight = root.firstTriangleLight;
    table.lightCount = (root.frameFlags & kFrameFlagTriangleLightsUnsampled) != 0 ? 0 : root.triangleLightCount;
    return table;
}

// a ray instance's triangle-light header: kNoneIndex unless emissive; high bit set -> sparse remap offset
public uint rayInstanceLightEntry(TriangleLightTable table, uint rayInstance)
{
    if (table.lightCount == 0)
    {
        return kNoneIndex;
    }
    return bdaPtr<uint>(table.rayInstanceLights)[rayInstance];
}

// world row of the triangle light a hit names using already-loaded draw context, or kNoneIndex
public uint hitLightIndexForDraw(TriangleLightTable table, DrawContext draw, RayHit hit)
{
    const uint entry = rayInstanceLightEntry(table, hit.rayInstance);
    if (entry == kNoneIndex)
    {
        return kNoneIndex;
    }
    GpuMeshletDesc* meshlets = bdaPtr<GpuMeshletDesc>(draw.model.meshlets);
    const uint firstMeshlet = draw.primitive.firstMeshlet;
    const uint corner = meshlets[hit.meshletRow].triangleOffset - meshlets[firstMeshlet].triangleOffset;
    const uint localTri = corner / 3 + hit.triangle;
    if ((entry & kRayInstanceLightSparseBit) != 0)
    {
        const uint remapOffset = entry & ~kRayInstanceLightSparseBit;
        const uint triRow = bdaPtr<uint>(table.rayInstanceLights)[remapOffset + localTri];
        return triRow == kNoneIndex ? kNoneIndex : table.firstLight + triRow;
    }
    return table.firstLight + entry + localTri;
}

// world row of the triangle light a hit names, or kNoneIndex. A primitive's triangles are stored in meshlet order
// (GeometryStore), so the hit meshlet's triangleOffset gives its place in the primitive
public uint hitLightIndex(TriangleLightTable table, RayHit hit)
{
    const uint entry = rayInstanceLightEntry(table, hit.rayInstance);
    if (entry == kNoneIndex)
    {
        return kNoneIndex;
    }
    const GpuRayInstance instance = bdaPtr<GpuRayInstance>(table.rayInstances)[hit.rayInstance];
    const uint modelIndex = bdaPtr<GpuNodeInstance>(table.nodeInstances)[instance.nodeInstanceIndex].modelIndex;
    GpuMeshletDesc* meshlets = bdaPtr<GpuMeshletDesc>(bdaPtr<GpuModel>(table.models)[modelIndex].meshlets);
    const uint firstMeshlet = bdaPtr<GpuPrimitive>(table.primitives)[instance.primitiveRow].firstMeshlet;
    const uint corner = meshlets[hit.meshletRow].triangleOffset - meshlets[firstMeshlet].triangleOffset;
    const uint localTri = corner / 3 + hit.triangle;
    if ((entry & kRayInstanceLightSparseBit) != 0)
    {
        const uint remapOffset = entry & ~kRayInstanceLightSparseBit;
        const uint triRow = bdaPtr<uint>(table.rayInstanceLights)[remapOffset + localTri];
        return triRow == kNoneIndex ? kNoneIndex : table.firstLight + triRow;
    }
    return table.firstLight + entry + localTri;
}

// true when the hit triangle is a sampled light (one emission rule)
public bool isLightHit(TriangleLightTable table, RayHit hit)
{
    return hitLightIndex(table, hit) != kNoneIndex;
}

// uniform point on a triangle: barycentrics of (v0, v1, v2) from u in [0, 1)^2 (SampleTriangle)
public float3 sampleTriangleBarycentrics(float2 u)
{
    const float root = sqrt(u.x);
    return float3(1.0 - root, root * (1.0 - u.y), root * u.y);
}

// inverse of sampleTriangleBarycentrics (RandomFromBarycentric), so a BRDF hit is a sample RTXDI can replay
public float2 triangleRandFromBarycentrics(float3 barycentrics)
{
    const float root = 1.0 - barycentrics.x;
    return float2(root * root, root > 0.0 ? barycentrics.z / root : 0.0);
}

// a world row read as the triangle it holds (type Triangle)
public GpuTriangleLight asTriangleLight(GpuLight light)
{
    return reinterpret<GpuTriangleLight>(light);
}

public struct TriangleLightSample
{
    public float3 position;
    public float3 l; // unit, toward the light
    public float distance;
    // reciprocal solid-angle pdf (cos * area / d^2) of the point seen from the surface; 0: no emitting face
    public float invSolidAnglePdf;
    public float3 radiance; // emitted toward the surface
};

// the point u maps to, as seen from surfacePosition; doubleArea cancels in cosine * area
public TriangleLightSample sampleTriangleLight(GpuTriangleLight light, float3 surfacePosition, float2 u)
{
    const float3 barycentrics = sampleTriangleBarycentrics(u);
    TriangleLightSample sample = {};
    sample.position = light.v0 + light.edge1 * barycentrics.y + light.edge2 * barycentrics.z;
    const float3 toLight = sample.position - surfacePosition;
    const float distSq = dot(toLight, toLight);
    if (!(distSq > 0.0))
    {
        return sample;
    }
    const float invDist = rsqrt(distSq);
    sample.distance = distSq * invDist;
    sample.l = toLight * invDist;
    const float3 scaledNormal = cross(light.edge1, light.edge2);
    // cross(edge1, edge2) is the front face's normal unless the placement mirrors
    const float facing = (light.flags & kTriangleLightFlagMirrored) != 0 ? -1.0 : 1.0;
    const float signedNdotL = facing * dot(sample.l, -scaledNormal);
    const float nDotL = (light.flags & kTriangleLightFlagDoubleSided) != 0 ? abs(signedNdotL) : signedNdotL;
    if (!(nDotL > 0.0))
    {
        return sample;
    }
    // 1 / solidAnglePdf = (cos * area) / d^2 = 0.5 * |dot(l, cross(e1, e2))| * invDist^2 (zero divisions)
    const float invPdf = 0.5 * nDotL * (invDist * invDist);
    if (!(invPdf > 0.0))
    {
        return sample;
    }
    sample.invSolidAnglePdf = invPdf;
    sample.radiance = light.radiance;
    return sample;
}

// the light's weight for every surface inside a sphere (TriangleLight::GetWeightForVolume): radiance times the solid
// angle area / d^2 at the mean distance, at most a hemisphere. Zero when the whole sphere lies behind a one-sided
// triangle's emitting face
public float triangleLightWeightForVolume(GpuTriangleLight light, float3 center, float radius)
{
    const float3 scaledNormal = cross(light.edge1, light.edge2);
    const float doubleArea = length(scaledNormal);
    if (doubleArea <= 0.0)
    {
        return 0.0;
    }
    if ((light.flags & kTriangleLightFlagDoubleSided) == 0)
    {
        const float facing = (light.flags & kTriangleLightFlagMirrored) != 0 ? -1.0 : 1.0;
        if (facing * dot(center - light.v0, scaledNormal) < -radius * doubleArea)
        {
            return 0.0;
        }
    }
    const float3 centroid = light.v0 + (light.edge1 + light.edge2) * (1.0 / 3.0);
    const float meanDistance = averageDistanceToVolume(length(centroid - center), radius);
    const float solidAngle = min(0.5 * doubleArea / (meanDistance * meanDistance), 2.0 * kPi);
    return solidAngle * luminance(light.radiance);
}
