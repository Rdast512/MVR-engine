#include "types.slang"
#include "core/binding.slang"
#include "core/math.slang"
#include "geometry/mesh.slang"
#include "material/brdf.slang"

// Async-compute world-space light preparation (64 threads):
// Transforms model-space punctual GpuLight[] and per-model GpuEmissiveTriangle[] through host-written GpuObjectUB[]
// (zero race with graphics scene_update) into contiguous:
//   [0 .. punctualLocal)                                 : point & spot lights
//   [punctualLocal .. punctualLocal + emissiveTriCount)  : emissive triangles
//   [localCount .. localCount + punctualInfinite)        : directional lights
//   [localCount + punctualInfinite]                      : optional fallback sun

struct LightWorldPushData
{
    uint64_t frameRoot;
    uint64_t sourceIndexMap;  // uint[punctualLocal + punctualInfinite]: maps slot -> GpuFrameRoot.lights
    uint64_t emissiveBatches; // GpuEmissiveLightBatch[emissiveBatchCount]
    uint64_t outWorldLights;  // GpuWorldLight[totalLightCount]
    uint punctualLocalCount;
    uint emissiveTriCount;
    uint punctualInfiniteCount;
    uint emissiveBatchCount;
    uint totalLightCount;
    uint hasFallbackSun;
    uint pad0;
    uint pad1;
    // Fallback sun directional light authored in world space (used when enabled or scene has 0 punctual lights)
    float3 sunDirection; // unit direction light rays travel (toward ground)
    float sunIntensity;
    float3 sunColor;
    float sunAngularRadius; // radians (0 = sharp shadows, ~0.00465 = sun disk)
};

[[vk::push_constant]] ConstantBuffer<LightWorldPushData> push;

static const uint kEntityFlagActive = 1u << 0;

float4x4 affineToMat4(float4 rows[3])
{
    return float4x4(
        rows[0],
        rows[1],
        rows[2],
        float4(0.0, 0.0, 0.0, 1.0));
}

float2 applyEmissiveUvMatrix(GpuUvMatrix m, float2 uv)
{
    const float3 p = float3(uv, 1.0);
    return float2(dot(m.row0, p), dot(m.row1, p));
}

GpuWorldLight makeEmptyWorldLight()
{
    GpuWorldLight empty;
    empty.position = float3(0.0, 0.0, 0.0);
    empty.range = 0.0;
    empty.direction = float3(0.0, -1.0, 0.0);
    empty.intensity = 0.0;
    empty.color = float3(0.0, 0.0, 0.0);
    empty.type = kLightTypePoint;
    empty.cosInner = 1.0;
    empty.cosOuter = 0.70710678;
    empty.flags = 0u;
    empty.flux = 0.0;
    empty.edge2 = float3(0.0, 0.0, 0.0);
    empty.emissiveTex = kNoneIndex;
    empty.uv0 = float2(0.0, 0.0);
    empty.uv1 = float2(0.0, 0.0);
    empty.uv2 = float2(0.0, 0.0);
    empty.emissiveSamp = kNoneIndex;
    empty.pad0 = 0u;
    return empty;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void lightWorldMain(uint3 tid : SV_DispatchThreadID)
{
    const uint outIdx = tid.x;
    if (outIdx >= push.totalLightCount)
    {
        return;
    }

    GpuWorldLight* dst = bdaPtr<GpuWorldLight>(push.outWorldLights);
    const uint localCount = push.punctualLocalCount + push.emissiveTriCount;
    const uint sceneTotal = localCount + push.punctualInfiniteCount;

    // 1. Optional fallback sun at the tail of infiniteLightBufferRegion
    if (push.hasFallbackSun != 0u && outIdx == sceneTotal)
    {
        GpuWorldLight sun = makeEmptyWorldLight();
        const float dirLen = length(push.sunDirection);
        sun.direction = (dirLen > 1e-6) ? (push.sunDirection / dirLen) : float3(0.0, -1.0, 0.0);
        sun.intensity = max(push.sunIntensity, 0.0);
        sun.color = max(push.sunColor, float3(0.0, 0.0, 0.0));
        sun.type = kLightTypeDirectional;
        sun.cosInner = max(push.sunAngularRadius, 0.0);
        sun.cosOuter = 0.0;
        sun.flags = (sun.intensity > 0.0) ? kWorldLightFlagActive : 0u;
        sun.flux = sun.intensity * brdfLuminance(sun.color);
        dst[outIdx] = sun;
        return;
    }

    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];

    // 2. Emissive triangle lights: [punctualLocalCount .. localCount)
    if (outIdx >= push.punctualLocalCount && outIdx < localCount)
    {
        if (push.emissiveBatches == 0 || push.emissiveBatchCount == 0u)
        {
            dst[outIdx] = makeEmptyWorldLight();
            return;
        }

        const uint emissiveIdx = outIdx - push.punctualLocalCount;
        GpuEmissiveLightBatch* batches = bdaPtr<GpuEmissiveLightBatch>(push.emissiveBatches);
        uint lo = 0u;
        uint hi = push.emissiveBatchCount;
        while (lo + 1u < hi)
        {
            const uint mid = (lo + hi) >> 1u;
            if (batches[mid].firstWorldLight <= emissiveIdx)
            {
                lo = mid;
            }
            else
            {
                hi = mid;
            }
        }

        const GpuEmissiveLightBatch batch = batches[lo];
        const uint triIdx = batch.firstEmissiveTri + (emissiveIdx - batch.firstWorldLight);
        if (batch.entityIndex >= root.instanceCount || root.models == 0 || root.materials == 0)
        {
            dst[outIdx] = makeEmptyWorldLight();
            return;
        }

        const GpuObjectUB entity = bdaPtr<GpuObjectUB>(root.instances)[batch.entityIndex];
        const GpuModel model = bdaPtr<GpuModel>(root.models)[batch.modelIndex];
        if (model.emissiveTriangles == 0 || triIdx >= model.emissiveTriangleCount || batch.nodeIndex >= model.nodeCount)
        {
            dst[outIdx] = makeEmptyWorldLight();
            return;
        }

        const GpuNode node = bdaPtr<GpuNode>(model.nodes)[batch.nodeIndex];
        const float4x4 world = mul(entity.modelMatrix, affineToMat4(node.localToModel));
        const bool isMirrored = determinant(float3x3(world)) < 0.0;
        const bool entityActive = (entity.instanceFlags & kEntityFlagActive) != 0u;

        const GpuEmissiveTriangle tri = bdaPtr<GpuEmissiveTriangle>(model.emissiveTriangles)[triIdx];
        float3 w0 = mul(world, float4(loadPosition(model, tri.v0), 1.0)).xyz;
        float3 w1 = mul(world, float4(loadPosition(model, tri.v1), 1.0)).xyz;
        float3 w2 = mul(world, float4(loadPosition(model, tri.v2), 1.0)).xyz;

        const GpuMaterial mat = bdaPtr<GpuMaterial>(root.materials)[tri.materialId];
        const float3 emissiveFactor = max(mat.emissiveFactor, float3(0.0, 0.0, 0.0));
        const bool doubleSided = (mat.flags & kMaterialFlagDoubleSided) != 0u;
        const bool hasEmissiveTex = (mat.emissiveTex != kNoneIndex) && (mat.emissiveSamp != kNoneIndex);

        float2 uv0 = float2(0.0, 0.0);
        float2 uv1 = float2(0.0, 0.0);
        float2 uv2 = float2(0.0, 0.0);
        if (hasEmissiveTex)
        {
            const bool useUv1 = (uint(mat.emissiveUv) == 1u);
            uv0 = useUv1 ? loadUv1(model, tri.v0) : loadUv0(model, tri.v0);
            uv1 = useUv1 ? loadUv1(model, tri.v1) : loadUv0(model, tri.v1);
            uv2 = useUv1 ? loadUv1(model, tri.v2) : loadUv0(model, tri.v2);
            if (mat.extensionIndex != kNoneIndex && root.pbrExtensions != 0)
            {
                const GpuMaterialExtension ext = bdaPtr<GpuMaterialExtension>(root.pbrExtensions)[mat.extensionIndex];
                if ((ext.flags & kMaterialExtFlagUvTransformEmissive) != 0u)
                {
                    uv0 = applyEmissiveUvMatrix(ext.uvMatrices[4], uv0);
                    uv1 = applyEmissiveUvMatrix(ext.uvMatrices[4], uv1);
                    uv2 = applyEmissiveUvMatrix(ext.uvMatrices[4], uv2);
                }
            }
        }

        // Swap winding on negative-determinant transforms so cross(edge1, edge2) matches hit.slang outward normal
        if (isMirrored)
        {
            const float3 tmpW = w1;
            w1 = w2;
            w2 = tmpW;
            const float2 tmpUv = uv1;
            uv1 = uv2;
            uv2 = tmpUv;
        }

        const float3 edge1 = w1 - w0;
        const float3 edge2 = w2 - w0;
        const float area = 0.5 * length(cross(edge1, edge2));

        float3 avgRadiance = emissiveFactor;
        if (hasEmissiveTex)
        {
            const float2 centroidUv = (uv0 + uv1 + uv2) * (1.0 / 3.0);
            const float3 texSample =
                max(tex2D(mat.emissiveTex).SampleLevel(samplerOf(mat.emissiveSamp), centroidUv, 4.0).rgb,
                    float3(0.0, 0.0, 0.0));
            avgRadiance *= texSample;
        }

        const float sideMul = doubleSided ? 2.0 : 1.0;
        const float flux = area * kPi * sideMul * brdfLuminance(avgRadiance);

        GpuWorldLight outLight = makeEmptyWorldLight();
        outLight.position = w0;
        outLight.range = area;
        outLight.direction = edge1;
        outLight.intensity = 0.0;
        outLight.color = emissiveFactor;
        outLight.type = kLightTypeTriangle;
        outLight.cosInner = 0.0;
        outLight.cosOuter = 0.0;
        uint flags = (entityActive && area > 1e-10 && any(emissiveFactor > float3(0.0, 0.0, 0.0)))
                         ? kWorldLightFlagActive
                         : 0u;
        if (doubleSided)
        {
            flags |= kWorldLightFlagDoubleSided;
        }
        if (hasEmissiveTex)
        {
            flags |= kWorldLightFlagHasEmissiveTex;
        }
        outLight.flags = flags;
        outLight.flux = (flags & kWorldLightFlagActive) != 0u ? flux : 0.0;
        outLight.edge2 = edge2;
        outLight.emissiveTex = hasEmissiveTex ? mat.emissiveTex : kNoneIndex;
        outLight.uv0 = uv0;
        outLight.uv1 = uv1;
        outLight.uv2 = uv2;
        outLight.emissiveSamp = hasEmissiveTex ? mat.emissiveSamp : kNoneIndex;
        outLight.pad0 = 0u;
        dst[outIdx] = outLight;
        return;
    }

    // 3. Punctual lights: [0 .. punctualLocalCount) and [localCount .. localCount + punctualInfiniteCount)
    const uint mapSlot = (outIdx < push.punctualLocalCount)
                             ? outIdx
                             : (push.punctualLocalCount + (outIdx - localCount));
    const uint srcIdx = bdaPtr<uint>(push.sourceIndexMap)[mapSlot];
    if (srcIdx >= root.lightCount)
    {
        dst[outIdx] = makeEmptyWorldLight();
        return;
    }

    const GpuLight src = bdaPtr<GpuLight>(root.lights)[srcIdx];

    float4x4 modelMat = float4x4(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0);
    bool entityActive = true;
    if (src.instanceIndex < root.instanceCount)
    {
        const GpuObjectUB inst = bdaPtr<GpuObjectUB>(root.instances)[src.instanceIndex];
        modelMat = inst.modelMatrix;
        entityActive = (inst.instanceFlags & kEntityFlagActive) != 0u;
    }

    const float3 worldPos = mul(modelMat, float4(src.position, 1.0)).xyz;
    const float3 rawDir = mul(float3x3(modelMat), src.direction);
    const float dirLen = length(rawDir);
    const float3 worldDir = (dirLen > 1e-6) ? (rawDir / dirLen) : float3(0.0, -1.0, 0.0);

    // Scale point/spot range by max axis scale so scaled glTF scenes keep consistent light reach
    const float sx = length(float3(modelMat[0][0], modelMat[1][0], modelMat[2][0]));
    const float sy = length(float3(modelMat[0][1], modelMat[1][1], modelMat[2][1]));
    const float sz = length(float3(modelMat[0][2], modelMat[1][2], modelMat[2][2]));
    const float maxScale = max(sx, max(sy, sz));

    GpuWorldLight outLight = makeEmptyWorldLight();
    outLight.position = worldPos;
    outLight.range = (src.range > 0.0) ? (src.range * maxScale) : 0.0;
    outLight.direction = worldDir;
    outLight.intensity = max(src.intensity, 0.0);
    outLight.color = max(src.color, float3(0.0, 0.0, 0.0));
    outLight.type = src.type;
    if (src.type == kLightTypeSpot)
    {
        outLight.cosInner = cos(src.innerCone);
        outLight.cosOuter = cos(src.outerCone);
    }
    else
    {
        outLight.cosInner = 0.0;
        outLight.cosOuter = 0.0;
    }
    const bool active = entityActive && (outLight.intensity > 0.0);
    outLight.flags = active ? kWorldLightFlagActive : 0u;
    const float lum = brdfLuminance(outLight.color);
    if (!active)
    {
        outLight.flux = 0.0;
    }
    else if (src.type == kLightTypePoint)
    {
        outLight.flux = 4.0 * kPi * outLight.intensity * lum;
    }
    else if (src.type == kLightTypeSpot)
    {
        outLight.flux = 2.0 * kPi * max(1.0 - outLight.cosOuter, 0.0) * outLight.intensity * lum;
    }
    else
    {
        outLight.flux = outLight.intensity * lum;
    }

    dst[outIdx] = outLight;
}
