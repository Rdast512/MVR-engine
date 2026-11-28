module glass;

import types;
import core.binding;
import core.frame;
import core.math;
import geometry.hit;
import geometry.surface;
import material.pbr;
import raytracing.trace;

// thin-walled glass, stage 1 of transmission (m8 I13, spec/fixesM1-6/i13_glass_transmission.md §2-3): the terms of one
// crossing and the closest-hit walk over kRayMaskGlass that the glass pass and the shadow transmittance share. No
// any-hit: glass instances keep FORCE_OPAQUE, each crossing is one closest hit and the next search starts past it.
// Port of the RTXDI FullSample GlassPass.hlsl layer loop, with base color applied once and glTF's F0 and diffuse share

// specialized false when glass shadow transmittance is inactive, stripping glass decode/sampling from DI/GI passes
public [vk::constant_id(7)] const bool kGlassShadowTransmittanceSpec = true;

// I13 §2: a walk stops once its throughput luminance drops below this (GlassPass.hlsl)
public static const float kGlassMinThroughput = 0.01;
// crossings a walk tests per counted layer: back faces of single-sided glass pass untouched
public static const uint kGlassHitsPerLayer = 2;

// one crossing, coverage (alphaMode BLEND) applied
public struct GlassLayer
{
    public float3 transmittance; // (1 - m) t (1 - F) baseColor, blended with pass-through by the coverage
    public float3 reflectance;   // lerp(F, F_m, m): the mirror ray's weight
    public float3 diffuseWeight; // (1 - m)(1 - t)(1 - F) baseColor: the Lambert weight of the direct light
    public float3 emission;
    public float3 normal;        // shading normal, toward the incoming ray
    public float3 geoNormal;     // toward the incoming ray
    public float3 position;
};

// KHR_materials_ior and KHR_materials_specular, factors only: ((ior - 1) / (ior + 1))^2 specular specularColor
float3 dielectricF0(GpuMaterialExtension ext)
{
    const float r = (ext.ior - 1.0) / (ext.ior + 1.0);
    return min(r * r * saturate(ext.specularFactor) * ext.specularColorFactor, float3(1.0, 1.0, 1.0));
}

// false: a back face of single-sided glass, which a walk passes untouched. cone: the footprint at the ray origin.
// isShadowWalk skips emissive, reflection, diffuse and cone gradients when only layer.transmittance is needed
public bool evaluateGlassLayer(GpuFrameRoot root, RayHit hit, float3 direction, RayCone cone, out GlassLayer layer,
                               bool isShadowWalk = false)
{
    layer = {};
    // Early single-sided backface cull using hardware RayHit positions before loading nodeInstances / models / materials
    const GpuRayInstance rayInstance = bdaPtr<GpuRayInstance>(root.rayInstances)[hit.rayInstance];
    const GpuPrimitive primitive = bdaPtr<GpuPrimitive>(root.primitives)[rayInstance.primitiveRow];
    const bool isDoubleSided = (primitive.flags & kPrimitiveFlagDoubleSided) != 0;
    if (!isDoubleSided)
    {
        const float3 edge1 = hit.objectPos[1] - hit.objectPos[0];
        const float3 edge2 = hit.objectPos[2] - hit.objectPos[0];
        const float3 worldGeoNormal = mul(transpose((float3x3)hit.worldToObject), cross(edge1, edge2));
        if (dot(worldGeoNormal, direction) >= 0.0)
        {
            return false;
        }
    }
    // Read only modelIndex and flags from GpuNodeInstance (skipping 128 B of world/prev matrices, matching loadRayDrawContext)
    GpuNodeInstance* nodePtr = bdaPtr<GpuNodeInstance>(root.nodeInstances) + rayInstance.nodeInstanceIndex;
    const uint modelIndex = nodePtr.modelIndex;
    const uint nodeFlags = nodePtr.flags;
    DrawContext draw;
    draw.root = root;
    draw.visibleRow = kNoneIndex;
    draw.visible.nodeInstanceIndex = rayInstance.nodeInstanceIndex;
    draw.visible.meshletRow = hit.meshletRow;
    draw.nodeInstance.worldMatrix =
        float4x4(hit.objectToWorld[0], hit.objectToWorld[1], hit.objectToWorld[2], float4(0.0, 0.0, 0.0, 1.0));
    draw.nodeInstance.prevWorldMatrix =
        float4x4(float4(1.0, 0.0, 0.0, 0.0), float4(0.0, 1.0, 0.0, 0.0), float4(0.0, 0.0, 1.0, 0.0),
                 float4(0.0, 0.0, 0.0, 1.0));
    draw.nodeInstance.entityIndex = 0;
    draw.nodeInstance.modelIndex = modelIndex;
    draw.nodeInstance.nodeIndex = 0;
    draw.nodeInstance.flags = nodeFlags;
    draw.model = bdaPtr<GpuModel>(root.models)[modelIndex];
    draw.primitiveRow = kNoneIndex;
    draw.primitive = primitive;
    draw.isDoubleSided = isDoubleSided;

    const uint row = materialRow(primitive);
    const GpuMaterial material = loadMaterial(root, row);
    const GpuMaterialExtension extension = loadMaterialExtension(root, row);
    const bool needsTangents = materialNeedsTangents(material);
    const bool needsUv1 = (material.baseColorTex != kNoneIndex && material.baseColorUv != 0) ||
                          (needsTangents && material.normalUv != 0) ||
                          (!isShadowWalk && material.emissiveTex != kNoneIndex && material.emissiveUv != 0) ||
                          (extension.transmission.tex != kNoneIndex && extension.transmission.uv != 0);
    const DecodedHit decoded = decodeHitForDraw(draw, hit, direction, cone, needsTangents, needsUv1, true);
    // no DLSS LOD bias: glass layers are not reconstructed at display resolution beyond their color. Shadow walks use
    // SampleLevel(..., 0.0) directly instead of SampleGrad(..., 0, 0)
    const float4 baseColor = sampleBaseColor(material, decoded.surface, 0.0, isShadowWalk);
    const float4 one = float4(1.0, 1.0, 1.0, 1.0);
    const float transmission =
        saturate(extension.transmissionFactor *
                 sampleExtensionTexture(extension.transmission, decoded.surface, 0.0, one, isShadowWalk).r);
    // classifyTransmission keeps every glass row free of a metal-rough texture and with metallicFactor < 1
    const float metallic = saturate(material.metallicFactor);

    // sampleShadingNormal keeps n in the geometric hemisphere, and buildRaySurface turns that toward the ray
    layer.normal = sampleShadingNormal(material, decoded.surface, 0.0, isShadowWalk);
    layer.geoNormal = decoded.surface.geoNormal;
    layer.position = decoded.surface.position;
    const float u = 1.0 - saturate(dot(layer.normal, -direction));
    const float u2 = u * u;
    const float grazing = u2 * u2 * u;
    const float f90 = saturate(extension.specularFactor);
    const float3 dF0 = dielectricF0(extension);
    const float3 dielectric = dF0 + (float3(f90, f90, f90) - dF0) * grazing;
    const float3 dielectricShare = (1.0 - metallic) * (1.0 - dielectric) * baseColor.rgb;
    layer.transmittance = transmission * dielectricShare;
    if (!isShadowWalk)
    {
        const float3 conductor = metallic > 0.0 ? baseColor.rgb + (float3(1.0, 1.0, 1.0) - baseColor.rgb) * grazing
                                                : float3(0.0, 0.0, 0.0);
        layer.reflectance = lerp(dielectric, conductor, metallic);
        layer.diffuseWeight = (1.0 - transmission) * dielectricShare;
        layer.emission = sampleEmissive(material, decoded.surface, 0.0);
    }

    // MASK is cut by the micromap; BLEND covers alpha of the pixel and passes the rest
    if ((material.flags & kMaterialAlphaModeMask) == uint(AlphaMode.Blend))
    {
        const float alpha = saturate(baseColor.a);
        if (!isShadowWalk)
        {
            layer.reflectance *= alpha;
            layer.diffuseWeight *= alpha;
            layer.emission *= alpha;
        }
        layer.transmittance = alpha * layer.transmittance + (1.0 - alpha);
    }
    return true;
}

// the next segment of a walk, past the crossing on the ray's far side
public void advancePastGlass(inout RayDesc ray, RayHit hit)
{
    ray.Origin = safeSpawnPoint(hit, ray.Direction);
    ray.TMin = 0.0;
    ray.TMax = max(ray.TMax - hit.t, 0.0);
}

// I13 §3: the product of the transmittances of the glass on [origin, origin + direction tMax], each at its own
// angle, up to glassMaxLayers crossings. Reflection, the diffuse share and emission do not reach a shadow ray
public float3 glassTransmittance(GpuFrameRoot root, float3 origin, float3 direction, float tMax)
{
    float3 throughput = float3(1.0, 1.0, 1.0);
    const RayScene scene = loadRayScene(root);
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0;
    ray.TMax = tMax;
    // texture detail of a shadow crossing does not matter: the finest mip
    RayCone cone;
    cone.width = 0.0;
    cone.spread = 0.0;
    uint layers = 0;
    for (uint step = 0; step < kGlassHitsPerLayer * root.glassMaxLayers && layers < root.glassMaxLayers; ++step)
    {
        RayHit hit;
        if (ray.TMax <= 0.0 || !traceClosest(scene, ray, kRayMaskGlass, hit))
        {
            break;
        }
        GlassLayer layer;
        if (evaluateGlassLayer(root, hit, direction, cone, layer, true))
        {
            ++layers;
            throughput *= layer.transmittance;
            if (luminance(throughput) < kGlassMinThroughput)
            {
                break;
            }
        }
        advancePastGlass(ray, hit);
    }
    return throughput;
}

// the shadow transmittance switch: specialized out when inactive, uniform per frame otherwise
public float3 shadowTransmittance(GpuFrameRoot root, float3 origin, float3 direction, float tMax)
{
    if (!kGlassShadowTransmittanceSpec || (root.glassFlags & kGlassFlagShadowTransmittance) == 0)
    {
        return float3(1.0, 1.0, 1.0);
    }
    return glassTransmittance(root, origin, direction, tMax);
}
