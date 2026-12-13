#ifndef ENGINE_MATERIAL_PBR_SLANG
#define ENGINE_MATERIAL_PBR_SLANG

#include "types.slang"
#include "core/binding.slang"
#include "core/frame.slang"
#include "core/math.slang"
#include "material/brdf.slang"

float2 applyUvMatrix(GpuUvMatrix m, float2 uv)
{
    const float3 p = float3(uv, 1.0);
    return float2(dot(m.row0, p), dot(m.row1, p));
}

float2 applyUvMatrixGrad(GpuUvMatrix m, float2 grad)
{
    return float2(dot(m.row0.xy, grad), dot(m.row1.xy, grad));
}

// Geometry & texture coordinate bundle passed into sampleMaterialGrad / sampleMaterialLod.
struct MaterialSurfaceInput
{
    float2 uv0;
    float2 uv0Dx;
    float2 uv0Dy;
    float2 uv1;
    float2 uv1Dx;
    float2 uv1Dy;
    float4 vertexColor;
    float3 worldNormal;    // interpolated unit vertex normal (already flipped for back-facing double-sided)
    float3 worldGeoNormal; // unit triangle geometric normal (facing viewer for double-sided)
    float4 worldTangent;   // xyz = world tangent, w = effective handedness (+/-1, mirrored-aware)
    float3 viewDir;        // unit vector from surface toward camera
    float mipLodBias;      // log2(render / display) for SampleGrad
    float explicitLod;     // used only by sampleMaterialLod (ray hits)
};

// Full evaluated PBR material state shared by compute visibility resolve and ray-hit shading.
struct MaterialSample
{
    float4 baseColor;
    float3 diffuseAlbedo; // c_diff
    float3 f0;
    float f90;         // 1.0 default; lerp(specularWeight, 1.0, metallic) under KHR_materials_specular
    float3 specAlbedo; // envBrdfApprox(f0, f90, NdotV, roughness)
    float3 emissive;
    float3 worldNormal;
    float3 worldGeoNormal;
    float3 worldTangent;   // orthonormal tangent (rotated by anisotropyDirection when active)
    float3 worldBitangent; // orthonormal bitangent matching worldNormal/worldTangent
    float metallic;
    float roughness;
    float ao;
    float ior;
    uint flags;

    // Sparse KHR PBR-next extensions (defaults when absent)
    float clearcoat;
    float clearcoatRoughness;
    float3 clearcoatNormal;
    float3 sheenColor;
    float sheenRoughness;
    float transmission;
    float thickness;
    float3 attenuationColor;
    float attenuationDistance;
    float dispersion;
    float iridescence;
    float iridescenceIor;
    float iridescenceThickness;
    float anisotropyStrength;
    float2 anisotropyDirection;
    float diffuseTransmission;
    float3 diffuseTransmissionColor;
};

float4 sampleTexAuto(
    uint texIndex,
    uint sampIndex,
    uint uvSet,
    bool hasTransform,
    GpuUvMatrix uvMatrix,
    MaterialSurfaceInput surf,
    bool useExplicitLod,
    float4 fallbackValue)
{
    if (texIndex == kNoneIndex || sampIndex == kNoneIndex)
    {
        return fallbackValue;
    }

    float2 uv = (uvSet == 1u) ? surf.uv1 : surf.uv0;
    if (useExplicitLod)
    {
        if (hasTransform)
        {
            uv = applyUvMatrix(uvMatrix, uv);
        }
        return tex2D(texIndex).SampleLevel(samplerOf(sampIndex), uv, surf.explicitLod);
    }

    float2 dx = (uvSet == 1u) ? surf.uv1Dx : surf.uv0Dx;
    float2 dy = (uvSet == 1u) ? surf.uv1Dy : surf.uv0Dy;
    if (hasTransform)
    {
        uv = applyUvMatrix(uvMatrix, uv);
        dx = applyUvMatrixGrad(uvMatrix, dx);
        dy = applyUvMatrixGrad(uvMatrix, dy);
    }
    const float gradScale = exp2(surf.mipLodBias);
    return tex2D(texIndex).SampleGrad(samplerOf(sampIndex), uv, dx * gradScale, dy * gradScale);
}

float4 sampleExtTexAuto(GpuTextureRef ref, MaterialSurfaceInput surf, bool useExplicitLod, float4 fallbackValue)
{
    const uint uvSet = ref.uvAndFlags & kTextureRefUvMask;
    const bool hasTransform = (ref.uvAndFlags & kTextureRefFlagUvTransform) != 0u;
    return sampleTexAuto(ref.tex, ref.samp, uvSet, hasTransform, ref.uvMatrix, surf, useExplicitLod, fallbackValue);
}

float3 applyNormalMap(float3 N, float4 worldTangent, float3 sampledRgb, float normalScale)
{
    const float tLen = length(worldTangent.xyz);
    if (tLen <= 1e-5)
    {
        return N;
    }

    // MikkTSpace Gram-Schmidt orthonormal TBN
    const float3 Traw = worldTangent.xyz / tLen;
    const float3 Tproj = Traw - N * dot(N, Traw);
    const float tpLen = length(Tproj);
    if (tpLen <= 1e-5)
    {
        return N;
    }
    const float3 T = Tproj / tpLen;
    const float3 B = cross(N, T) * worldTangent.w;

    float3 tn = sampledRgb * 2.0 - 1.0;
    tn.xy *= normalScale;
    tn.z = sqrt(max(1.0 - dot(tn.xy, tn.xy), 0.0));
    return normalize(T * tn.x + B * tn.y + N * tn.z);
}

MaterialSample evaluateMaterial(GpuFrameRoot root, GpuMaterial mat, MaterialSurfaceInput surf, bool useExplicitLod)
{
    MaterialSample outMat;
    outMat.flags = mat.flags;
    outMat.worldGeoNormal = surf.worldGeoNormal;
    outMat.worldNormal = surf.worldNormal;
    outMat.f90 = 1.0;
    outMat.ior = 1.5;

    // Extension defaults
    outMat.clearcoat = 0.0;
    outMat.clearcoatRoughness = 0.0;
    outMat.clearcoatNormal = surf.worldNormal;
    outMat.sheenColor = float3(0.0, 0.0, 0.0);
    outMat.sheenRoughness = 0.0;
    outMat.transmission = 0.0;
    outMat.thickness = 0.0;
    outMat.attenuationColor = float3(1.0, 1.0, 1.0);
    outMat.attenuationDistance = 0.0;
    outMat.dispersion = 0.0;
    outMat.iridescence = 0.0;
    outMat.iridescenceIor = 1.3;
    outMat.iridescenceThickness = 100.0;
    outMat.anisotropyStrength = 0.0;
    outMat.anisotropyDirection = float2(1.0, 0.0);
    outMat.diffuseTransmission = 0.0;
    outMat.diffuseTransmissionColor = float3(1.0, 1.0, 1.0);

    const bool hasExt = (mat.extensionIndex != kNoneIndex);
    GpuMaterialExtension* ext = hasExt ? materialExtensionPtr(root, mat.extensionIndex) : (GpuMaterialExtension*)0;
    const uint extFlags = hasExt ? ext->flags : 0u;

    GpuUvMatrix identityUv;
    identityUv.row0 = float3(1.0, 0.0, 0.0);
    identityUv.row1 = float3(0.0, 1.0, 0.0);

    // 1. Base color / diffuse
    const bool hasBaseXform = (extFlags & kMaterialExtFlagUvTransformBaseColor) != 0u;
    const float4 baseTex = sampleTexAuto(
        mat.baseColorTex, mat.baseColorSamp, uint(mat.baseColorUv), hasBaseXform,
        hasBaseXform ? ext->uvMatrices[0] : identityUv, surf, useExplicitLod, float4(1.0, 1.0, 1.0, 1.0));
    outMat.baseColor = mat.baseColorFactor * surf.vertexColor * baseTex;

    // 2. Normal map
    if (mat.normalTex != kNoneIndex && mat.normalSamp != kNoneIndex)
    {
        const bool hasNormXform = (extFlags & kMaterialExtFlagUvTransformNormal) != 0u;
        const float4 normTex = sampleTexAuto(
            mat.normalTex, mat.normalSamp, uint(mat.normalUv), hasNormXform,
            hasNormXform ? ext->uvMatrices[2] : identityUv, surf, useExplicitLod, float4(0.5, 0.5, 1.0, 1.0));
        outMat.worldNormal = applyNormalMap(surf.worldNormal, surf.worldTangent, normTex.xyz, mat.normalScale);
        // Keep shading normal in same hemisphere as geometric normal to prevent dark grazing bands
        if (dot(outMat.worldNormal, surf.worldGeoNormal) < 0.0)
        {
            outMat.worldNormal = normalize(outMat.worldNormal - surf.worldGeoNormal * dot(outMat.worldNormal, surf.worldGeoNormal) * 1.01);
        }
    }
    outMat.clearcoatNormal = surf.worldNormal;

    // 3. Occlusion
    const bool hasOccXform = (extFlags & kMaterialExtFlagUvTransformOcclusion) != 0u;
    const float4 occTex = sampleTexAuto(
        mat.occlusionTex, mat.occlusionSamp, uint(mat.occlusionUv), hasOccXform,
        hasOccXform ? ext->uvMatrices[3] : identityUv, surf, useExplicitLod, float4(1.0, 1.0, 1.0, 1.0));
    outMat.ao = lerp(1.0, occTex.r, mat.occlusionStrength);

    // 4. Emissive (emissiveStrength is pre-folded into mat.emissiveFactor on CPU)
    const bool hasEmisXform = (extFlags & kMaterialExtFlagUvTransformEmissive) != 0u;
    const float4 emisTex = sampleTexAuto(
        mat.emissiveTex, mat.emissiveSamp, uint(mat.emissiveUv), hasEmisXform,
        hasEmisXform ? ext->uvMatrices[4] : identityUv, surf, useExplicitLod, float4(1.0, 1.0, 1.0, 1.0));
    outMat.emissive = mat.emissiveFactor * emisTex.rgb;

    // 5. Unlit short-circuit
    if ((mat.flags & kMaterialFlagUnlit) != 0u)
    {
        outMat.diffuseAlbedo = float3(0.0, 0.0, 0.0);
        outMat.f0 = float3(0.0, 0.0, 0.0);
        outMat.f90 = 0.0;
        outMat.specAlbedo = float3(0.0, 0.0, 0.0);
        outMat.emissive = outMat.baseColor.rgb;
        outMat.metallic = 0.0;
        outMat.roughness = 1.0;
        outMat.ao = 1.0;
        buildOrthonormalBasis(outMat.worldNormal, outMat.worldTangent, outMat.worldBitangent);
        return outMat;
    }

    // 6. Metallic-Roughness or KHR_materials_pbrSpecularGlossiness
    const bool hasMrXform = (extFlags & kMaterialExtFlagUvTransformMetalRough) != 0u;
    const float4 mrTex = sampleTexAuto(
        mat.metalRoughTex, mat.metalRoughSamp, uint(mat.metalRoughUv), hasMrXform,
        hasMrXform ? ext->uvMatrices[1] : identityUv, surf, useExplicitLod, float4(1.0, 1.0, 1.0, 1.0));

    if ((mat.flags & kMaterialFlagSpecularGlossiness) != 0u)
    {
        const float3 spec = mat.specularFactor * mrTex.rgb;
        const float gloss = saturate(mat.glossinessFactor * mrTex.a);
        outMat.roughness = clamp(1.0 - gloss, 0.045, 1.0);
        outMat.f0 = saturate(spec);
        const float maxSpec = max(outMat.f0.r, max(outMat.f0.g, outMat.f0.b));
        outMat.diffuseAlbedo = outMat.baseColor.rgb * (1.0 - maxSpec);
        outMat.metallic = maxSpec;
    }
    else
    {
        outMat.roughness = clamp(mrTex.g * mat.roughnessFactor, 0.045, 1.0);
        outMat.metallic = saturate(mrTex.b * mat.metallicFactor);

        if ((extFlags & kMaterialExtFlagIor) != 0u)
        {
            outMat.ior = ext->ior;
        }
        const float iorRatio = (outMat.ior - 1.0) / max(outMat.ior + 1.0, 1e-4);
        const float baseDielectricF0 = iorRatio * iorRatio;
        float3 dielectricF0 = float3(baseDielectricF0, baseDielectricF0, baseDielectricF0);

        if ((extFlags & kMaterialExtFlagSpecular) != 0u)
        {
            const float specTexA = sampleExtTexAuto(ext->specular, surf, useExplicitLod, float4(1.0)).a;
            const float3 specColorTex = sampleExtTexAuto(ext->specularColor, surf, useExplicitLod, float4(1.0)).rgb;
            const float specWeight = saturate(ext->specularFactor * specTexA);
            dielectricF0 = min(baseDielectricF0 * ext->specularColorFactor * specColorTex, float3(1.0, 1.0, 1.0)) *
                           specWeight;
            outMat.f90 = lerp(specWeight, 1.0, outMat.metallic);
        }
        outMat.diffuseAlbedo = outMat.baseColor.rgb * (1.0 - outMat.metallic);
        outMat.f0 = lerp(dielectricF0, outMat.baseColor.rgb, outMat.metallic);
    }

    // 7. Sparse KHR PBR-next extensions (only touched when their flag bit is active)
    if (hasExt)
    {
        if ((extFlags & kMaterialExtFlagClearcoat) != 0u)
        {
            const float ccTex = sampleExtTexAuto(ext->clearcoat, surf, useExplicitLod, float4(1.0)).r;
            const float ccRoughTex = sampleExtTexAuto(ext->clearcoatRoughness, surf, useExplicitLod, float4(1.0)).g;
            outMat.clearcoat = saturate(ext->clearcoatFactor * ccTex);
            outMat.clearcoatRoughness = clamp(ext->clearcoatRoughnessFactor * ccRoughTex, 0.045, 1.0);
            if (ext->clearcoatNormal.tex != kNoneIndex && ext->clearcoatNormal.samp != kNoneIndex)
            {
                const float3 ccNormRgb =
                    sampleExtTexAuto(ext->clearcoatNormal, surf, useExplicitLod, float4(0.5, 0.5, 1.0, 1.0)).xyz;
                outMat.clearcoatNormal =
                    applyNormalMap(surf.worldNormal, surf.worldTangent, ccNormRgb, ext->clearcoatNormalScale);
                if (dot(outMat.clearcoatNormal, surf.worldGeoNormal) < 0.0)
                {
                    outMat.clearcoatNormal = normalize(
                        outMat.clearcoatNormal - surf.worldGeoNormal * dot(outMat.clearcoatNormal, surf.worldGeoNormal) * 1.01);
                }
            }
        }
        if ((extFlags & kMaterialExtFlagSheen) != 0u)
        {
            const float3 scTex = sampleExtTexAuto(ext->sheenColor, surf, useExplicitLod, float4(1.0)).rgb;
            const float srTex = sampleExtTexAuto(ext->sheenRoughness, surf, useExplicitLod, float4(1.0)).a;
            outMat.sheenColor = ext->sheenColorFactor * scTex;
            outMat.sheenRoughness = clamp(ext->sheenRoughnessFactor * srTex, 0.045, 1.0);
        }
        if ((extFlags & kMaterialExtFlagTransmission) != 0u)
        {
            const float trTex = sampleExtTexAuto(ext->transmission, surf, useExplicitLod, float4(1.0)).r;
            outMat.transmission = saturate(ext->transmissionFactor * trTex);
        }
        if ((extFlags & kMaterialExtFlagVolume) != 0u)
        {
            const float thTex = sampleExtTexAuto(ext->thickness, surf, useExplicitLod, float4(1.0)).g;
            outMat.thickness = ext->thicknessFactor * thTex;
            outMat.attenuationColor = ext->attenuationColor;
            outMat.attenuationDistance = ext->attenuationDistance;
        }
        if ((extFlags & kMaterialExtFlagDispersion) != 0u)
        {
            outMat.dispersion = ext->dispersion;
        }
        if ((extFlags & kMaterialExtFlagIridescence) != 0u)
        {
            const float irTex = sampleExtTexAuto(ext->iridescence, surf, useExplicitLod, float4(1.0)).r;
            const float irThTex = sampleExtTexAuto(ext->iridescenceThickness, surf, useExplicitLod, float4(1.0)).g;
            outMat.iridescence = saturate(ext->iridescenceFactor * irTex);
            outMat.iridescenceIor = ext->iridescenceIor;
            outMat.iridescenceThickness = lerp(ext->iridescenceThicknessMin, ext->iridescenceThicknessMax, irThTex);
        }
        if ((extFlags & kMaterialExtFlagAnisotropy) != 0u)
        {
            const float3 anisoTex = sampleExtTexAuto(ext->anisotropy, surf, useExplicitLod, float4(1.0, 0.5, 1.0, 1.0)).xyz;
            const float2 dir = anisoTex.xy * 2.0 - 1.0;
            const float c = cos(ext->anisotropyRotation);
            const float s = sin(ext->anisotropyRotation);
            outMat.anisotropyDirection = normalize(float2(c * dir.x - s * dir.y, s * dir.x + c * dir.y) + float2(1e-6, 0.0));
            outMat.anisotropyStrength = saturate(ext->anisotropyStrength * anisoTex.z);
        }
        if ((extFlags & kMaterialExtFlagDiffuseTransmission) != 0u)
        {
            const float dtTex = sampleExtTexAuto(ext->diffuseTransmission, surf, useExplicitLod, float4(1.0)).a;
            const float3 dtColTex = sampleExtTexAuto(ext->diffuseTransmissionColor, surf, useExplicitLod, float4(1.0)).rgb;
            outMat.diffuseTransmission = saturate(ext->diffuseTransmissionFactor * dtTex);
            outMat.diffuseTransmissionColor = ext->diffuseTransmissionColorFactor * dtColTex;
        }
    }

    // Build orthonormal tangent frame around final shading normal and rotate by anisotropyDirection when present
    const float tLen = length(surf.worldTangent.xyz);
    const float3 tProj = (tLen > 1e-5) ? (surf.worldTangent.xyz / tLen - outMat.worldNormal * dot(outMat.worldNormal, surf.worldTangent.xyz / tLen)) : float3(0.0, 0.0, 0.0);
    const float tpLen = length(tProj);
    if (tpLen > 1e-5)
    {
        outMat.worldTangent = tProj / tpLen;
        outMat.worldBitangent = cross(outMat.worldNormal, outMat.worldTangent) * surf.worldTangent.w;
    }
    else
    {
        buildOrthonormalBasis(outMat.worldNormal, outMat.worldTangent, outMat.worldBitangent);
    }

    if (outMat.anisotropyStrength > 0.0)
    {
        const float3 tBase = outMat.worldTangent;
        const float3 bBase = outMat.worldBitangent;
        outMat.worldTangent = normalize(tBase * outMat.anisotropyDirection.x + bBase * outMat.anisotropyDirection.y);
        outMat.worldBitangent = normalize(bBase * outMat.anisotropyDirection.x - tBase * outMat.anisotropyDirection.y);
    }

    const float NdotV = saturate(dot(outMat.worldNormal, surf.viewDir));
    outMat.specAlbedo = envBrdfApprox(outMat.f0, outMat.f90, NdotV, outMat.roughness);
    return outMat;
}

BrdfSurface brdfSurfaceFromMaterial(MaterialSample mat)
{
    BrdfSurface s;
    s.normal = mat.worldNormal;
    s.tangent = mat.worldTangent;
    s.bitangent = mat.worldBitangent;
    s.diffuseAlbedo = mat.diffuseAlbedo;
    s.f0 = mat.f0;
    s.f90 = mat.f90;
    s.roughness = mat.roughness;
    s.anisotropyStrength = mat.anisotropyStrength;
    s.clearcoat = mat.clearcoat;
    s.clearcoatRoughness = mat.clearcoatRoughness;
    s.clearcoatNormal = mat.clearcoatNormal;
    s.sheenColor = mat.sheenColor;
    s.sheenRoughness = mat.sheenRoughness;
    s.iridescence = mat.iridescence;
    s.iridescenceIor = mat.iridescenceIor;
    s.iridescenceThickness = mat.iridescenceThickness;
    return s;
}

// Visibility-resolve overload using explicit analytic screen-space gradients (SampleGrad).
MaterialSample sampleMaterialGrad(GpuFrameRoot root, GpuMaterial mat, MaterialSurfaceInput surf)
{
    return evaluateMaterial(root, mat, surf, false);
}

// Fast specialized path for Bin 1 (Standard metallic-roughness: no extension row, no unlit, no spec-gloss).
// Bit-identical to sampleMaterialGrad for standard materials with zero pbrExtensions pointer traffic.
MaterialSample sampleMaterialStandardGrad(GpuMaterial mat, MaterialSurfaceInput surf)
{
    MaterialSample outMat;
    outMat.worldNormal = surf.worldNormal;
    outMat.worldGeoNormal = surf.worldGeoNormal;
    outMat.worldTangent = float3(1.0, 0.0, 0.0);
    outMat.worldBitangent = float3(0.0, 1.0, 0.0);
    outMat.baseColor = mat.baseColorFactor * surf.vertexColor;
    outMat.diffuseAlbedo = float3(0.0, 0.0, 0.0);
    outMat.specAlbedo = float3(0.0, 0.0, 0.0);
    outMat.f0 = float3(0.04, 0.04, 0.04);
    outMat.f90 = 1.0;
    outMat.metallic = mat.metallicFactor;
    outMat.roughness = mat.roughnessFactor;
    outMat.ao = 1.0;
    outMat.emissive = mat.emissiveFactor;
    outMat.ior = 1.5;
    outMat.clearcoat = 0.0;
    outMat.clearcoatRoughness = 0.0;
    outMat.clearcoatNormal = surf.worldNormal;
    outMat.sheenColor = float3(0.0, 0.0, 0.0);
    outMat.sheenRoughness = 0.0;
    outMat.transmission = 0.0;
    outMat.thickness = 0.0;
    outMat.attenuationColor = float3(1.0, 1.0, 1.0);
    outMat.attenuationDistance = 0.0;
    outMat.dispersion = 0.0;
    outMat.iridescence = 0.0;
    outMat.iridescenceIor = 1.3;
    outMat.iridescenceThickness = 100.0;
    outMat.anisotropyStrength = 0.0;
    outMat.anisotropyDirection = float2(1.0, 0.0);
    outMat.diffuseTransmission = 0.0;
    outMat.diffuseTransmissionColor = float3(1.0, 1.0, 1.0);

    const float gradScale = exp2(surf.mipLodBias);

    if (mat.baseColorTex != kNoneIndex && mat.baseColorSamp != kNoneIndex)
    {
        const float2 uv = (uint(mat.baseColorUv) == 1u) ? surf.uv1 : surf.uv0;
        const float2 dx = ((uint(mat.baseColorUv) == 1u) ? surf.uv1Dx : surf.uv0Dx) * gradScale;
        const float2 dy = ((uint(mat.baseColorUv) == 1u) ? surf.uv1Dy : surf.uv0Dy) * gradScale;
        outMat.baseColor *= tex2D(mat.baseColorTex).SampleGrad(samplerOf(mat.baseColorSamp), uv, dx, dy);
    }

    if (mat.normalTex != kNoneIndex && mat.normalSamp != kNoneIndex)
    {
        const float2 uv = (uint(mat.normalUv) == 1u) ? surf.uv1 : surf.uv0;
        const float2 dx = ((uint(mat.normalUv) == 1u) ? surf.uv1Dx : surf.uv0Dx) * gradScale;
        const float2 dy = ((uint(mat.normalUv) == 1u) ? surf.uv1Dy : surf.uv0Dy) * gradScale;
        const float4 normTex = tex2D(mat.normalTex).SampleGrad(samplerOf(mat.normalSamp), uv, dx, dy);
        outMat.worldNormal = applyNormalMap(surf.worldNormal, surf.worldTangent, normTex.xyz, mat.normalScale);
        if (dot(outMat.worldNormal, surf.worldGeoNormal) < 0.0)
        {
            outMat.worldNormal = normalize(
                outMat.worldNormal - surf.worldGeoNormal * dot(outMat.worldNormal, surf.worldGeoNormal) * 1.01);
        }
    }

    if (mat.occlusionTex != kNoneIndex && mat.occlusionSamp != kNoneIndex)
    {
        const float2 uv = (uint(mat.occlusionUv) == 1u) ? surf.uv1 : surf.uv0;
        const float2 dx = ((uint(mat.occlusionUv) == 1u) ? surf.uv1Dx : surf.uv0Dx) * gradScale;
        const float2 dy = ((uint(mat.occlusionUv) == 1u) ? surf.uv1Dy : surf.uv0Dy) * gradScale;
        const float4 occTex = tex2D(mat.occlusionTex).SampleGrad(samplerOf(mat.occlusionSamp), uv, dx, dy);
        outMat.ao = lerp(1.0, occTex.r, mat.occlusionStrength);
    }

    if (mat.emissiveTex != kNoneIndex && mat.emissiveSamp != kNoneIndex)
    {
        const float2 uv = (uint(mat.emissiveUv) == 1u) ? surf.uv1 : surf.uv0;
        const float2 dx = ((uint(mat.emissiveUv) == 1u) ? surf.uv1Dx : surf.uv0Dx) * gradScale;
        const float2 dy = ((uint(mat.emissiveUv) == 1u) ? surf.uv1Dy : surf.uv0Dy) * gradScale;
        const float4 emisTex = tex2D(mat.emissiveTex).SampleGrad(samplerOf(mat.emissiveSamp), uv, dx, dy);
        outMat.emissive = mat.emissiveFactor * emisTex.rgb;
    }

    float4 mrTex = float4(1.0, 1.0, 1.0, 1.0);
    if (mat.metalRoughTex != kNoneIndex && mat.metalRoughSamp != kNoneIndex)
    {
        const float2 uv = (uint(mat.metalRoughUv) == 1u) ? surf.uv1 : surf.uv0;
        const float2 dx = ((uint(mat.metalRoughUv) == 1u) ? surf.uv1Dx : surf.uv0Dx) * gradScale;
        const float2 dy = ((uint(mat.metalRoughUv) == 1u) ? surf.uv1Dy : surf.uv0Dy) * gradScale;
        mrTex = tex2D(mat.metalRoughTex).SampleGrad(samplerOf(mat.metalRoughSamp), uv, dx, dy);
    }

    outMat.roughness = clamp(mrTex.g * mat.roughnessFactor, 0.045, 1.0);
    outMat.metallic = saturate(mrTex.b * mat.metallicFactor);
    const float iorRatio = (1.5 - 1.0) / (1.5 + 1.0);
    const float baseDielectricF0 = iorRatio * iorRatio;
    const float3 dielectricF0 = float3(baseDielectricF0, baseDielectricF0, baseDielectricF0);
    outMat.diffuseAlbedo = outMat.baseColor.rgb * (1.0 - outMat.metallic);
    outMat.f0 = lerp(dielectricF0, outMat.baseColor.rgb, outMat.metallic);
    const float NdotV = saturate(dot(outMat.worldNormal, surf.viewDir));
    outMat.specAlbedo = envBrdfApprox(outMat.f0, 1.0, NdotV, outMat.roughness);
    return outMat;
}

// Fast specialized path for Bin 2 (Unlit): skips normal/MR/AO/emissive maps and BRDF packing.
MaterialSample sampleMaterialUnlitGrad(GpuFrameRoot root, GpuMaterial mat, MaterialSurfaceInput surf)
{
    MaterialSample outMat;
    outMat.worldNormal = surf.worldNormal;
    outMat.worldGeoNormal = surf.worldGeoNormal;
    outMat.worldTangent = float3(1.0, 0.0, 0.0);
    outMat.worldBitangent = float3(0.0, 1.0, 0.0);
    outMat.diffuseAlbedo = float3(0.0, 0.0, 0.0);
    outMat.specAlbedo = float3(0.0, 0.0, 0.0);
    outMat.f0 = float3(0.0, 0.0, 0.0);
    outMat.f90 = 0.0;
    outMat.metallic = 0.0;
    outMat.roughness = 1.0;
    outMat.ao = 1.0;
    outMat.ior = 1.5;
    outMat.clearcoat = 0.0;
    outMat.clearcoatRoughness = 0.0;
    outMat.clearcoatNormal = surf.worldNormal;
    outMat.sheenColor = float3(0.0, 0.0, 0.0);
    outMat.sheenRoughness = 0.0;
    outMat.transmission = 0.0;
    outMat.thickness = 0.0;
    outMat.attenuationColor = float3(1.0, 1.0, 1.0);
    outMat.attenuationDistance = 0.0;
    outMat.dispersion = 0.0;
    outMat.iridescence = 0.0;
    outMat.iridescenceIor = 1.3;
    outMat.iridescenceThickness = 100.0;
    outMat.anisotropyStrength = 0.0;
    outMat.anisotropyDirection = float2(1.0, 0.0);
    outMat.diffuseTransmission = 0.0;
    outMat.diffuseTransmissionColor = float3(1.0, 1.0, 1.0);

    GpuUvMatrix identityUv;
    identityUv.row0 = float3(1.0, 0.0, 0.0);
    identityUv.row1 = float3(0.0, 1.0, 0.0);

    const bool hasExt = (mat.extensionIndex != kNoneIndex);
    GpuMaterialExtension* ext = hasExt ? materialExtensionPtr(root, mat.extensionIndex) : (GpuMaterialExtension*)0;
    const uint extFlags = hasExt ? ext->flags : 0u;
    const bool hasBaseXform = (extFlags & kMaterialExtFlagUvTransformBaseColor) != 0u;
    const float4 baseTex = sampleTexAuto(
        mat.baseColorTex, mat.baseColorSamp, uint(mat.baseColorUv), hasBaseXform,
        hasBaseXform ? ext->uvMatrices[0] : identityUv, surf, false, float4(1.0, 1.0, 1.0, 1.0));
    outMat.baseColor = mat.baseColorFactor * surf.vertexColor * baseTex;
    outMat.emissive = outMat.baseColor.rgb;
    return outMat;
}

// Ray-hit overload using explicit mip level (SampleLevel).
MaterialSample sampleMaterialLod(GpuFrameRoot root, GpuMaterial mat, MaterialSurfaceInput surf)
{
    return evaluateMaterial(root, mat, surf, true);
}

#endif
