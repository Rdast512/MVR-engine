module pbr;

import types;
import core.binding;
import geometry.surface;

// glTF metallic-roughness material at a surface (spec/pbr_implementation_plan.md B1), or a
// KHR_materials_pbrSpecularGlossiness one in the same slots

// dielectric reflectance at normal incidence
public static const float kDielectricF0 = 0.04;

// index GpuMaterial.uvMatrices; same order as the kMaterialFlagUvTransform* bits
static const uint kUvSlotBaseColor = 0;
static const uint kUvSlotMetalRough = 1;
static const uint kUvSlotNormal = 2;
static const uint kUvSlotOcclusion = 3;
static const uint kUvSlotEmissive = 4;

public struct SampledMaterial
{
    // glTF appendix B: spec-gloss sets both directly, which metallic and base color cannot express
    public float3 cDiff; // linear, x COLOR_0
    public float3 f0;
    public float opacity;
    public float roughness; // perceptual
    public float3 emissive;
    public float ao;
    public float3 n; // world, normal-mapped, facing-corrected
    // scales the whole specular lobe, fresnel included: 0 for unlit, which reflects nothing
    public float specularWeight;
};

public struct TextureGradients
{
    public float2 uv;
    public float2 ddx;
    public float2 ddy;
};

// matches kBlendAlphaCutoff in src/core/material_store.hpp
static const float kBlendAlphaCutoff = 0.5;

// matches alphaTestCutoff in src/core/material_store.hpp: factor.a x texture.a below it is cut
public float alphaTestCutoff(GpuMaterial material)
{
    return (material.flags & kMaterialAlphaModeMask) == uint(AlphaMode.Mask) ? material.alphaCutoff : kBlendAlphaCutoff;
}

// uv' = M * (uv, 1) where the slot's KHR_texture_transform bit is set
float2 transformUv(GpuMaterial material, uint slot, float2 uv)
{
    if ((material.flags & (kMaterialFlagUvTransformBaseColor << slot)) == 0)
    {
        return uv;
    }
    const GpuUvMatrix transform = material.uvMatrices[slot];
    const float3 homogeneousUv = float3(uv, 1.0);
    return float2(dot(transform.row0, homogeneousUv), dot(transform.row1, homogeneousUv));
}

// base-color uv set 0 or 1 at a vertex, transformed: the transform is affine, so it commutes with interpolation
public float2 baseColorUv(GpuMaterial material, float2 uv0, float2 uv1)
{
    return transformUv(material, kUvSlotBaseColor, material.baseColorUv == 0 ? uv0 : uv1);
}

public bool materialNeedsTangents(GpuMaterial material)
{
    return material.normalTex != kNoneIndex && material.normalSamp != kNoneIndex;
}

public bool materialUsesUv1(GpuMaterial material, bool isAoNeeded = true, bool isNormalNeeded = true)
{
    return (material.baseColorTex != kNoneIndex && material.baseColorUv != 0) ||
           (material.metalRoughTex != kNoneIndex && material.metalRoughUv != 0) ||
           (isNormalNeeded && material.normalTex != kNoneIndex && material.normalUv != 0) ||
           (isAoNeeded && material.occlusionTex != kNoneIndex && material.occlusionUv != 0) ||
           (material.emissiveTex != kNoneIndex && material.emissiveUv != 0);
}

// lodScale: exp2(GpuCameraData.lodBias) under DLSS, 1.0 on ray hits
TextureGradients textureGradientsScaled(GpuMaterial material, uint slot, Surface surface, uint uvSet, float lodScale)
{
    const bool useUv1 = uvSet != 0;
    const float2 uv = useUv1 ? surface.uv1 : surface.uv0;
    const float2 ddx = (useUv1 ? surface.uv1Ddx : surface.uv0Ddx) * lodScale;
    const float2 ddy = (useUv1 ? surface.uv1Ddy : surface.uv0Ddy) * lodScale;
    TextureGradients result;
    if ((material.flags & (kMaterialFlagUvTransformBaseColor << slot)) != 0)
    {
        const GpuUvMatrix transform = material.uvMatrices[slot];
        const float3 homogeneousUv = float3(uv, 1.0);
        result.uv = float2(dot(transform.row0, homogeneousUv), dot(transform.row1, homogeneousUv));
        // gradients are directions: no translation
        result.ddx = float2(dot(transform.row0.xy, ddx), dot(transform.row1.xy, ddx));
        result.ddy = float2(dot(transform.row0.xy, ddy), dot(transform.row1.xy, ddy));
    }
    else
    {
        result.uv = uv;
        result.ddx = ddx;
        result.ddy = ddy;
    }
    return result;
}

// lodBias: log2(render / display) under DLSS (GpuCameraData.lodBias); applied by scaling the gradients
TextureGradients textureGradients(GpuMaterial material, uint slot, Surface surface, uint uvSet, float lodBias)
{
    return textureGradientsScaled(material, slot, surface, uvSet, lodBias == 0.0 ? 1.0 : exp2(lodBias));
}

// matches isAlphaTested in src/core/material_store.hpp: the alpha-tested raster bin and the OMM bake take these
public bool isAlphaTested(GpuMaterial material)
{
    if ((material.flags & kMaterialAlphaModeMask) == uint(AlphaMode.Opaque) || material.baseColorTex == kNoneIndex ||
        material.baseColorSamp == kNoneIndex)
    {
        return false;
    }
    const float cutoff = alphaTestCutoff(material);
    return cutoff > 0.0 && material.baseColorFactor.a >= cutoff;
}

// matches materialBin in src/core/material_store.hpp: the resolve bin of a surface pixel, from GpuMaterial.flags so
// classify loads one field of the row
public uint materialBin(uint materialFlags)
{
    return (materialFlags & kMaterialFlagUnlit) != 0 ? kMaterialBinUnlit : kMaterialBinStandard;
}

// the base-color texture's uv and lodBias-scaled gradients at a surface, as sampleMaterial reads them
public TextureGradients baseColorGradients(GpuMaterial material, Surface surface, float lodBias)
{
    return textureGradients(material, kUvSlotBaseColor, surface, material.baseColorUv, lodBias);
}

// absent texture: the factor alone (kNoneIndex never becomes a handle); useMip0 skips gradient transforms & uses SampleLevel
float4 sampleSlotScaled(GpuMaterial material, uint slot, uint texture, uint samplerIndex, uint uvSet, Surface surface,
                        float lodScale, float4 fallback, bool useMip0 = false)
{
    if (texture == kNoneIndex || samplerIndex == kNoneIndex)
    {
        return fallback;
    }
    if (useMip0)
    {
        const float2 uv = transformUv(material, slot, uvSet != 0 ? surface.uv1 : surface.uv0);
        return tex2D(NonUniformResourceIndex(texture))
            .SampleLevel(samplerOf(NonUniformResourceIndex(samplerIndex)), uv, 0.0);
    }
    const TextureGradients gradients = textureGradientsScaled(material, slot, surface, uvSet, lodScale);
    return tex2D(NonUniformResourceIndex(texture))
        .SampleGrad(samplerOf(NonUniformResourceIndex(samplerIndex)), gradients.uv, gradients.ddx, gradients.ddy);
}

static const float kMinOrthoTangentLengthSq = 1e-8;
static const float kMinUvTransformDeterminant = 1e-8;

// normal map axes follow dP/du' and -dP/dv' (+y up, v grows down), from the inverse of the uv matrix's 2x2 part
void transformTangentFrame(GpuUvMatrix transform, inout float3 t, inout float3 b)
{
    const float determinant = transform.row0.x * transform.row1.y - transform.row0.y * transform.row1.x;
    // zero scale has no inverse
    if (abs(determinant) <= kMinUvTransformDeterminant)
    {
        return;
    }
    const float orientation = determinant < 0.0 ? -1.0 : 1.0;
    const float3 tangent = normalize((transform.row1.y * t + transform.row1.x * b) * orientation);
    const float3 bitangent = normalize((transform.row0.y * t + transform.row0.x * b) * orientation);
    t = tangent;
    b = bitangent;
}

float3 sampleEmissiveScaled(GpuMaterial material, Surface surface, float lodScale)
{
    if (all(material.emissiveFactor == 0.0))
    {
        return float3(0.0, 0.0, 0.0);
    }
    const float4 one = float4(1.0, 1.0, 1.0, 1.0);
    return material.emissiveFactor * sampleSlotScaled(material, kUvSlotEmissive, material.emissiveTex,
                                                      material.emissiveSamp, material.emissiveUv, surface, lodScale,
                                                      one).rgb;
}

// emissiveFactor x the emissive texture; also a triangle light's radiance at its uv centroid (passes/light_world.slang)
public float3 sampleEmissive(GpuMaterial material, Surface surface, float lodBias)
{
    return sampleEmissiveScaled(material, surface, lodBias == 0.0 ? 1.0 : exp2(lodBias));
}

float4 sampleBaseColorScaled(GpuMaterial material, Surface surface, float lodScale, bool useMip0 = false)
{
    const float4 one = float4(1.0, 1.0, 1.0, 1.0);
    return material.baseColorFactor * float4(surface.color, 1.0) *
        sampleSlotScaled(material, kUvSlotBaseColor, material.baseColorTex, material.baseColorSamp,
                         material.baseColorUv, surface, lodScale, one, useMip0);
}

// factor x COLOR_0 x texture, alpha included; sRGB views decode the texture in hardware
public float4 sampleBaseColor(GpuMaterial material, Surface surface, float lodBias, bool useMip0 = false)
{
    return sampleBaseColorScaled(material, surface, lodBias == 0.0 ? 1.0 : exp2(lodBias), useMip0);
}

// a KHR_materials_* texture (GpuMaterialExtension) with its own KHR_texture_transform, M = T * R * S as
// packUvMatrix in src/core/material_store.hpp; absent: the fallback
public float4 sampleExtensionTexture(GpuTextureRef ref, Surface surface, float lodBias, float4 fallback,
                                     bool useMip0 = false)
{
    if (ref.tex == kNoneIndex || ref.samp == kNoneIndex)
    {
        return fallback;
    }
    const bool useUv1 = ref.uv != 0;
    const float2 rawUv = useUv1 ? surface.uv1 : surface.uv0;
    if (useMip0)
    {
        float2 uv;
        if (ref.uvXform.rotation != 0.0)
        {
            const float c = cos(ref.uvXform.rotation);
            const float s = sin(ref.uvXform.rotation);
            const float2x2 linear = float2x2(c * ref.uvXform.scale.x, s * ref.uvXform.scale.y,
                                             -s * ref.uvXform.scale.x, c * ref.uvXform.scale.y);
            uv = mul(linear, rawUv) + ref.uvXform.offset;
        }
        else
        {
            uv = rawUv * ref.uvXform.scale + ref.uvXform.offset;
        }
        return tex2D(NonUniformResourceIndex(ref.tex))
            .SampleLevel(samplerOf(NonUniformResourceIndex(ref.samp)), uv, 0.0);
    }
    const float2 rawDdx = useUv1 ? surface.uv1Ddx : surface.uv0Ddx;
    const float2 rawDdy = useUv1 ? surface.uv1Ddy : surface.uv0Ddy;
    const float scale = lodBias == 0.0 ? 1.0 : exp2(lodBias);
    float2 uv;
    float2 ddx;
    float2 ddy;
    if (ref.uvXform.rotation != 0.0)
    {
        const float c = cos(ref.uvXform.rotation);
        const float s = sin(ref.uvXform.rotation);
        const float2x2 linear = float2x2(c * ref.uvXform.scale.x, s * ref.uvXform.scale.y,
                                         -s * ref.uvXform.scale.x, c * ref.uvXform.scale.y);
        uv = mul(linear, rawUv) + ref.uvXform.offset;
        ddx = mul(linear, rawDdx) * scale;
        ddy = mul(linear, rawDdy) * scale;
    }
    else
    {
        uv = rawUv * ref.uvXform.scale + ref.uvXform.offset;
        ddx = rawDdx * (ref.uvXform.scale * scale);
        ddy = rawDdy * (ref.uvXform.scale * scale);
    }
    return tex2D(NonUniformResourceIndex(ref.tex))
        .SampleGrad(samplerOf(NonUniformResourceIndex(ref.samp)), uv, ddx, ddy);
}

float3 sampleShadingNormalScaled(GpuMaterial material, Surface surface, float lodScale, bool useMip0 = false)
{
    float3 n = surface.normal;
    // tangent-less meshes keep the vertex normal (spec B1 guard)
    if (material.normalTex != kNoneIndex && material.normalSamp != kNoneIndex && surface.tangent.w != 0.0)
    {
        // assets can ship tangents parallel to the normal; normalizing the zero residual gives NaN
        const float3 orthoTangent = surface.tangent.xyz - surface.normal * dot(surface.normal, surface.tangent.xyz);
        const float orthoLengthSq = dot(orthoTangent, orthoTangent);
        if (orthoLengthSq > kMinOrthoTangentLengthSq)
        {
            const float4 one = float4(1.0, 1.0, 1.0, 1.0);
            const float2 encodedNormal = sampleSlotScaled(material, kUvSlotNormal, material.normalTex,
                                                          material.normalSamp, material.normalUv, surface, lodScale,
                                                          one, useMip0).xy;
            // z from xy: two-channel (BC5) maps have no blue channel
            float3 tangentNormal;
            tangentNormal.xy = encodedNormal * 2.0 - 1.0;
            tangentNormal.z = sqrt(saturate(1.0 - dot(tangentNormal.xy, tangentNormal.xy)));
            tangentNormal.xy *= material.normalScale;
            float3 t = orthoTangent * rsqrt(orthoLengthSq);
            // back faces flipped the normal; the bitangent follows it
            float3 b = cross(surface.normal, t) * surface.tangent.w;
            // negate t too, so the back-face normal is the exact negation of the front-face one (Khronos sample viewer)
            if (!surface.isFrontFacing)
            {
                t = -t;
            }
            if ((material.flags & kMaterialFlagUvTransformNormal) != 0)
            {
                transformTangentFrame(material.uvMatrices[kUvSlotNormal], t, b);
            }
            n = normalize(tangentNormal.x * t + tangentNormal.y * b + tangentNormal.z * surface.normal);
        }
    }
    // project steep normal-mapped normals back into geoNormal's hemisphere instead of flipping 180 deg
    const float geoDotN = dot(surface.geoNormal, n);
    if (geoDotN < 1e-4)
    {
        const float3 projected = n + surface.geoNormal * (1e-4 - geoDotN);
        const float lenSq = dot(projected, projected);
        n = lenSq > 1e-8 ? projected * rsqrt(lenSq) : surface.geoNormal;
    }
    return n;
}

// world-space shading normal with normal mapping and facing / geometric-hemisphere guard
public float3 sampleShadingNormal(GpuMaterial material, Surface surface, float lodBias, bool useMip0 = false)
{
    return sampleShadingNormalScaled(material, surface, lodBias == 0.0 ? 1.0 : exp2(lodBias), useMip0);
}

// rays hit every material: the unlit body is picked per row
public SampledMaterial sampleMaterial(GpuMaterial material, Surface surface, float lodBias)
{
    return sampleMaterial(material, surface, lodBias, materialBin(material.flags) == kMaterialBinUnlit, true, true);
}

// isUnlit: a constant in each resolve bin's entry, so the bin compiles only its own body
public SampledMaterial sampleMaterial(GpuMaterial material, Surface surface, float lodBias, bool isUnlit)
{
    return sampleMaterial(material, surface, lodBias, isUnlit, true, true);
}

public SampledMaterial sampleMaterial(GpuMaterial material, Surface surface, float lodBias, bool isUnlit,
                                      bool isAoNeeded, bool isNormalNeeded)
{
    const float lodScale = lodBias == 0.0 ? 1.0 : exp2(lodBias);
    const float4 one = float4(1.0, 1.0, 1.0, 1.0);
    const float4 baseColor = sampleBaseColorScaled(material, surface, lodScale);

    SampledMaterial result;
    result.opacity = baseColor.a;
    if (isUnlit)
    {
        // unlit: no diffuse or specular response, the color is all emission; skip metal-rough, AO and emissive maps
        result.emissive = baseColor.rgb;
        result.cDiff = float3(0.0, 0.0, 0.0);
        result.f0 = float3(kDielectricF0, kDielectricF0, kDielectricF0);
        result.roughness = saturate(material.roughnessFactor);
        result.ao = 1.0;
        result.n = isNormalNeeded ? sampleShadingNormalScaled(material, surface, lodScale) : surface.normal;
        result.specularWeight = 0.0;
        return result;
    }

    // metal-rough: B metal, G rough; spec-gloss: RGB specular (sRGB view), A glossiness
    const float4 parameters = sampleSlotScaled(material, kUvSlotMetalRough, material.metalRoughTex,
                                               material.metalRoughSamp, material.metalRoughUv, surface, lodScale, one);
    const float occlusion = isAoNeeded
        ? sampleSlotScaled(material, kUvSlotOcclusion, material.occlusionTex, material.occlusionSamp,
                           material.occlusionUv, surface, lodScale, one).r
        : 1.0;
    const float3 emissive = sampleEmissiveScaled(material, surface, lodScale);

    if ((material.flags & kMaterialFlagSpecularGlossiness) != 0)
    {
        // the extension's model: F0 = specular, cDiff = diffuse (1 - max(specular)), roughness = 1 - glossiness
        result.f0 = saturate(material.specularFactor * parameters.rgb);
        result.cDiff = baseColor.rgb * (1.0 - max(result.f0.r, max(result.f0.g, result.f0.b)));
        result.roughness = saturate(1.0 - material.glossinessFactor * parameters.a);
    }
    else
    {
        const float metallic = saturate(material.metallicFactor * parameters.b);
        result.cDiff = baseColor.rgb * (1.0 - metallic);
        result.f0 = lerp(float3(kDielectricF0, kDielectricF0, kDielectricF0), baseColor.rgb, metallic);
        result.roughness = saturate(material.roughnessFactor * parameters.g);
    }
    result.ao = lerp(1.0, occlusion, material.occlusionStrength);
    result.emissive = emissive;
    result.n = isNormalNeeded ? sampleShadingNormalScaled(material, surface, lodScale) : surface.normal;
    result.specularWeight = 1.0;
    return result;
}
