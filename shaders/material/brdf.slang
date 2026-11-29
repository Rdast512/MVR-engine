module brdf;

import core.math;
import material.pbr;

// glTF appendix B metallic-roughness brdf with vndf sampling; pixels, hits and sdk bridges all call these

// at a2 = 1e-8 float rounds a2 - 1 to -1 and D(nDotH = 1) is inf
static const float kMinAlpha = 1e-3;
static const float kMinNDotV = 1e-4;
static const float kMinLobeProbability = 0.1;

public struct BrdfInputs
{
    public float3 cDiff;
    public float3 f0;
};

public BrdfInputs fromMaterial(SampledMaterial material)
{
    BrdfInputs inputs;
    inputs.cDiff = material.cDiff;
    inputs.f0 = material.f0;
    return inputs;
}

public float3 fresnelSchlick(float3 f0, float vDotH)
{
    // suppress grazing Fresnel when f0 == 0 (spec-gloss), matching envBrdfApprox / RTXPT
    const float f90 = saturate(max(f0.r, max(f0.g, f0.b)) * 50.0);
    const float u = saturate(1.0 - vDotH);
    const float u2 = u * u;
    return f0 + (f90 - f0) * (u2 * u2 * u);
}

// cross(n, h) keeps 1 - (N.H)^2 accurate near N = H for low roughness (Filament / Lagarde)
public float ggxD(float3 n, float3 h, float nDotH, float a2)
{
    const float3 nCrossH = cross(n, h);
    const float d = nDotH * nDotH * a2 + dot(nCrossH, nCrossH);
    return a2 / (kPi * d * d);
}

// height-correlated smith; already contains 1 / (4 NdotL NdotV)
public float smithVisibility(float nDotL, float nDotV, float a2)
{
    const float ggxV = nDotL * sqrt(nDotV * nDotV * (1.0 - a2) + a2);
    const float ggxL = nDotV * sqrt(nDotL * nDotL * (1.0 - a2) + a2);
    return 0.5 / max(ggxV + ggxL, 1e-7);
}

float ggxAlpha(float roughness)
{
    return max(roughness * roughness, kMinAlpha);
}

// normal mapping can face n away from the viewer; vndf and half-vector evaluation need v above the surface
float3 viewAboveSurface(float3 n, float3 v)
{
    const float nDotV = dot(n, v);
    return nDotV >= kMinNDotV ? v : normalize(v + n * (kMinNDotV - nDotV));
}

// per-surface BRDF invariants hoisted across RIS candidate loops (8-32 evals per surface)
public struct BrdfView
{
    public float3 v;           // viewAboveSurface(n, viewDir)
    public float3 cDiffOverPi; // cDiff * (1 / pi)
    public float nDotV;        // max(dot(n, v), kMinNDotV)
    public float a2;           // ggxAlpha(roughness)^2
    public float sqrtV;        // sqrt(nDotV^2 * (1 - a2) + a2)
    public float f90;          // saturate(max(f0) * 50)
};

public BrdfView prepareBrdfView(float3 n, float3 cDiff, float3 f0, float roughness, float3 viewDir)
{
    BrdfView view;
    view.v = viewAboveSurface(n, viewDir);
    view.cDiffOverPi = cDiff * (1.0 / kPi);
    view.nDotV = max(dot(n, view.v), kMinNDotV);
    const float alpha = ggxAlpha(roughness);
    view.a2 = alpha * alpha;
    view.sqrtV = sqrt(view.nDotV * view.nDotV * (1.0 - view.a2) + view.a2);
    view.f90 = saturate(max(f0.r, max(f0.g, f0.b)) * 50.0);
    return view;
}

// caller guarantees nDotL = dot(n, l) > 0; reuses hoisted per-surface view/GGX/Fresnel invariants
public void evalBrdfPreparedSplit(float3 n, float3 f0, BrdfView view, float3 l, float nDotL, out float3 diffuseTerm,
                                  out float3 specularTerm)
{
    const float3 h = normalize(l + view.v);
    const float nDotH = saturate(dot(n, h));
    const float vDotH = saturate(dot(view.v, h));

    const float u = saturate(1.0 - vDotH);
    const float u2 = u * u;
    const float3 f = f0 + (view.f90 - f0) * (u2 * u2 * u);

    const float ggxV = nDotL * view.sqrtV;
    const float ggxL = view.nDotV * sqrt(nDotL * nDotL * (1.0 - view.a2) + view.a2);
    const float V = 0.5 / max(ggxV + ggxL, 1e-7);

    diffuseTerm = (1.0 - f) * view.cDiffOverPi;
    specularTerm = f * (ggxD(n, h, nDotH, view.a2) * V);
}

public float3 evalBrdfPrepared(float3 n, float3 f0, BrdfView view, float3 l, float nDotL)
{
    float3 diffuseTerm;
    float3 specularTerm;
    evalBrdfPreparedSplit(n, f0, view, l, nDotL, diffuseTerm, specularTerm);
    return diffuseTerm + specularTerm;
}

// caller multiplies by radiance * NdotL once; splits diffuse and specular for GI specular-distance/MIS reuse
public void evalBrdfSplit(float3 n, float3 cDiff, float3 f0, float roughness, float3 viewDir, float3 l,
                          out float3 diffuseTerm, out float3 specularTerm)
{
    const float nDotL = dot(n, l);
    if (nDotL <= 0.0)
    {
        diffuseTerm = float3(0.0, 0.0, 0.0);
        specularTerm = float3(0.0, 0.0, 0.0);
        return;
    }

    const BrdfView view = prepareBrdfView(n, cDiff, f0, roughness, viewDir);
    evalBrdfPreparedSplit(n, f0, view, l, nDotL, diffuseTerm, specularTerm);
}

// caller multiplies by radiance * NdotL once
public float3 evalBrdf(float3 n, float3 cDiff, float3 f0, float roughness, float3 viewDir, float3 l)
{
    float3 diffuseTerm;
    float3 specularTerm;
    evalBrdfSplit(n, cDiff, f0, roughness, viewDir, l, diffuseTerm, specularTerm);
    return diffuseTerm + specularTerm;
}

// roughened GGX evaluation sharing v, l, h, f with a prior evalBrdfSplit at the same direction (GI glossy MIS)
public float3 evalBrdfAtRoughness(float3 n, float3 cDiff, float3 f0, float roughness, float3 viewDir, float3 l)
{
    return evalBrdf(n, cDiff, f0, roughness, viewDir, l);
}

// independent of l, so sampling and pdf agree
float specularProbability(float3 cDiff, float3 f0, float nDotV)
{
    // zero-reflectance materials have no specular lobe
    const float f90 = saturate(max(f0.r, max(f0.g, f0.b)) * 50.0);
    if (f90 <= 0.0)
    {
        return 0.0;
    }
    if (luminance(cDiff) <= 0.0)
    {
        return 1.0;
    }
    const float3 f = fresnelSchlick(f0, nDotV);
    const float specular = luminance(f);
    const float total = specular + luminance((1.0 - f) * cDiff);
    // fresnel at nDotV starves diffuse at grazing views: rare huge weights
    return clamp(specular / total, kMinLobeProbability, 1.0 - kMinLobeProbability);
}

// G1(v) * D / (4 NdotV) with isotropic G1 expanded
float vndfPdf(float3 n, float3 h, float nDotV, float nDotH, float a2)
{
    return ggxD(n, h, nDotH, a2) / (2.0 * (nDotV + sqrt(a2 + (1.0 - a2) * nDotV * nDotV)));
}

// dupuy and benyoub 2023 spherical cap; v is local with z along n
float3 sampleVndf(float3 v, float alpha, float2 u)
{
    const float3 stretchedView = normalize(float3(alpha * v.xy, v.z));
    const float phi = 2.0 * kPi * u.x;
    const float z = (1.0 - u.y) * (1.0 + stretchedView.z) - stretchedView.z;
    const float sinTheta = sqrt(saturate(1.0 - z * z));
    float sinPhi;
    float cosPhi;
    sincos(phi, sinPhi, cosPhi);
    const float3 halfway = float3(sinTheta * cosPhi, sinTheta * sinPhi, z) + stretchedView;
    return normalize(float3(alpha * halfway.xy, halfway.z));
}

float3 sampleCosineHemisphere(float2 u)
{
    const float phi = 2.0 * kPi * u.x;
    const float radius = sqrt(u.y);
    float sinPhi;
    float cosPhi;
    sincos(phi, sinPhi, cosPhi);
    return float3(radius * cosPhi, radius * sinPhi, sqrt(saturate(1.0 - u.y)));
}

// solid-angle pdf of sampleBrdf; 0 below the surface
public float pdfBrdf(float3 n, float3 cDiff, float3 f0, float roughness, float3 viewDir, float3 l)
{
    const float nDotL = dot(n, l);
    if (nDotL <= 0.0)
    {
        return 0.0;
    }
    const float3 v = viewAboveSurface(n, viewDir);
    const float3 h = normalize(l + v);
    const float nDotV = dot(n, v);
    const float alpha = ggxAlpha(roughness);
    const float specularPdf = vndfPdf(n, h, nDotV, saturate(dot(n, h)), alpha * alpha);
    return lerp(nDotL * (1.0 / kPi), specularPdf, specularProbability(cDiff, f0, nDotV));
}

public struct BrdfSample
{
    public float3 l;      // world, unit
    public float3 weight; // f * NdotL / pdf
    public float pdf;     // solid angle; 0 means no valid direction
    public bool isSpecularLobe; // the GGX lobe drew l: DLSS-RR's specular hit distance
};

// u.x picks the lobe, u.yz the direction; fused pdf + eval reuses v, h, pSpec, a2, D and lambdaV
public BrdfSample sampleBrdf(float3 n, float3 cDiff, float3 f0, float roughness, float3 viewDir, float3 u)
{
    const float3 v = viewAboveSurface(n, viewDir);
    const float rawNDotV = dot(n, v);
    const float pSpec = specularProbability(cDiff, f0, rawNDotV);
    const float alpha = ggxAlpha(roughness);
    const float a2 = alpha * alpha;

    float3 t;
    float3 b;
    buildOrthonormalBasis(n, t, b);

    float3 l;
    const bool isSpecularLobe = u.x < pSpec;
    if (isSpecularLobe)
    {
        const float3 viewLocal = float3(dot(t, v), dot(b, v), rawNDotV);
        const float3 hLocal = sampleVndf(viewLocal, alpha, u.yz);
        const float3 hSample = t * hLocal.x + b * hLocal.y + n * hLocal.z;
        l = reflect(-v, hSample);
    }
    else
    {
        const float3 local = sampleCosineHemisphere(u.yz);
        l = t * local.x + b * local.y + n * local.z;
    }

    BrdfSample result;
    result.l = l;
    result.isSpecularLobe = isSpecularLobe;
    result.weight = float3(0.0, 0.0, 0.0);
    result.pdf = 0.0;

    const float nDotL = dot(n, l);
    // vndf reflections can go below the horizon; written negated so nan is rejected too
    if (!(nDotL > 0.0))
    {
        return result;
    }

    // rebuild h from l + v so D matches pdfBrdf and evalBrdf at low roughness
    const float3 h = normalize(l + v);
    const float nDotH = saturate(dot(n, h));
    const float vDotH = saturate(dot(v, h));
    const float D = ggxD(n, h, nDotH, a2);
    const float pdfLambdaV = sqrt(a2 + (1.0 - a2) * rawNDotV * rawNDotV);
    const float specularPdf = D / (2.0 * (rawNDotV + pdfLambdaV));
    const float pdf = lerp(nDotL * (1.0 / kPi), specularPdf, pSpec);
    if (!(pdf > 0.0))
    {
        return result;
    }

    const float3 f = fresnelSchlick(f0, vDotH);
    const float nDotV = max(rawNDotV, kMinNDotV);
    const float evalLambdaV = rawNDotV >= kMinNDotV ? pdfLambdaV : sqrt(nDotV * nDotV * (1.0 - a2) + a2);
    const float ggxV = nDotL * evalLambdaV;
    const float ggxL = nDotV * sqrt(nDotL * nDotL * (1.0 - a2) + a2);
    const float V = 0.5 / max(ggxV + ggxL, 1e-7);
    const float3 brdf = (1.0 - f) * (cDiff * (1.0 / kPi)) + f * (D * V);
    result.pdf = pdf;
    result.weight = brdf * (nDotL / pdf);
    return result;
}

// M9.4 dedicated diffuse lobe sample (zero specular lobe-flip variance): cosine-weighted hemisphere,
// weight = (1 - F(v, h)) * cDiff (the exact diffuse term divided by NdotL / pi).
public BrdfSample sampleDiffuseBrdf(float3 n, float3 cDiff, float3 f0, float3 viewDir, float2 u)
{
    BrdfSample result;
    result.l = float3(0.0, 0.0, 1.0);
    result.weight = float3(0.0, 0.0, 0.0);
    result.pdf = 0.0;
    result.isSpecularLobe = false;
    if (luminance(cDiff) <= 0.0)
    {
        return result;
    }
    const float3 v = viewAboveSurface(n, viewDir);
    float3 t;
    float3 b;
    buildOrthonormalBasis(n, t, b);
    const float3 local = sampleCosineHemisphere(u);
    const float3 l = t * local.x + b * local.y + n * local.z;
    const float nDotL = dot(n, l);
    if (!(nDotL > 0.0))
    {
        return result;
    }
    const float3 h = normalize(l + v);
    const float vDotH = saturate(dot(v, h));
    const float3 f = fresnelSchlick(f0, vDotH);
    result.l = l;
    result.pdf = nDotL * (1.0 / kPi);
    result.weight = (1.0 - f) * cDiff;
    return result;
}

// M9.4 dedicated GGX VNDF specular lobe sample (zero diffuse lobe-flip variance):
// weight = F(v, h) * D * V * NdotL / vndfPdf = F(v, h) * G2 / G1(v).
public BrdfSample sampleSpecularBrdf(float3 n, float3 f0, float roughness, float3 viewDir, float2 u)
{
    BrdfSample result;
    result.l = float3(0.0, 0.0, 1.0);
    result.weight = float3(0.0, 0.0, 0.0);
    result.pdf = 0.0;
    result.isSpecularLobe = true;
    const float f90 = saturate(max(f0.r, max(f0.g, f0.b)) * 50.0);
    if (f90 <= 0.0)
    {
        return result;
    }
    const float3 v = viewAboveSurface(n, viewDir);
    const float rawNDotV = dot(n, v);
    const float alpha = ggxAlpha(roughness);
    const float a2 = alpha * alpha;
    float3 t;
    float3 b;
    buildOrthonormalBasis(n, t, b);
    const float3 viewLocal = float3(dot(t, v), dot(b, v), rawNDotV);
    const float3 hLocal = sampleVndf(viewLocal, alpha, u);
    const float3 hSample = t * hLocal.x + b * hLocal.y + n * hLocal.z;
    const float3 l = reflect(-v, hSample);
    const float nDotL = dot(n, l);
    if (!(nDotL > 0.0))
    {
        return result;
    }
    const float3 h = normalize(l + v);
    const float nDotH = saturate(dot(n, h));
    const float vDotH = saturate(dot(v, h));
    const float D = ggxD(n, h, nDotH, a2);
    const float pdfLambdaV = sqrt(a2 + (1.0 - a2) * rawNDotV * rawNDotV);
    const float specPdf = D / (2.0 * (rawNDotV + pdfLambdaV));
    if (!(specPdf > 0.0))
    {
        return result;
    }
    const float3 f = fresnelSchlick(f0, vDotH);
    const float nDotV = max(rawNDotV, kMinNDotV);
    const float evalLambdaV = rawNDotV >= kMinNDotV ? pdfLambdaV : sqrt(nDotV * nDotV * (1.0 - a2) + a2);
    const float ggxV = nDotL * evalLambdaV;
    const float ggxL = nDotV * sqrt(nDotL * nDotL * (1.0 - a2) + a2);
    const float V = 0.5 / max(ggxV + ggxL, 1e-7);
    result.l = l;
    result.pdf = specPdf;
    result.weight = f * (D * V * nDotL / specPdf);
    return result;
}

// Public wrapper for split-lobe eligibility test (indirect.slang)
public float brdfSpecularProbability(float3 n, float3 cDiff, float3 f0, float3 viewDir)
{
    const float3 v = viewAboveSurface(n, viewDir);
    return specularProbability(cDiff, f0, dot(n, v));
}

// NVIDIA EnvBRDFApprox2 (Ray Tracing Gems ch. 32, reference/vk_gltf_renderer/shaders/dlss_util.h): scales additive
// bias by saturate(max(f0) * 50) so f0 == 0 materials (e.g. Bistro spec-gloss) do not leak grazing SpecAlbedo (m8 I14)
public float3 envBrdfApprox(float3 f0, float nDotV, float roughness)
{
    const float alpha = roughness * roughness;
    const float noV = abs(nDotV);
    const float4 x = float4(1.0, noV, noV * noV, noV * noV * noV);
    const float4 y = float4(1.0, alpha, alpha * alpha, alpha * alpha * alpha);
    const float2x2 m1 = float2x2(0.99044, -1.28514, 1.29678, -0.755907);
    const float3x3 m2 = float3x3(1.0, 2.92338, 59.4188, 20.3225, -27.0302, 222.592, 121.563, 626.13, 316.627);
    const float2x2 m3 = float2x2(0.0365463, 3.32707, 9.0632, -9.04756);
    const float3x3 m4 = float3x3(1.0, 3.59685, -1.36772, 9.04401, -16.3174, 9.22949, 5.56589, 19.7886, -20.2123);
    float bias = dot(mul(m1, x.xy), y.xy) * rcp(dot(mul(m2, x.xyw), y.xyw));
    const float scale = dot(mul(m3, x.xy), y.xy) * rcp(dot(mul(m4, x.xzw), y.xyw));
    bias *= saturate(max(f0.r, max(f0.g, f0.b)) * 50.0);
    return mad(f0, max(0.0, scale), max(0.0, bias));
}
