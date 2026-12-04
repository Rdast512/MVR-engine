module nrd_common;

// Front-end and back-end encoding helpers matching NRD v4.17.3 (NRD.hlsli) configured with:
//   NRD_NORMAL_ENCODING = 4 (RGBA16_SNORM / RGBA16_SFLOAT)
//   NRD_ROUGHNESS_ENCODING = 1 (LINEAR)

static const float kNrdEps = 1.0e-6;
public static const float kNrdFp16Max = 65504.0;
static const float kNrdMaterialFactorMinScale = 0.02;
static const float kNrdRoughnessFactorMinScale = 0.1;
static const float kNrdMinRoughness = 0.04;

// Ray Tracing Gems Ch. 32 Eq. 4 environment BRDF approximation matching _NRD_EnvironmentTerm_Rtg
public float3 nrdEnvironmentTermRtg(float3 rf0, float nDotV, float roughness)
{
    const float m = saturate(roughness * roughness);
    const float4 x = float4(1.0, nDotV, nDotV * nDotV, nDotV * nDotV * nDotV);
    const float4 y = float4(1.0, m, m * m, m * m * m);

    const float2x2 m1 = float2x2(0.99044, -1.28514, 1.29678, -0.755907);
    const float3x3 m2 = float3x3(1.0, 2.92338, 59.4188, 20.3225, -27.0302, 222.592, 121.563, 626.13, 316.627);
    const float2x2 m3 = float2x2(0.0365463, 3.32707, 9.0632, -9.04756);
    const float3x3 m4 = float3x3(1.0, 3.59685, -1.36772, 9.04401, -16.3174, 9.22949, 5.56589, 19.7886, -20.2123);

    const float bias = dot(mul(m1, x.xy), y.xy) / max(dot(mul(m2, x.xyw), y.xyw), kNrdEps);
    const float scale = dot(mul(m3, x.xy), y.xy) / max(dot(mul(m4, x.xzw), y.xyw), kNrdEps);
    return saturate(rf0 * scale + bias);
}

// Identical diffuse and specular demodulation factors for nrd_prepare (divide) and nrd_composite (multiply)
public void nrdMaterialFactors(float3 n, float3 v, float3 albedo, float3 rf0, float roughness, out float3 diffFactor,
                               out float3 specFactor)
{
    const float clampedRoughness = max(saturate(roughness), kNrdMinRoughness);
    const float nDotV = abs(dot(n, v));
    const float3 fEnv = nrdEnvironmentTermRtg(rf0, nDotV, clampedRoughness);

    diffFactor = (1.0 - fEnv) * albedo;
    diffFactor = lerp(float3(kNrdMaterialFactorMinScale), float3(1.0, 1.0, 1.0), diffFactor);

    specFactor = fEnv * lerp(float3(kNrdRoughnessFactorMinScale), float3(1.0, 1.0, 1.0), clampedRoughness);
    specFactor = lerp(float3(kNrdMaterialFactorMinScale), float3(1.0, 1.0, 1.0), specFactor);
}

// NRD_NORMAL_ENCODING = 4 (RGBA16_SNORM, also valid on RGBA16_SFLOAT) + LINEAR roughness
public float4 nrdPackNormalAndRoughness(float3 n, float roughness)
{
    const float peak = max(abs(n.x), max(abs(n.y), abs(n.z)));
    const float3 bestFit = peak > 0.0 ? (n / peak) : float3(0.0, 0.0, 1.0);
    return float4(bestFit, saturate(roughness));
}

// RELAX_FrontEnd_PackRadianceAndHitDist(..., sanitize = true)
public float4 nrdRelaxPackRadianceAndHitDist(float3 radiance, float hitDist)
{
    const bool badRad = any(isnan(radiance)) || any(isinf(radiance));
    const bool badDist = isnan(hitDist) || isinf(hitDist);
    const float3 cleanRad = badRad ? float3(0.0, 0.0, 0.0) : clamp(radiance, 0.0, kNrdFp16Max);
    const float cleanDist = badDist ? 0.0 : clamp(hitDist, 0.0, kNrdFp16Max);
    return float4(cleanRad, cleanDist);
}
