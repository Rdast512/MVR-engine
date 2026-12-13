#ifndef ENGINE_MATERIAL_BRDF_SLANG
#define ENGINE_MATERIAL_BRDF_SLANG

// Pure glTF 2.0 Appendix B + KHR PBR-next BSDF (no resource bindings).
// Shared by visibility resolve (envBrdfApprox), direct lighting (RTXDI), and indirect PT + MIS.
// Convention: evalBrdf* returns f(V, L) without NdotL; caller multiplies by radiance * NdotL once.

static const float kPi = 3.14159265358979323846;
static const float kTwoPi = 6.28318530717958647692;
static const float kInvPi = 0.31830988618379067154;

// Minimum microfacet roughness alpha = roughness^2 (matches docs/pbr_lighting_materials.html §5/§17).
static const float kBrdfMinAlpha = 1e-4;
static const float kBrdfMinSheenRoughness = 0.045;
static const float kBrdfClearcoatF0 = 0.04;

static const uint kBrdfLobeDiffuse = 0u;
static const uint kBrdfLobeSpecular = 1u;
static const uint kBrdfLobeClearcoat = 2u;

struct BrdfSurface
{
    float3 normal;
    float3 tangent;
    float3 bitangent;
    float3 diffuseAlbedo; // c_diff = baseColor * (1 - metallic)
    float3 f0;
    float f90;            // 1.0 for core glTF; lerp(specularWeight, 1.0, metallic) under KHR_materials_specular
    float roughness;      // perceptual roughness in [0, 1]

    // Sparse KHR PBR-next parameters (0 when unused)
    float anisotropyStrength;
    float clearcoat;
    float clearcoatRoughness;
    float3 clearcoatNormal;
    float3 sheenColor;
    float sheenRoughness;
    float iridescence;
    float iridescenceIor;
    float iridescenceThickness; // nanometers
};

struct BrdfEval
{
    float3 diffuse;
    float3 specular;

    float3 total()
    {
        return diffuse + specular;
    }
};

struct BrdfSample
{
    float3 direction;
    float3 weight;         // (diffuse + specular) * NdotL / pdf
    float3 diffuseWeight;  // diffuse * NdotL / pdf
    float3 specularWeight; // specular * NdotL / pdf
    float pdf;
    uint lobe;
    bool valid;
};

float brdfMax3(float3 v)
{
    return max(v.x, max(v.y, v.z));
}

float brdfLuminance(float3 c)
{
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

// Duff et al. 2017 branchless orthonormal basis around unit normal N.
void buildOrthonormalBasis(float3 N, out float3 T, out float3 B)
{
    const float s = (N.z >= 0.0) ? 1.0 : -1.0;
    const float a = -1.0 / (s + N.z);
    const float b = N.x * N.y * a;
    T = float3(1.0 + s * N.x * N.x * a, s * b, -s * N.x);
    B = float3(b, s + N.y * N.y * a, -N.y);
}

BrdfSurface makeBrdfSurface(float3 normal, float3 diffuseAlbedo, float3 f0, float roughness, float f90 = 1.0)
{
    BrdfSurface s;
    s.normal = normal;
    buildOrthonormalBasis(normal, s.tangent, s.bitangent);
    s.diffuseAlbedo = diffuseAlbedo;
    s.f0 = f0;
    s.f90 = f90;
    s.roughness = roughness;
    s.anisotropyStrength = 0.0;
    s.clearcoat = 0.0;
    s.clearcoatRoughness = 0.0;
    s.clearcoatNormal = normal;
    s.sheenColor = float3(0.0, 0.0, 0.0);
    s.sheenRoughness = 0.0;
    s.iridescence = 0.0;
    s.iridescenceIor = 1.3;
    s.iridescenceThickness = 0.0;
    return s;
}

// -----------------------------------------------------------------------------
// Fresnel (Schlick + KHR_materials_iridescence thin-film interference)
// -----------------------------------------------------------------------------

float fresnelSchlickScalar(float f0, float f90, float cosTheta)
{
    const float x = saturate(1.0 - cosTheta);
    const float x2 = x * x;
    return f0 + (f90 - f0) * (x2 * x2 * x);
}

float3 fresnelSchlick(float3 f0, float3 f90, float cosTheta)
{
    const float x = saturate(1.0 - cosTheta);
    const float x2 = x * x;
    return f0 + (f90 - f0) * (x2 * x2 * x);
}

float3 fresnelSchlick(float3 f0, float f90, float cosTheta)
{
    return fresnelSchlick(f0, float3(f90, f90, f90), cosTheta);
}

float3 fresnelSchlick(float3 f0, float cosTheta)
{
    return fresnelSchlick(f0, float3(1.0, 1.0, 1.0), cosTheta);
}

// Belcour & Barla 2017 / Khronos KHR_materials_iridescence spectral sensitivity integral in linear sRGB.
float3 evalIridescenceSensitivity(float opd, float3 shift)
{
    const float phase = kTwoPi * opd * 1e-9;
    const float3 val = float3(5.4856e-13, 4.4201e-13, 5.2481e-13);
    const float3 pos = float3(1.6810e+06, 1.7953e+06, 2.2084e+06);
    const float3 var = float3(4.3278e+09, 9.3046e+09, 6.6121e+09);

    float3 xyz = val * sqrt(kTwoPi * var) * cos(pos * phase + shift) * exp(-(phase * phase) * var);
    xyz.x += 9.7470e-14 * sqrt(kTwoPi * 4.5282e+09) * cos(2.2399e+06 * phase + shift.x) *
             exp(-4.5282e+09 * (phase * phase));
    xyz /= 1.0685e-7;

    const float3x3 xyzToSrgb = float3x3(
         3.2404542, -1.5371385, -0.4985314,
        -0.9692660,  1.8760108,  0.0415560,
         0.0556434, -0.2040259,  1.0572252);
    return mul(xyzToSrgb, xyz);
}

float iorToFresnel0(float transmittedIor, float incidentIor)
{
    const float r = (transmittedIor - incidentIor) / max(transmittedIor + incidentIor, 1e-4);
    return r * r;
}

float3 iorToFresnel0Vec3(float3 transmittedIor, float incidentIor)
{
    const float3 r = (transmittedIor - float3(incidentIor)) / max(transmittedIor + float3(incidentIor), float3(1e-4));
    return r * r;
}

float3 fresnel0ToIor(float3 f0)
{
    const float3 s = sqrt(clamp(f0, float3(0.0), float3(0.9999)));
    return (float3(1.0) + s) / max(float3(1.0) - s, float3(1e-4));
}

float3 evalIridescence(float outsideIor, float eta2, float cosTheta1, float thinFilmThickness, float3 baseF0)
{
    if (thinFilmThickness <= 0.0)
    {
        return baseF0;
    }

    const float c1 = saturate(cosTheta1);
    const float iridescenceIor = lerp(outsideIor, max(eta2, 1.0), smoothstep(0.0, 0.03, thinFilmThickness));
    const float etaRatio = outsideIor / max(iridescenceIor, 1e-4);
    const float sinTheta2Sq = etaRatio * etaRatio * max(1.0 - c1 * c1, 0.0);
    const float cosTheta2Sq = 1.0 - sinTheta2Sq;
    if (cosTheta2Sq < 0.0)
    {
        return float3(1.0, 1.0, 1.0);
    }
    const float cosTheta2 = sqrt(cosTheta2Sq);

    // First interface: outside medium -> thin film
    const float R0 = iorToFresnel0(iridescenceIor, outsideIor);
    const float R12 = fresnelSchlickScalar(R0, 1.0, c1);
    const float T121 = 1.0 - R12;
    const float phi12 = (iridescenceIor < outsideIor) ? kPi : 0.0;
    const float phi21 = kPi - phi12;

    // Second interface: thin film -> base surface
    const float3 baseIor = fresnel0ToIor(baseF0);
    const float3 R1 = iorToFresnel0Vec3(baseIor, iridescenceIor);
    const float3 R23 = fresnelSchlick(R1, 1.0, cosTheta2);
    const float3 phi23 = float3(
        (baseIor.x < iridescenceIor) ? kPi : 0.0,
        (baseIor.y < iridescenceIor) ? kPi : 0.0,
        (baseIor.z < iridescenceIor) ? kPi : 0.0);

    const float opd = 2.0 * iridescenceIor * thinFilmThickness * cosTheta2;
    const float3 phi = float3(phi21, phi21, phi21) + phi23;

    const float3 R123 = clamp(R12 * R23, float3(1e-5), float3(0.9999));
    const float3 r123 = sqrt(R123);
    const float3 Rs = (T121 * T121) * R23 / max(float3(1.0) - R123, float3(1e-5));
    const float3 C0 = float3(R12, R12, R12) + Rs;
    float3 I = C0;

    float3 Cm = Rs - float3(T121, T121, T121);
    [unroll]
    for (int m = 1; m <= 2; ++m)
    {
        Cm *= r123;
        const float3 Sm = 2.0 * evalIridescenceSensitivity(float(m) * opd, float(m) * phi);
        I += Cm * Sm;
    }

    return saturate(I);
}

// -----------------------------------------------------------------------------
// Isotropic & Anisotropic GGX (glTF 2.0 Appendix B + KHR_materials_anisotropy)
// -----------------------------------------------------------------------------

float roughnessToAlpha(float roughness)
{
    const float r = saturate(roughness);
    return max(r * r, kBrdfMinAlpha);
}

void computeAnisotropicAlphas(float roughness, float anisotropyStrength, out float at, out float ab)
{
    const float alpha = roughnessToAlpha(roughness);
    const float k = saturate(anisotropyStrength);
    at = clamp(lerp(alpha, 1.0, k * k), kBrdfMinAlpha, 1.0);
    ab = alpha;
}

// fp32-safe GGX NDF: avoids catastrophic cancellation of NdotH^2*(a2-1)+1 when a2 <= 1e-7.
float D_GGX(float NdotH, float alpha)
{
    const float a = max(alpha, kBrdfMinAlpha);
    const float a2 = a * a;
    const float nh = saturate(NdotH);
    const float sin2 = max(1.0 - nh * nh, 0.0);
    const float d = sin2 + nh * nh * a2;
    return a2 / max(kPi * d * d, 1e-24);
}

// Height-correlated Smith visibility (already includes 1 / (4 * NdotL * NdotV)).
float V_GGX(float NdotL, float NdotV, float alpha)
{
    if (NdotL <= 0.0 || NdotV <= 0.0)
    {
        return 0.0;
    }
    const float a = max(alpha, kBrdfMinAlpha);
    const float a2 = a * a;
    const float nl = saturate(NdotL);
    const float nv = saturate(NdotV);
    const float ggxV = nl * sqrt(nv * nv + a2 * max(1.0 - nv * nv, 0.0));
    const float ggxL = nv * sqrt(nl * nl + a2 * max(1.0 - nl * nl, 0.0));
    const float denom = ggxV + ggxL;
    return (denom > 0.0) ? (0.5 / max(denom, 1e-12)) : 0.0;
}

float G1_GGX(float NdotW, float alpha)
{
    if (NdotW <= 0.0)
    {
        return 0.0;
    }
    const float a = max(alpha, kBrdfMinAlpha);
    const float a2 = a * a;
    const float nw = saturate(NdotW);
    return (2.0 * nw) / max(nw + sqrt(nw * nw + a2 * max(1.0 - nw * nw, 0.0)), 1e-12);
}

float D_GGX_Anisotropic(float NdotH, float TdotH, float BdotH, float at, float ab)
{
    const float ax = max(at, kBrdfMinAlpha);
    const float ay = max(ab, kBrdfMinAlpha);
    const float a2 = ax * ay;
    const float3 f = float3(ay * TdotH, ax * BdotH, a2 * saturate(NdotH));
    const float w2 = a2 / max(dot(f, f), 1e-24);
    return a2 * w2 * w2 * kInvPi;
}

float V_GGX_Anisotropic(float NdotL, float NdotV, float TdotL, float BdotL, float TdotV, float BdotV, float at, float ab)
{
    if (NdotL <= 0.0 || NdotV <= 0.0)
    {
        return 0.0;
    }
    const float ax = max(at, kBrdfMinAlpha);
    const float ay = max(ab, kBrdfMinAlpha);
    const float nl = saturate(NdotL);
    const float nv = saturate(NdotV);
    const float ggxV = nl * length(float3(ax * TdotV, ay * BdotV, nv));
    const float ggxL = nv * length(float3(ax * TdotL, ay * BdotL, nl));
    const float denom = ggxV + ggxL;
    return (denom > 0.0) ? (0.5 / max(denom, 1e-12)) : 0.0;
}

float G1_GGX_Anisotropic(float NdotW, float TdotW, float BdotW, float at, float ab)
{
    if (NdotW <= 0.0)
    {
        return 0.0;
    }
    const float ax = max(at, kBrdfMinAlpha);
    const float ay = max(ab, kBrdfMinAlpha);
    const float nw = saturate(NdotW);
    return (2.0 * nw) / max(nw + length(float3(ax * TdotW, ay * BdotW, nw)), 1e-12);
}

// -----------------------------------------------------------------------------
// Charlie Sheen (Estevez & Kulla 2017 / Khronos KHR_materials_sheen)
// -----------------------------------------------------------------------------

float D_Charlie(float sheenRoughness, float NdotH)
{
    const float r = clamp(sheenRoughness, kBrdfMinSheenRoughness, 1.0);
    const float alphaG = r * r;
    const float invR = 1.0 / alphaG;
    const float nh = saturate(NdotH);
    const float sin2h = max(1.0 - nh * nh, 0.0078125);
    return (2.0 + invR) * pow(sin2h, invR * 0.5) / kTwoPi;
}

float charlieL(float x, float alphaG)
{
    const float rInv = 1.0 - saturate(alphaG);
    const float t = rInv * rInv;
    const float a = lerp(21.5473, 25.3245, t);
    const float b = lerp(3.82987, 3.32435, t);
    const float c = lerp(0.19823, 0.16801, t);
    const float d = lerp(-1.97760, -1.27393, t);
    const float e = lerp(-4.32054, -4.85967, t);
    return a / (1.0 + b * pow(max(x, 1e-6), c)) + d * x + e;
}

float charlieLambda(float cosTheta, float alphaG)
{
    const float x = saturate(cosTheta);
    if (x < 0.5)
    {
        return exp(charlieL(x, alphaG));
    }
    return exp(2.0 * charlieL(0.5, alphaG) - charlieL(1.0 - x, alphaG));
}

float V_Charlie(float sheenRoughness, float NdotL, float NdotV)
{
    if (NdotL <= 0.0 || NdotV <= 0.0)
    {
        return 0.0;
    }
    const float r = clamp(sheenRoughness, kBrdfMinSheenRoughness, 1.0);
    const float alphaG = r * r;
    const float denom = 4.0 * saturate(NdotL) * saturate(NdotV) *
                        (1.0 + charlieLambda(NdotV, alphaG) + charlieLambda(NdotL, alphaG));
    return clamp(1.0 / max(denom, 1e-6), 0.0, 1.0);
}

// Conservative analytic fit to Estevez & Kulla Charlie directional albedo E(cosTheta, sheenRoughness).
float charlieDirectionalAlbedo(float cosTheta, float sheenRoughness)
{
    const float x = saturate(cosTheta);
    const float r = clamp(sheenRoughness, kBrdfMinSheenRoughness, 1.0);
    const float eNormal = 0.01 + 0.18 * r * r;
    const float eGrazing = lerp(0.80, 0.45, r);
    const float exponent = lerp(4.5, 2.0, r);
    return saturate(lerp(eNormal, eGrazing, pow(1.0 - x, exponent)));
}

// -----------------------------------------------------------------------------
// Specular albedo guide approximation (Karis / DLSS-RR)
// -----------------------------------------------------------------------------

float3 envBrdfApprox(float3 f0, float f90, float NdotV, float roughness)
{
    const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
    const float4 r = saturate(roughness) * c0 + c1;
    const float a004 = min(r.x * r.x, exp2(-9.28 * saturate(NdotV))) * r.x + r.y;
    const float2 ab = float2(-1.04, 1.04) * a004 + r.zw;
    return saturate(f0 * ab.x + float3(f90 * ab.y));
}

float3 envBrdfApprox(float3 f0, float NdotV, float roughness)
{
    return envBrdfApprox(f0, 1.0, NdotV, roughness);
}

// Conservative height-correlated GGX directional albedo bound (matches f0 at NdotV=1, bounds grazing Smith G2).
float3 brdfSpecularDirectionalAlbedo(float3 f0, float f90, float cosTheta, float roughness)
{
    const float3 karis = envBrdfApprox(f0, f90, cosTheta, roughness);
    const float x = saturate(1.0 - cosTheta);
    const float x2 = x * x;
    const float x5 = x2 * x2 * x;
    const float3 roughFresnel = f0 + (float3(f90) - f0) * (x5 * (1.0 - 0.5 * saturate(roughness)));
    return saturate(max(karis, roughFresnel));
}

// -----------------------------------------------------------------------------
// Evaluation (core glTF Appendix B + full KHR PBR-next BSDF)
// -----------------------------------------------------------------------------

// Fast core glTF 2.0 Appendix B split evaluation directly from guide values.
BrdfEval evalBrdfSplit(float3 N, float3 cDiff, float3 f0, float roughness, float3 V, float3 L, float f90 = 1.0)
{
    BrdfEval outEval;
    outEval.diffuse = float3(0.0, 0.0, 0.0);
    outEval.specular = float3(0.0, 0.0, 0.0);

    const float NdotL = dot(N, L);
    const float NdotV = dot(N, V);
    if (NdotL <= 0.0 || NdotV <= 0.0)
    {
        return outEval;
    }

    const float3 Hsum = V + L;
    const float Hlen2 = dot(Hsum, Hsum);
    if (Hlen2 <= 1e-12)
    {
        return outEval;
    }
    const float3 H = Hsum * rsqrt(Hlen2);
    const float NdotH = saturate(dot(N, H));
    const float VdotH = saturate(dot(V, H));

    const float alpha = roughnessToAlpha(roughness);
    const float3 F = fresnelSchlick(f0, f90, VdotH);
    const float D = D_GGX(NdotH, alpha);
    const float Vis = V_GGX(NdotL, NdotV, alpha);

    // Reciprocal directional-albedo diffuse weighting guarantees rho(V) <= 1.0 at all grazing angles.
    const float3 eSpecV = brdfSpecularDirectionalAlbedo(f0, f90, NdotV, roughness);
    const float3 eSpecL = brdfSpecularDirectionalAlbedo(f0, f90, NdotL, roughness);
    const float diffEnergy = saturate(min(1.0 - brdfMax3(eSpecV), 1.0 - brdfMax3(eSpecL)));
    outEval.diffuse = diffEnergy * cDiff * kInvPi;
    outEval.specular = F * (D * Vis);
    return outEval;
}

float3 evalBrdf(float3 N, float3 cDiff, float3 f0, float roughness, float3 V, float3 L, float f90 = 1.0)
{
    return evalBrdfSplit(N, cDiff, f0, roughness, V, L, f90).total();
}

// Full glTF 2.0 Appendix B + Anisotropy + Iridescence + Sheen + Clearcoat split evaluation.
BrdfEval evalBrdfSplit(BrdfSurface s, float3 V, float3 L)
{
    BrdfEval outEval;
    outEval.diffuse = float3(0.0, 0.0, 0.0);
    outEval.specular = float3(0.0, 0.0, 0.0);

    const float NdotL = dot(s.normal, L);
    const float NdotV = dot(s.normal, V);
    if (NdotL <= 0.0 || NdotV <= 0.0)
    {
        return outEval;
    }

    const float3 Hsum = V + L;
    const float Hlen2 = dot(Hsum, Hsum);
    if (Hlen2 <= 1e-12)
    {
        return outEval;
    }
    const float3 H = Hsum * rsqrt(Hlen2);
    const float NdotH = saturate(dot(s.normal, H));
    const float VdotH = saturate(dot(V, H));

    // Base Fresnel (with optional KHR_materials_iridescence thin-film interference)
    float3 F = fresnelSchlick(s.f0, s.f90, VdotH);
    float3 eSpecV = brdfSpecularDirectionalAlbedo(s.f0, s.f90, NdotV, s.roughness);
    float3 eSpecL = brdfSpecularDirectionalAlbedo(s.f0, s.f90, NdotL, s.roughness);
    if (s.iridescence > 0.0 && s.iridescenceThickness > 0.0)
    {
        const float irid = saturate(s.iridescence);
        const float outsideIor = lerp(1.0, 1.5, saturate(s.clearcoat));
        const float3 fIrid = evalIridescence(outsideIor, s.iridescenceIor, VdotH, s.iridescenceThickness, s.f0);
        const float3 fIridV = evalIridescence(outsideIor, s.iridescenceIor, NdotV, s.iridescenceThickness, s.f0);
        const float3 fIridL = evalIridescence(outsideIor, s.iridescenceIor, NdotL, s.iridescenceThickness, s.f0);
        F = lerp(F, fIrid, irid);
        eSpecV = lerp(eSpecV, fIridV, irid);
        eSpecL = lerp(eSpecL, fIridL, irid);
    }

    // Base microfacet specular (isotropic or anisotropic GGX)
    float D = 0.0;
    float Vis = 0.0;
    if (s.anisotropyStrength > 0.0)
    {
        float at;
        float ab;
        computeAnisotropicAlphas(s.roughness, s.anisotropyStrength, at, ab);
        const float TdotH = dot(s.tangent, H);
        const float BdotH = dot(s.bitangent, H);
        const float TdotL = dot(s.tangent, L);
        const float BdotL = dot(s.bitangent, L);
        const float TdotV = dot(s.tangent, V);
        const float BdotV = dot(s.bitangent, V);
        D = D_GGX_Anisotropic(NdotH, TdotH, BdotH, at, ab);
        Vis = V_GGX_Anisotropic(NdotL, NdotV, TdotL, BdotL, TdotV, BdotV, at, ab);
    }
    else
    {
        const float alpha = roughnessToAlpha(s.roughness);
        D = D_GGX(NdotH, alpha);
        Vis = V_GGX(NdotL, NdotV, alpha);
    }

    const float diffEnergy = saturate(min(1.0 - brdfMax3(eSpecV), 1.0 - brdfMax3(eSpecL)));
    float3 diffuse = diffEnergy * s.diffuseAlbedo * kInvPi;
    float3 specular = F * (D * Vis);

    // KHR_materials_sheen: energy-conserving Charlie cloth layer over base
    const float maxSheen = brdfMax3(s.sheenColor);
    if (maxSheen > 0.0)
    {
        const float eV = charlieDirectionalAlbedo(NdotV, s.sheenRoughness);
        const float eL = charlieDirectionalAlbedo(NdotL, s.sheenRoughness);
        const float sheenScale = saturate(min(1.0 - maxSheen * eV, 1.0 - maxSheen * eL));
        const float3 fSheen = s.sheenColor * (D_Charlie(s.sheenRoughness, NdotH) *
                                              V_Charlie(s.sheenRoughness, NdotL, NdotV));
        diffuse = diffuse * sheenScale + fSheen;
        specular *= sheenScale;
    }

    // KHR_materials_clearcoat: dielectric coat (ior = 1.5, f0 = 0.04) attenuating underlying layers
    if (s.clearcoat > 0.0)
    {
        const float cc = saturate(s.clearcoat);
        const float NdotL_c = dot(s.clearcoatNormal, L);
        const float NdotV_c = dot(s.clearcoatNormal, V);
        const float eCoatV = cc * brdfSpecularDirectionalAlbedo(float3(kBrdfClearcoatF0), 1.0, saturate(NdotV_c),
                                                                s.clearcoatRoughness).r;
        const float eCoatL = cc * brdfSpecularDirectionalAlbedo(float3(kBrdfClearcoatF0), 1.0, saturate(NdotL_c),
                                                                s.clearcoatRoughness).r;
        const float coatAtten = saturate(min(1.0 - eCoatV, 1.0 - eCoatL));
        diffuse *= coatAtten;
        specular *= coatAtten;

        if (NdotL_c > 0.0 && NdotV_c > 0.0)
        {
            const float Fc = fresnelSchlickScalar(kBrdfClearcoatF0, 1.0, VdotH);
            const float NdotH_c = saturate(dot(s.clearcoatNormal, H));
            const float alphaCc = roughnessToAlpha(s.clearcoatRoughness);
            const float fCc = cc * Fc * D_GGX(NdotH_c, alphaCc) * V_GGX(NdotL_c, NdotV_c, alphaCc);
            specular += float3(fCc, fCc, fCc);
        }
    }

    outEval.diffuse = diffuse;
    outEval.specular = specular;
    return outEval;
}

float3 evalBrdf(BrdfSurface s, float3 V, float3 L)
{
    return evalBrdfSplit(s, V, L).total();
}

// -----------------------------------------------------------------------------
// Importance Sampling (GGX VNDF spherical cap + cosine hemisphere + multi-lobe MIS PDF)
// -----------------------------------------------------------------------------

float3 sampleCosineHemisphereLocal(float2 u)
{
    const float r = sqrt(saturate(u.x));
    const float phi = kTwoPi * u.y;
    const float z = sqrt(saturate(1.0 - u.x));
    return float3(r * cos(phi), r * sin(phi), z);
}

// Dupuy & Benyoub 2023: Sampling Visible GGX Normals with Spherical Caps (isotropic & anisotropic).
float3 sampleGgxVndfLocal(float3 vLocal, float ax, float ay, float2 u)
{
    const float3 vRaw = float3(vLocal.x * ax, vLocal.y * ay, max(vLocal.z, 1e-6));
    const float3 vStd = vRaw * rsqrt(max(dot(vRaw, vRaw), 1e-24));
    const float phi = kTwoPi * u.x;
    const float z = mad(1.0 - saturate(u.y), 1.0 + vStd.z, -vStd.z);
    const float sinTheta = sqrt(saturate(1.0 - z * z));
    const float3 c = float3(sinTheta * cos(phi), sinTheta * sin(phi), z);
    const float3 hStd = c + vStd;
    const float3 hRaw = float3(hStd.x * ax, hStd.y * ay, max(hStd.z, 0.0));
    const float hLen2 = dot(hRaw, hRaw);
    return (hLen2 > 1e-24) ? (hRaw * rsqrt(hLen2)) : float3(0.0, 0.0, 1.0);
}

// World-space isotropic GGX VNDF half-vector helper.
float3 sampleGgxVndf(float3 N, float3 V, float alpha, float2 u)
{
    float3 T;
    float3 B;
    buildOrthonormalBasis(N, T, B);
    const float a = max(alpha, kBrdfMinAlpha);
    const float3 vLocal = float3(dot(V, T), dot(V, B), max(dot(V, N), 1e-6));
    const float3 hLocal = sampleGgxVndfLocal(vLocal, a, a, u);
    return normalize(T * hLocal.x + B * hLocal.y + N * hLocal.z);
}

// Probabilistic lobe weights (diffuse, base specular, clearcoat) summing to 1.0.
float3 computeBrdfLobeProbabilities(BrdfSurface s, float3 V)
{
    const float NdotV = saturate(dot(s.normal, V));
    float3 eSpec = envBrdfApprox(s.f0, s.f90, NdotV, s.roughness);
    if (s.iridescence > 0.0 && s.iridescenceThickness > 0.0)
    {
        const float outsideIor = lerp(1.0, 1.5, saturate(s.clearcoat));
        const float3 fIrid = evalIridescence(outsideIor, s.iridescenceIor, NdotV, s.iridescenceThickness, s.f0);
        eSpec = lerp(eSpec, fIrid, saturate(s.iridescence));
    }

    float wDiff = brdfLuminance(s.diffuseAlbedo) * saturate(1.0 - brdfMax3(eSpec));
    float wSpec = brdfLuminance(eSpec);

    const float maxSheen = brdfMax3(s.sheenColor);
    if (maxSheen > 0.0)
    {
        const float eV = charlieDirectionalAlbedo(NdotV, s.sheenRoughness);
        const float sheenScale = saturate(1.0 - maxSheen * eV);
        wDiff = wDiff * sheenScale + brdfLuminance(s.sheenColor) * eV;
        wSpec *= sheenScale;
    }

    float wCoat = 0.0;
    if (s.clearcoat > 0.0 && dot(s.clearcoatNormal, V) > 0.0)
    {
        const float cc = saturate(s.clearcoat);
        wCoat = cc * envBrdfApprox(float3(kBrdfClearcoatF0), 1.0, saturate(dot(s.clearcoatNormal, V)),
                                   s.clearcoatRoughness).r;
        const float coatAtten = saturate(1.0 - wCoat);
        wDiff *= coatAtten;
        wSpec *= coatAtten;
    }

    const float total = wDiff + wSpec + wCoat;
    if (total <= 1e-7)
    {
        return float3(1.0, 0.0, 0.0);
    }

    float3 probs = float3(wDiff, wSpec, wCoat) / total;

    // Keep a small floor on active non-zero lobes to prevent extreme importance-sampling weights.
    const float kMinActiveProb = 0.05;
    if (probs.x > 0.0) { probs.x = max(probs.x, kMinActiveProb); }
    if (probs.y > 0.0) { probs.y = max(probs.y, kMinActiveProb); }
    if (probs.z > 0.0) { probs.z = max(probs.z, kMinActiveProb); }
    return probs / (probs.x + probs.y + probs.z);
}

float pdfBrdf(BrdfSurface s, float3 V, float3 L)
{
    const float NdotL = dot(s.normal, L);
    const float NdotV = dot(s.normal, V);
    if (NdotL <= 0.0 || NdotV <= 0.0)
    {
        return 0.0;
    }

    const float3 Hsum = V + L;
    const float Hlen2 = dot(Hsum, Hsum);
    if (Hlen2 <= 1e-12)
    {
        return 0.0;
    }
    const float3 H = Hsum * rsqrt(Hlen2);
    const float NdotH = saturate(dot(s.normal, H));

    const float3 probs = computeBrdfLobeProbabilities(s, V);
    float pdf = probs.x * (NdotL * kInvPi);

    if (probs.y > 0.0)
    {
        float pdfSpec = 0.0;
        if (s.anisotropyStrength > 0.0)
        {
            float at;
            float ab;
            computeAnisotropicAlphas(s.roughness, s.anisotropyStrength, at, ab);
            const float D = D_GGX_Anisotropic(NdotH, dot(s.tangent, H), dot(s.bitangent, H), at, ab);
            const float G1 = G1_GGX_Anisotropic(NdotV, dot(s.tangent, V), dot(s.bitangent, V), at, ab);
            pdfSpec = (G1 * D) / max(4.0 * NdotV, 1e-12);
        }
        else
        {
            const float alpha = roughnessToAlpha(s.roughness);
            const float D = D_GGX(NdotH, alpha);
            const float G1 = G1_GGX(NdotV, alpha);
            pdfSpec = (G1 * D) / max(4.0 * NdotV, 1e-12);
        }
        pdf += probs.y * pdfSpec;
    }

    if (probs.z > 0.0)
    {
        const float NdotL_c = dot(s.clearcoatNormal, L);
        const float NdotV_c = dot(s.clearcoatNormal, V);
        if (NdotL_c > 0.0 && NdotV_c > 0.0)
        {
            const float NdotH_c = saturate(dot(s.clearcoatNormal, H));
            const float alphaCc = roughnessToAlpha(s.clearcoatRoughness);
            const float D_c = D_GGX(NdotH_c, alphaCc);
            const float G1_c = G1_GGX(NdotV_c, alphaCc);
            pdf += probs.z * ((G1_c * D_c) / max(4.0 * NdotV_c, 1e-12));
        }
    }

    return pdf;
}

BrdfSample sampleBrdf(BrdfSurface s, float3 V, float3 u)
{
    BrdfSample outSample;
    outSample.direction = float3(0.0, 0.0, 0.0);
    outSample.weight = float3(0.0, 0.0, 0.0);
    outSample.diffuseWeight = float3(0.0, 0.0, 0.0);
    outSample.specularWeight = float3(0.0, 0.0, 0.0);
    outSample.pdf = 0.0;
    outSample.lobe = kBrdfLobeDiffuse;
    outSample.valid = false;

    const float NdotV = dot(s.normal, V);
    if (NdotV <= 0.0)
    {
        return outSample;
    }

    const float3 probs = computeBrdfLobeProbabilities(s, V);
    const float uLobe = saturate(u.z);

    float3 L = float3(0.0, 0.0, 0.0);
    if (uLobe < probs.x)
    {
        outSample.lobe = kBrdfLobeDiffuse;
        const float3 lLocal = sampleCosineHemisphereLocal(u.xy);
        L = normalize(s.tangent * lLocal.x + s.bitangent * lLocal.y + s.normal * lLocal.z);
    }
    else if (uLobe < probs.x + probs.y)
    {
        outSample.lobe = kBrdfLobeSpecular;
        float at;
        float ab;
        if (s.anisotropyStrength > 0.0)
        {
            computeAnisotropicAlphas(s.roughness, s.anisotropyStrength, at, ab);
        }
        else
        {
            at = roughnessToAlpha(s.roughness);
            ab = at;
        }
        const float3 vLocal = float3(dot(V, s.tangent), dot(V, s.bitangent), max(NdotV, 1e-6));
        const float3 hLocal = sampleGgxVndfLocal(vLocal, at, ab, u.xy);
        const float3 H = normalize(s.tangent * hLocal.x + s.bitangent * hLocal.y + s.normal * hLocal.z);
        L = reflect(-V, H);
    }
    else
    {
        outSample.lobe = kBrdfLobeClearcoat;
        const float alphaCc = roughnessToAlpha(s.clearcoatRoughness);
        const float3 H = sampleGgxVndf(s.clearcoatNormal, V, alphaCc, u.xy);
        L = reflect(-V, H);
        if (dot(s.clearcoatNormal, L) <= 0.0)
        {
            return outSample;
        }
    }

    const float NdotL = dot(s.normal, L);
    if (NdotL <= 0.0)
    {
        return outSample;
    }

    const float pdf = pdfBrdf(s, V, L);
    if (pdf <= 1e-12 || !isfinite(pdf))
    {
        return outSample;
    }

    const BrdfEval eval = evalBrdfSplit(s, V, L);
    const float scale = NdotL / pdf;
    outSample.direction = L;
    outSample.diffuseWeight = eval.diffuse * scale;
    outSample.specularWeight = eval.specular * scale;
    outSample.weight = outSample.diffuseWeight + outSample.specularWeight;
    outSample.pdf = pdf;
    outSample.valid = true;
    return outSample;
}

#endif
