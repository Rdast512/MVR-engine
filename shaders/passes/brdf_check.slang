#include "material/brdf.slang"

// M3.1 isolated GPU verification compute shader: verifies glTF 2.0 Appendix B + KHR PBR-next BRDF
// invariants (zero NaNs/Infs at grazing/r=0, positive finite PDFs, exact sample/PDF match,
// energy conservation rho <= 1, white-furnace sanity, Helmholtz reciprocity, and split parity).

struct BrdfCheckPushData
{
    uint64_t resultsBuffer;
    uint sampleCount;
    uint caseCount;
};

[[vk::push_constant]] ConstantBuffer<BrdfCheckPushData> push;

// Must match BrdfCheckCaseResult in src/checks/check_suite_brdf.cpp (48 B)
struct BrdfCheckCaseResult
{
    float rhoR;
    float rhoG;
    float rhoB;
    float pdfCosIntegral;
    float maxRecipErr;
    float maxSplitErr;
    float metricA;
    float metricB;
    uint nanInfCount;
    uint invalidPdfCount;
    uint validSampleCount;
    uint pad0;
};

uint pcgHash(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float u01(uint seed)
{
    return float(pcgHash(seed) & 0x00ffffffu) * (1.0 / 16777216.0);
}

// 3D low-discrepancy R3 Kronecker sequence (phi_3^4 = phi_3 + 1; all 3 dimensions linearly independent).
float3 lowDiscrepancy3(uint i, uint caseId)
{
    const float3 shift = float3(
        u01(caseId * 3u + 11u),
        u01(caseId * 3u + 23u),
        u01(caseId * 3u + 37u));
    const float fi = float(i) + 0.5;
    return frac(shift + fi * float3(0.8191725134, 0.6710436067, 0.5497004779));
}

bool isFiniteVec3(float3 v)
{
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
}

float3 dirFromSpherical(float cosTheta, float phi)
{
    const float sinTheta = sqrt(saturate(1.0 - cosTheta * cosTheta));
    return float3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
}

void setupCase(uint caseId, out BrdfSurface s, out float3 V)
{
    const float3 N = float3(0.0, 0.0, 1.0);
    s = makeBrdfSurface(N, float3(0.8, 0.8, 0.8), float3(0.04, 0.04, 0.04), 0.5, 1.0);
    s.tangent = float3(1.0, 0.0, 0.0);
    s.bitangent = float3(0.0, 1.0, 0.0);
    V = N;

    if (caseId == 0u)
    {
        // Worked example: white plastic (base 0.8, m 0, r 0.5)
        s = makeBrdfSurface(N, float3(0.8, 0.8, 0.8), float3(0.04, 0.04, 0.04), 0.5);
        V = N;
    }
    else if (caseId == 1u)
    {
        // Worked example: glTF default (base 1.0, m 1, r 1.0)
        s = makeBrdfSurface(N, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0), 1.0);
        V = N;
    }
    else if (caseId == 2u)
    {
        // Worked example: dark rubber (base 0.05, m 0, r 1.0)
        s = makeBrdfSurface(N, float3(0.05, 0.05, 0.05), float3(0.04, 0.04, 0.04), 1.0);
        V = N;
    }
    else if (caseId == 3u)
    {
        // White furnace: pure white Lambertian (f0=0, f90=0)
        s = makeBrdfSurface(N, float3(1.0, 1.0, 1.0), float3(0.0, 0.0, 0.0), 1.0, 0.0);
        V = dirFromSpherical(0.70710678, 0.3);
    }
    else if (caseId == 4u)
    {
        // White furnace: mirror white metal at roughness = 0.0
        s = makeBrdfSurface(N, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0), 0.0, 1.0);
        V = N;
    }
    else if (caseId == 5u)
    {
        // Rough white metal (r = 0.5, theta = 60 deg)
        s = makeBrdfSurface(N, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0), 0.5, 1.0);
        V = dirFromSpherical(0.5, 0.7);
    }
    else if (caseId == 6u)
    {
        // Extreme grazing angle (NdotV = 1e-4) at roughness = 0.0
        s = makeBrdfSurface(N, float3(1.0, 1.0, 1.0), float3(0.04, 0.04, 0.04), 0.0, 1.0);
        V = dirFromSpherical(1e-4, 1.2);
    }
    else if (caseId == 7u)
    {
        // White dielectric (r = 0.25, theta = 30 deg)
        s = makeBrdfSurface(N, float3(1.0, 1.0, 1.0), float3(0.04, 0.04, 0.04), 0.25, 1.0);
        V = dirFromSpherical(0.8660254, 0.5);
    }
    else if (caseId == 8u)
    {
        // White dielectric at grazing (r = 0.25, theta = 80 deg)
        s = makeBrdfSurface(N, float3(1.0, 1.0, 1.0), float3(0.04, 0.04, 0.04), 0.25, 1.0);
        V = dirFromSpherical(0.1736482, 0.5);
    }
    else if (caseId == 9u)
    {
        // Gold metal (r = 0.15, theta = 45 deg)
        s = makeBrdfSurface(N, float3(0.0, 0.0, 0.0), float3(1.0, 0.77, 0.34), 0.15, 1.0);
        V = dirFromSpherical(0.70710678, 1.1);
    }
    else if (caseId == 10u)
    {
        // Semi-metallic (m = 0.5, r = 0.4)
        const float3 baseCol = float3(0.9, 0.4, 0.2);
        s = makeBrdfSurface(N, baseCol * 0.5, lerp(float3(0.04), baseCol, 0.5), 0.4, 1.0);
        V = dirFromSpherical(0.6427876, 2.0);
    }
    else if (caseId == 11u)
    {
        // KHR_materials_ior (2.4 -> f0~0.17) + KHR_materials_specular colored f0
        const float iorF0 = iorToFresnel0(2.4, 1.0);
        s = makeBrdfSurface(N, float3(1.0, 1.0, 1.0), iorF0 * float3(1.0, 0.6, 0.3), 0.3, 1.0);
        V = dirFromSpherical(0.7660444, 0.4);
    }
    else if (caseId == 12u)
    {
        // KHR_materials_specular zero weight (f0=0, f90=0)
        s = makeBrdfSurface(N, float3(0.9, 0.7, 0.5), float3(0.0, 0.0, 0.0), 0.2, 0.0);
        V = dirFromSpherical(0.3, 0.8);
    }
    else if (caseId == 13u)
    {
        // KHR_materials_anisotropy brushed metal along T
        s = makeBrdfSurface(N, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0), 0.2, 1.0);
        s.anisotropyStrength = 0.8;
        V = dirFromSpherical(0.70710678, 0.0);
    }
    else if (caseId == 14u)
    {
        // KHR_materials_anisotropy brushed metal along B
        s = makeBrdfSurface(N, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0), 0.2, 1.0);
        s.anisotropyStrength = 0.8;
        V = dirFromSpherical(0.70710678, 1.5707963);
    }
    else if (caseId == 15u)
    {
        // Extreme anisotropy (r = 0.0, anisotropy = 1.0) on white dielectric
        s = makeBrdfSurface(N, float3(1.0, 1.0, 1.0), float3(0.04, 0.04, 0.04), 0.0, 1.0);
        s.anisotropyStrength = 1.0;
        V = dirFromSpherical(0.5, 0.6);
    }
    else if (caseId == 16u)
    {
        // KHR_materials_clearcoat on white dielectric
        s = makeBrdfSurface(N, float3(1.0, 1.0, 1.0), float3(0.04, 0.04, 0.04), 0.6, 1.0);
        s.clearcoat = 1.0;
        s.clearcoatRoughness = 0.05;
        V = dirFromSpherical(0.819152, 0.2);
    }
    else if (caseId == 17u)
    {
        // KHR_materials_clearcoat at r_cc = 0.0 and grazing theta = 82 deg
        s = makeBrdfSurface(N, float3(1.0, 1.0, 1.0), float3(0.04, 0.04, 0.04), 0.4, 1.0);
        s.clearcoat = 1.0;
        s.clearcoatRoughness = 0.0;
        V = dirFromSpherical(0.1391731, 0.9);
    }
    else if (caseId == 18u)
    {
        // KHR_materials_clearcoat with distinct tilted clearcoatNormal (20 deg)
        s = makeBrdfSurface(N, float3(0.9, 0.9, 0.9), float3(0.04, 0.04, 0.04), 0.5, 1.0);
        s.clearcoat = 1.0;
        s.clearcoatRoughness = 0.15;
        s.clearcoatNormal = normalize(float3(0.3420201, 0.0, 0.9396926));
        V = dirFromSpherical(0.819152, 0.0);
    }
    else if (caseId == 19u)
    {
        // KHR_materials_sheen white velvet at theta = 30 deg
        s = makeBrdfSurface(N, float3(1.0, 1.0, 1.0), float3(0.04, 0.04, 0.04), 0.7, 1.0);
        s.sheenColor = float3(1.0, 1.0, 1.0);
        s.sheenRoughness = 0.5;
        V = dirFromSpherical(0.8660254, 0.4);
    }
    else if (caseId == 20u)
    {
        // KHR_materials_sheen white velvet at grazing theta = 78 deg
        s = makeBrdfSurface(N, float3(1.0, 1.0, 1.0), float3(0.04, 0.04, 0.04), 0.7, 1.0);
        s.sheenColor = float3(1.0, 1.0, 1.0);
        s.sheenRoughness = 0.25;
        V = dirFromSpherical(0.2079117, 1.0);
    }
    else if (caseId == 21u)
    {
        // KHR_materials_sheen extreme roughness = 0.0 (clamped) at theta = 65 deg
        s = makeBrdfSurface(N, float3(1.0, 1.0, 1.0), float3(0.04, 0.04, 0.04), 0.8, 1.0);
        s.sheenColor = float3(1.0, 1.0, 1.0);
        s.sheenRoughness = 0.0;
        V = dirFromSpherical(0.4226183, 0.5);
    }
    else if (caseId == 22u)
    {
        // KHR_materials_iridescence dielectric (400 nm)
        s = makeBrdfSurface(N, float3(0.8, 0.8, 0.8), float3(0.04, 0.04, 0.04), 0.2, 1.0);
        s.iridescence = 1.0;
        s.iridescenceIor = 1.3;
        s.iridescenceThickness = 400.0;
        V = dirFromSpherical(0.7660444, 0.3);
    }
    else
    {
        // KHR_materials_iridescence metal under clearcoat (650 nm)
        s = makeBrdfSurface(N, float3(0.0, 0.0, 0.0), float3(0.9, 0.8, 0.7), 0.25, 1.0);
        s.iridescence = 1.0;
        s.iridescenceIor = 1.8;
        s.iridescenceThickness = 650.0;
        s.clearcoat = 0.8;
        s.clearcoatRoughness = 0.1;
        V = dirFromSpherical(0.5735764, 1.3);
    }

    s.tangent = float3(1.0, 0.0, 0.0);
    s.bitangent = float3(0.0, 1.0, 0.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void brdfCheckMain(uint3 tid : SV_DispatchThreadID)
{
    const uint caseId = tid.x;
    if (caseId >= push.caseCount)
    {
        return;
    }

    BrdfSurface s;
    float3 V;
    setupCase(caseId, s, V);

    uint nanInfCount = 0u;
    uint invalidPdfCount = 0u;
    uint validSampleCount = 0u;
    float3 rhoSum = float3(0.0, 0.0, 0.0);
    float pdfCosSum = 0.0;
    float maxRecipErr = 0.0;
    float maxSplitErr = 0.0;
    float minSamplePdf = 1e30;

    // Stress degenerate directions (NdotV=0, NdotL=0, V=-L, horizon, u=0/1) on every case
    {
        const float3 horizonV = float3(1.0, 0.0, 0.0);
        const float3 negHorizon = float3(-1.0, 0.0, 0.0);
        const float3 below = float3(0.0, 0.0, -1.0);
        const BrdfEval e0 = evalBrdfSplit(s, horizonV, negHorizon);
        const BrdfEval e1 = evalBrdfSplit(s, V, -V);
        const BrdfEval e2 = evalBrdfSplit(s, V, below);
        const BrdfEval e3 = evalBrdfSplit(s, below, V);
        const float p0 = pdfBrdf(s, horizonV, negHorizon);
        const float p1 = pdfBrdf(s, V, -V);
        const float3 env0 = envBrdfApprox(s.f0, s.f90, 0.0, 0.0);
        const float3 env1 = envBrdfApprox(s.f0, s.f90, 1.0, 1.0);
        const BrdfSample sb0 = sampleBrdf(s, V, float3(0.0, 0.0, 0.0));
        const BrdfSample sb1 = sampleBrdf(s, V, float3(1.0, 1.0, 1.0));
        const BrdfSample sb2 = sampleBrdf(s, horizonV, float3(0.5, 0.5, 0.5));

        if (!isFiniteVec3(e0.total()) || !isFiniteVec3(e1.total()) || !isFiniteVec3(e2.total()) ||
            !isFiniteVec3(e3.total()) || !isfinite(p0) || !isfinite(p1) || !isFiniteVec3(env0) || !isFiniteVec3(env1) ||
            !isFiniteVec3(sb0.weight) || !isFiniteVec3(sb1.weight) || !isFiniteVec3(sb2.weight) ||
            !isfinite(sb0.pdf) || !isfinite(sb1.pdf) || !isfinite(sb2.pdf))
        {
            ++nanInfCount;
        }
    }

    const uint sampleCount = max(push.sampleCount, 1u);
    const bool isCoreGuideCase = (s.anisotropyStrength == 0.0 && s.clearcoat == 0.0 && brdfMax3(s.sheenColor) == 0.0 &&
                                  s.iridescence == 0.0);

    for (uint i = 0u; i < sampleCount; ++i)
    {
        const float3 u = lowDiscrepancy3(i, caseId);
        const BrdfSample smp = sampleBrdf(s, V, u);

        if (!isFiniteVec3(smp.weight) || !isFiniteVec3(smp.diffuseWeight) || !isFiniteVec3(smp.specularWeight) ||
            !isfinite(smp.pdf))
        {
            ++nanInfCount;
            continue;
        }

        if (!smp.valid)
        {
            continue;
        }

        if (smp.pdf <= 0.0 || !isfinite(smp.pdf))
        {
            ++invalidPdfCount;
            continue;
        }

        ++validSampleCount;
        minSamplePdf = min(minSamplePdf, smp.pdf);

        const float NdotL = dot(s.normal, smp.direction);
        rhoSum += smp.weight;

        // Balance-heuristic MIS verification of sampleBrdf <-> pdfBrdf:
        // E_{brdf}[NdotL / (pdfBrdf + pdfCos)] + E_{cos}[NdotL / (pdfBrdf + pdfCos)] == pi iff sample density == pdfBrdf.
        const float pdfCosFromBrdf = NdotL * kInvPi;
        pdfCosSum += NdotL / (smp.pdf + pdfCosFromBrdf);

        // Check split parity and Helmholtz reciprocity on a subsample of directions
        if ((i & 31u) == 0u)
        {
            const BrdfEval evVL = evalBrdfSplit(s, V, smp.direction);
            const float3 evLV = evalBrdf(s, smp.direction, V);
            const float3 totalVL = evVL.diffuse + evVL.specular;
            const float3 directVL = isCoreGuideCase
                                        ? evalBrdf(s.normal, s.diffuseAlbedo, s.f0, s.roughness, V, smp.direction, s.f90)
                                        : evalBrdf(s, V, smp.direction);

            if (!isFiniteVec3(totalVL) || !isFiniteVec3(evLV) || !isFiniteVec3(directVL))
            {
                ++nanInfCount;
            }
            else
            {
                const float splitDiff = brdfMax3(abs(totalVL - directVL)) / max(brdfMax3(totalVL), 1.0);
                maxSplitErr = max(maxSplitErr, splitDiff);

                // Skip strict reciprocity check when V or L is ultra-grazing (fp32 clamp at 1e-4)
                if (dot(s.normal, V) > 1e-2 && NdotL > 1e-2)
                {
                    const float recipDiff = brdfMax3(abs(totalVL - evLV)) / max(max(brdfMax3(totalVL), brdfMax3(evLV)), 1e-3);
                    maxRecipErr = max(maxRecipErr, recipDiff);
                }
            }
        }
    }

    // Companion cosine-hemisphere MIS strategy completes the exact integral of NdotL over hemisphere (= pi).
    for (uint i = 0u; i < sampleCount; ++i)
    {
        const float2 u = lowDiscrepancy3(i, caseId + 500u).xy;
        const float3 lLocal = sampleCosineHemisphereLocal(u);
        const float3 L = normalize(s.tangent * lLocal.x + s.bitangent * lLocal.y + s.normal * lLocal.z);
        const float NdotL = dot(s.normal, L);
        if (NdotL > 0.0)
        {
            const float pBrdf = pdfBrdf(s, V, L);
            if (!isfinite(pBrdf) || pBrdf < 0.0)
            {
                ++nanInfCount;
            }
            else
            {
                pdfCosSum += NdotL / (pBrdf + NdotL * kInvPi);
            }
        }
    }

    const float invN = 1.0 / float(sampleCount);
    const float3 rho = rhoSum * invN;
    const float pdfCosIntegral = pdfCosSum * invN;

    float metricA = 0.0;
    float metricB = (validSampleCount > 0u) ? minSamplePdf : 0.0;
    if (caseId <= 2u)
    {
        // Head-on f * NdotL matching docs/pbr_lighting_materials.html §7 worked table
        metricA = evalBrdf(s.normal, s.diffuseAlbedo, s.f0, s.roughness, V, s.normal, s.f90).r;
        metricB = envBrdfApprox(s.f0, s.f90, 1.0, s.roughness).r;
    }
    else if (caseId == 12u)
    {
        // Confirm zero specular on specularFactor = 0
        metricA = evalBrdfSplit(s, V, s.normal).specular.r;
        metricB = envBrdfApprox(s.f0, s.f90, dot(s.normal, V), s.roughness).r;
    }
    else if (caseId >= 19u && caseId <= 21u)
    {
        // Compare analytic charlieDirectionalAlbedo vs raw MC Charlie directional albedo
        float rawCharlie = 0.0;
        for (uint i = 0u; i < 4096u; ++i)
        {
            const float2 u = lowDiscrepancy3(i, caseId + 100u).xy;
            const float3 L = sampleCosineHemisphereLocal(u);
            const float NdotL = L.z;
            const float NdotV = dot(s.normal, V);
            const float3 H = normalize(V + L);
            const float fC = D_Charlie(s.sheenRoughness, dot(s.normal, H)) * V_Charlie(s.sheenRoughness, NdotL, NdotV);
            // Cosine hemisphere PDF = NdotL / pi => fC * NdotL / pdf = fC * pi
            rawCharlie += fC * kPi;
        }
        metricA = rawCharlie / 4096.0;
        metricB = charlieDirectionalAlbedo(dot(s.normal, V), s.sheenRoughness);
    }

    BrdfCheckCaseResult res;
    res.rhoR = rho.r;
    res.rhoG = rho.g;
    res.rhoB = rho.b;
    res.pdfCosIntegral = pdfCosIntegral;
    res.maxRecipErr = maxRecipErr;
    res.maxSplitErr = maxSplitErr;
    res.metricA = metricA;
    res.metricB = metricB;
    res.nanInfCount = nanInfCount;
    res.invalidPdfCount = invalidPdfCount;
    res.validSampleCount = validSampleCount;
    res.pad0 = 0u;

    BrdfCheckCaseResult* outPtr = (BrdfCheckCaseResult*)push.resultsBuffer;
    outPtr[caseId] = res;
}
