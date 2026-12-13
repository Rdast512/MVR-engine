#ifndef ENGINE_GI_NRC_SLANG
#define ENGINE_GI_NRC_SLANG

// Pure BDA bridge over NVIDIA NRC 0.16 Nrc.hlsli (zero descriptor sets).
// Callers must define NRC_QUERY=1 or NRC_UPDATE=1 (or ENABLE_NRC=1) before including this header.
#define NRC_RW_STRUCTURED_BUFFER(T) T*

#include "types.slang"
#include "core/binding.slang"
#include "raytracing/payload.slang"
#include "Nrc.hlsli"

// Mirrored in src/gi/vk_nrc.cpp (GpuNrcData, 160 B scalar layout)
struct GpuNrcData
{
    NrcConstants constants;
    uint64_t counterAddress;
    uint64_t queryPathInfoAddress;
    uint64_t trainingPathInfoAddress;
    uint64_t trainingPathVerticesAddress;
    uint64_t queryRadianceParamsAddress;
    uint64_t queryRadianceAddress;
    uint usedTrainingWidth;
    uint usedTrainingHeight;
    uint maxQueryCount;
    uint maxTrainingVertices;
};

GpuNrcData nrcLoadData(uint64_t addr)
{
    return bdaPtr<GpuNrcData>(addr)[0];
}

NrcBuffers nrcMakeBuffers(GpuNrcData d)
{
    NrcBuffers b;
    b.queryPathInfo = bdaPtr<NrcPackedQueryPathInfo>(d.queryPathInfoAddress);
    b.trainingPathInfo = bdaPtr<NrcPackedTrainingPathInfo>(d.trainingPathInfoAddress);
    b.trainingPathVertices = bdaPtr<NrcPackedPathVertex>(d.trainingPathVerticesAddress);
    b.queryRadianceParams = bdaPtr<NrcRadianceParams>(d.queryRadianceParamsAddress);
    b.countersData = bdaPtr<uint>(d.counterAddress);
    return b;
}

NrcSurfaceAttributes nrcMakeSurfaceAttributes(float3 worldPos, float3 shadingNormal, float3 viewDir,
                                              float3 diffuseAlbedo, float3 specularF0, float roughness, bool isDelta,
                                              NrcConstants constants)
{
    NrcSurfaceAttributes attr;
    attr.encodedPosition = NrcEncodePosition(worldPos, constants);
    attr.roughness = saturate(roughness);
    attr.specularF0 = saturate(specularF0);
    attr.diffuseReflectance = saturate(diffuseAlbedo);
    attr.shadingNormal = shadingNormal;
    attr.viewVector = viewDir;
    attr.isDeltaLobe = isDelta;
    return attr;
}

// M4 §4 workaround: sentinel vertex in outer bounds margin prevents direct-light leak on hasExitedScene paths
NrcSurfaceAttributes nrcMakeSentinelAttributes()
{
    NrcSurfaceAttributes attr;
    attr.encodedPosition = NrcEncodedPosition(0.0, 0.0, 0.0);
    attr.roughness = 1.0;
    attr.specularF0 = float3(0.0, 0.0, 0.0);
    attr.diffuseReflectance = float3(0.0, 0.0, 0.0);
    attr.shadingNormal = float3(0.0, 1.0, 0.0);
    attr.viewVector = float3(0.0, 1.0, 0.0);
    attr.isDeltaLobe = false;
    return attr;
}

// Appends the M4 §4 sentinel vertex before NrcUpdateOnMiss so v[last] strips its direct radiance cleanly
void nrcEmitMissSentinel(in NrcContext ctx, inout NrcPathState state, uint bounce, float3 terminalRadiance,
                         inout float3 throughput, inout float3 radiance)
{
    const uint vc = NrcGetVertexCount(state.packedData);
    if (vc > 0u && vc < ctx.constants.maxPathVertices)
    {
        const NrcSurfaceAttributes sentinel = nrcMakeSentinelAttributes();
        (void)NrcUpdateOnHit(ctx, state, sentinel, 1.0, bounce, throughput, radiance);
        radiance = terminalRadiance;
        throughput = float3(0.0, 0.0, 0.0);
    }
    NrcUpdateOnMiss(state);
}

// Stratified jittered pixel selection mapping sparse training grid onto active render resolution
uint2 nrcSelectSparsePixel(uint2 trainIdx, uint2 trainDims, uint2 renderDims, inout PtRng rng)
{
    const float2 tile = float2(renderDims) / max(float2(trainDims), float2(1.0, 1.0));
    const float2 jitter = ptNextFloat2(rng);
    const uint2 pix = uint2((float2(trainIdx) + jitter) * tile);
    return min(pix, renderDims - uint2(1u, 1u));
}

#endif
