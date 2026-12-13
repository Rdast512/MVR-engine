#ifndef ENGINE_GI_SHARC_SLANG
#define ENGINE_GI_SHARC_SLANG

// Pure BDA bridge over NVIDIA SHaRC 1.8.3 (SharcCommon.h + HashGridCommon.h) using 64-bit BDA atomics.
// Callers may define SHARC_UPDATE=1 or SHARC_QUERY=1 before including this header.
#define RW_STRUCTURED_BUFFER(name, type) type* name
#define BUFFER_AT_OFFSET(name, offset)   name[offset]
#define HASH_GRID_ENABLE_64_BIT_ATOMICS  1
#define SHARC_MATERIAL_DEMODULATION      1
#define SHARC_SEPARATE_EMISSIVE          1
#define SHARC_ENABLE_SH_ENCODING         0
#define SHARC_ENABLE_RESPONSIVE_LIGHTING 0
#define SHARC_ENABLE_GLSL                0
#define SHARC_BLEND_ADJACENT_LEVELS      1
#ifndef SHARC_UPDATE
    #define SHARC_UPDATE 0
#endif

#include "types.slang"
#include "core/binding.slang"
#include "material/brdf.slang"
#include "SharcCommon.h"

// Mirrored in src/gi/vk_sharc.cpp (GpuSharcData, 96 B scalar layout)
struct GpuSharcData
{
    uint64_t hashEntriesAddress;
    uint64_t accumulationAddress;
    uint64_t resolvedAddress;
    uint64_t occupiedCounterAddress;

    float3 cameraPosition;
    float sceneScale;
    float3 cameraPositionPrev;
    float radianceScale;

    uint capacity;
    uint accumulationFrameNum;
    uint staleFrameNumMax;
    uint updateWidth;
    uint updateHeight;
    uint updateMaxBounces;
    float roughnessThreshold;
    float levelBias;
};

GpuSharcData sharcLoadData(uint64_t addr)
{
    return bdaPtr<GpuSharcData>(addr)[0];
}

SharcParameters sharcMakeParameters(GpuSharcData d)
{
    SharcParameters p;
    p.hashGridParameters.cameraPosition = d.cameraPosition;
    p.hashGridParameters.logarithmBase = SHARC_GRID_LOGARITHM_BASE;
    p.hashGridParameters.sceneScale = d.sceneScale;
    p.hashGridParameters.levelBias = d.levelBias;

    p.hashGridData.capacity = d.capacity;
    p.hashGridData.hashEntriesBuffer = bdaPtr<HashGridKey>(d.hashEntriesAddress);

    p.radianceScale = d.radianceScale;
    p.accumulationBuffer = bdaPtr<SharcAccumulationData>(d.accumulationAddress);
    p.resolvedBuffer = bdaPtr<SharcPackedData>(d.resolvedAddress);
    return p;
}

float3 sharcComputeMaterialDemod(float3 diffuseAlbedo, float3 specularF0, bool enabled)
{
    if (!enabled)
    {
        return float3(1.0, 1.0, 1.0);
    }
    const float3 specFAvg = specularF0 + (float3(1.0, 1.0, 1.0) - specularF0) * 0.047619;
    const float specLuma = dot(specFAvg, float3(0.2126, 0.7152, 0.0722));
    return max(diffuseAlbedo, float3(0.05, 0.05, 0.05)) + max(specularF0, float3(0.02, 0.02, 0.02)) * specLuma;
}

SharcHitData sharcMakeHitData(float3 worldPos, float3 worldGeoNormal, float3 diffuseAlbedo, float3 specularF0,
                              float3 emissiveColor, bool useMaterialDemod)
{
    SharcHitData h = (SharcHitData)0;
    h.positionWorld = worldPos;
    h.normalWorld = worldGeoNormal;
    h.materialDemodulation = sharcComputeMaterialDemod(diffuseAlbedo, specularF0, useMaterialDemod);
    h.emissive = max(emissiveColor, float3(0.0, 0.0, 0.0));
    return h;
}

// Ray-cone / voxel-footprint eligibility check (preserves sharp corners & mirror reflections)
bool sharcCanQuery(SharcParameters params, float3 hitPosWorld, float segmentLength, uint launchLobe,
                   float launchRoughness)
{
    const uint gridLevel = HashGridGetLevel(hitPosWorld, params.hashGridParameters);
    const float voxelSize = HashGridGetVoxelSize(gridLevel, params.hashGridParameters);

    // Require segment to exceed voxel diagonal so tight corners fall back to exact NEE
    if (segmentLength <= voxelSize * 1.7320508)
    {
        return false;
    }

    if (launchLobe == kBrdfLobeDiffuse)
    {
        return true;
    }

    const float r = min(launchRoughness, 0.99);
    const float alpha = r * r;
    const float alpha2 = alpha * alpha;
    const float footprint = 2.0 * segmentLength * sqrt(0.5 * alpha2 / max(1.0 - alpha2, 1e-6));
    return footprint > voxelSize;
}

#endif
