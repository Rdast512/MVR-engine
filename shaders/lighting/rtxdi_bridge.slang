#ifndef ENGINE_LIGHTING_RTXDI_BRIDGE_SLANG
#define ENGINE_LIGHTING_RTXDI_BRIDGE_SLANG

// RTXDI application bridge (PBR plan F2): the resource macros and the RAB_* set the pinned RTXDI 3.2 DI and GI headers
// call (GI: M4 G2, G5).
// Textual, once per compile unit, before any Rtxdi/DI header; call rtxdiBridgeInit before the first RAB_* or RTXDI_*
// call. Light and BRDF math stays in lighting.lights and material.brdf: the bridge only composes them.
//
// Surfaces come from the guide sets: current or previous by frame parity, so a previous-frame surface is last frame's
// resolve output (packed surface guide + diffuse albedo, world position rebuilt from view depth and the frame's
// jittered ray basis). Lights are E2's world rows, last frame's for
// previous-frame loads; light index i is row i in both frames (RAB_TranslateLightIndex is the identity), and a load or
// unload resets history. Point and spot rows are deltas; triangle rows (spec/m7/e2_emissive_triangles.md) take a
// uniform area sample, and a BRDF ray names the triangle light it hits.
//
// Local lights are presampled (spec/m7/f1_light_presampling.md): RtxdiContext's RIS buffer holds the Power_RIS tiles
// and ReGIR's cells, each entry with its compact light (lighting.compact_lights), and the local light PDF weighs a BRDF
// candidate against the light candidates.
//
// Not built yet: the environment light. lightPresent stays 0, so its two functions are never reached

import types;
import core.binding;
import core.blue_noise;
import core.dominant_lights;
import core.frame;
import core.math;
import lighting.compact_lights;
import lighting.lights;
import lighting.triangle_lights;
import geometry.hit;
import material.brdf;
import material.pbr;
import raytracing.trace;

// before any RTXDI header. ReGIR's layout is chosen by macro (GetRegirMacro in the RTXDI sample); RtxdiContext keeps
// the SDK's static parameters, whose mode is Onion
#define RTXDI_ENABLE_PRESAMPLING 1
#define RTXDI_REGIR_MODE RTXDI_REGIR_ONION

// RTXDI's buffers live in RtxdiContext's allocations (src/render/vk_rtxdi.cpp). Neighbor offsets are always indexed
// through neighborOffsetMask, so a plain BDA pointer serves
#define RTXDI_LIGHT_RESERVOIR_BUFFER gRtxdiBridge.reservoirs
#define RTXDI_GI_RESERVOIR_BUFFER gRtxdiBridge.giReservoirs
#define RTXDI_NEIGHBOR_OFFSETS_BUFFER bdaPtr<float2>(gRtxdiBridge.neighborOffsets)
#define RTXDI_DI_NEIGHBOR_OFFSETS_BUFFER bdaPtr<float2>(gRtxdiBridge.diNeighborOffsets)
#define RTXDI_RIS_BUFFER gRtxdiBridge.risBuffer

// RTXDI's HLSL converts uint to bool implicitly (E30081): units that include this file compile with
// RTXDI_SLANG_FLAGS (CMakeLists.txt). #pragma warning cannot scope it, Slang 2026.20 ignores it once a unit imports
#include "lighting/rtxdi_constants.slang"
#include "Rtxdi/RtxdiParameters.h"
#include "Rtxdi/Utils/Math.hlsli"
#include "Rtxdi/Utils/RandomSamplerState.hlsli"

// RTXDI's ReGIR functions take ReGIR_Parameters by value and index the onion's layers and rings dynamically. Loaded
// through BDA, the whole 1.3 KB struct is converted to its logical layout and every thread keeps it in local memory:
// 1.4 ms ReGIR build and 1.2 ms initial sampling at 5,990 local lights (RTX 5070). The view takes its place in RTXDI's
// signatures and reads each field through the pointer, as the RTXDI sample's constant buffer does
struct RegirOnionLayersView
{
    GpuRtxdiConstants* constants;
    __subscript(int index)->ReGIR_OnionLayerGroup { get { return constants->regir.onionParams.layers[index]; } }
    __subscript(uint index)->ReGIR_OnionLayerGroup { get { return constants->regir.onionParams.layers[index]; } }
};

struct RegirOnionRingsView
{
    GpuRtxdiConstants* constants;
    __subscript(int index)->ReGIR_OnionRing { get { return constants->regir.onionParams.rings[index]; } }
    __subscript(uint index)->ReGIR_OnionRing { get { return constants->regir.onionParams.rings[index]; } }
};

struct RegirOnionView
{
    GpuRtxdiConstants* constants;
    property layers : RegirOnionLayersView { get { return RegirOnionLayersView(constants); } }
    property rings : RegirOnionRingsView { get { return RegirOnionRingsView(constants); } }
    property numLayerGroups : uint { get { return constants->regir.onionParams.numLayerGroups; } }
    property cubicRootFactor : float { get { return constants->regir.onionParams.cubicRootFactor; } }
    property linearFactor : float { get { return constants->regir.onionParams.linearFactor; } }
};

struct RegirParametersView
{
    GpuRtxdiConstants* constants;
    property commonParams : ReGIR_CommonParameters { get { return constants->regir.commonParams; } }
    property gridParams : ReGIR_GridParameters { get { return constants->regir.gridParams; } }
    property onionParams : RegirOnionView { get { return RegirOnionView(constants); } }
};

// every RTXDI header after this point; ReGIRParameters.h, already included, keeps the real struct for the constants
#define ReGIR_Parameters RegirParametersView
#include "Rtxdi/ReGIR/ReGIRSampling.hlsli"

// RTXDI reads its buffers as structured buffers under robust buffer access, where out-of-range reads return zeros.
// 3.1's fused pass relied on it: it loaded the reservoir of an off-screen back-projected pixel and light 0 of an empty
// result, also with no lights, and through BDA those reads faulted. 3.2 dropped that pass and guards the empty result,
// but the library still assumes robust buffers, so the reservoir accessors (CheckedBuffer) and RAB_LoadLightInfo check
// their bounds: zeros out of range, stores dropped

// Specialized false on spot-free scenes (e.g. Sponza, Bistro) to strip 2x Cos + cone ALU from local RIS loops
[vk::constant_id(21)] const bool kHasSpotLightsSpec = true;
// M9.3 / M9F.1 specialized false outside passes with dominant fixtures active (0 overhead on 1.0 presets)
[vk::constant_id(24)] const bool kGameDominantLightsSpec = false;
// M9F.2 specialized false when game.lightSampling != NeeAt (0 overhead on 1.0 presets and ReGIR/Power_RIS)
[vk::constant_id(29)] const bool kGameNeeAtSpec = false;
// M9F Phase D C3: 0 = Full, 1 = FixtureProxy (skip per-triangle CDF search on distant fixtures > 8m), 2 = CullFaint
[vk::constant_id(32)] const uint kGameEmissiveTailModeSpec = 0u;

// uniform per dispatch; filled by rtxdiBridgeInit
struct RtxdiBridgeState
{
    GpuGuideSet current;
    GpuGuideSet previous;
    uint2 renderSize;
    float3 cameraPos;
    float3 rayOrigin;
    float3 rayDx;
    float3 rayDy;
    float3 prevCameraPos;
    float3 prevRayOrigin;
    float3 prevRayDx;
    float3 prevRayDy;
    RayScene rays;
    uint64_t prevTlas;
    uint64_t worldLights;
    uint64_t prevWorldLights;
    uint lightCount;
    CheckedBuffer<RTXDI_PackedDIReservoir> reservoirs;
    CheckedBuffer<RTXDI_PackedGIReservoir> giReservoirs;
    uint64_t neighborOffsets;
    uint64_t diNeighborOffsets;
    uint localLightCount;
    TriangleLightTable triangleLights;
    ReSTIRDI_LocalLightSamplingMode localLightSamplingMode;
    CheckedBuffer<uint2> risBuffer;
    // one 32-byte compact light pair per RIS entry (single bounds check per load)
    CheckedBuffer<CompactLightRow> risLightData;
    // resource heap; kNoneIndex while there is no local light
    uint lightPdf;
    uint lightPdfSide;
    // R16F DLSS-RR specular hit distance; kNoneIndex when neither DLSS-RR nor its debug view reads it
    uint specularHitDistanceStorage;
    // M9.1 sampled 64x4096 STBN atlas
    uint stbnTexture;
    // GpuRtxdiConstants, for regirParameters
    uint64_t rtxdiConstants;
    // M9F.1 / M9F.2 frame root + dominant fixture state (DCE'd when !kGameDominantLightsSpec && !kGameNeeAtSpec)
    GpuFrameRoot frameRoot;
    uint dominantLightCount;
    uint activeDominantCount;
    // M9F.2 wave-uniform total local light power from lightPdf top mip (DCE'd when !kGameNeeAtSpec)
    float totalLocalPower;
    // M9F SO-1 / SO-10: per-surface dominant-fixture cache (DCE'd when !kGameDominantLightsSpec)
    float3 cachedDomPos;
    uint4 cachedDomLights;
    bool hasCachedDomLights;
    // M9.3 ReGIR cell-aware BRDF MIS state (C-F1-4): -1 = unset, -2 = Power_RIS fallback, -3 = Uniform fallback, >= 0 = exact ReGIR cell
    uint gameFlags;
    int activeRegirCell;
    float3 brdfSurfacePos;
    // offset origin stashed by RAB_SurfaceImportanceSampleBrdf for RAB_TraceRayForLocalLight (m8 I14 F24, C-I14-1)
    float3 brdfRayOrigin;
    // hoisted per-surface BRDF invariants used only inside single-surface RIS loops (0 VGPR cost on RAB_Surface)
    BrdfView risBrdf;
};

static RtxdiBridgeState gRtxdiBridge;

// coherentRng's seed: RTXDI shares one RIS tile and ReGIR jitter per 16x16 screen tile, so the tile's luck lights or
// darkens the whole tile at once; kDiFlagPerPixelLightTiles gives each pixel its own (m8 I16 §7.9)
RTXDI_RandomSamplerState initCoherentRandomSampler(GpuRtxdiConstants constants, uint2 pixel, uint frameIndex,
                                                   uint seed)
{
    const bool isPerPixel = (constants.diFlags & kDiFlagPerPixelLightTiles) != 0;
    return RTXDI_InitRandomSampler(isPerPixel ? pixel : pixel / RTXDI_TILE_SIZE_IN_PIXELS, frameIndex, seed);
}

void rtxdiBridgeInit(GpuFrameRoot root)
{
    const GpuTargets targets = loadTargets(root);
    GpuCameraData* camera = bdaPtr<GpuCameraData>(root.camera);
    GpuRtxdiConstants* constants = bdaPtr<GpuRtxdiConstants>(root.rtxdiConstants);
    gRtxdiBridge.current = targets.current;
    gRtxdiBridge.previous = targets.previous;
    gRtxdiBridge.renderSize = targets.renderSize;
    gRtxdiBridge.cameraPos = camera[0].cameraPos;
    gRtxdiBridge.rayOrigin = camera[0].rayOrigin;
    gRtxdiBridge.rayDx = camera[0].rayDx;
    gRtxdiBridge.rayDy = camera[0].rayDy;
    gRtxdiBridge.prevCameraPos = camera[0].prevCameraPos;
    gRtxdiBridge.prevRayOrigin = camera[0].prevRayOrigin;
    gRtxdiBridge.prevRayDx = camera[0].prevRayDx;
    gRtxdiBridge.prevRayDy = camera[0].prevRayDy;
    gRtxdiBridge.rays = loadRayScene(root);
    gRtxdiBridge.prevTlas = root.prevTlas;
    gRtxdiBridge.worldLights = root.worldLights;
    gRtxdiBridge.prevWorldLights = root.prevWorldLights;
    gRtxdiBridge.lightCount = root.lightCount;
    gRtxdiBridge.reservoirs.address = constants[0].reservoirs;
    gRtxdiBridge.reservoirs.count = constants[0].reservoirCount;
    gRtxdiBridge.giReservoirs.address = constants[0].giReservoirs;
    gRtxdiBridge.giReservoirs.count = constants[0].giReservoirCount;
    gRtxdiBridge.neighborOffsets = constants[0].neighborOffsets;
    gRtxdiBridge.diNeighborOffsets = constants[0].diNeighborOffsets;
    gRtxdiBridge.localLightCount = constants[0].lightBuffer.localLightBufferRegion.numLights;
    gRtxdiBridge.triangleLights = loadTriangleLightTable(root);
    gRtxdiBridge.localLightSamplingMode = constants[0].initialSampling.localLightSamplingMode;
    gRtxdiBridge.risBuffer.address = constants[0].risBuffer;
    gRtxdiBridge.risBuffer.count = constants[0].risEntryCount;
    gRtxdiBridge.risLightData.address = constants[0].risLightData;
    gRtxdiBridge.risLightData.count = constants[0].risEntryCount;
    gRtxdiBridge.lightPdf = constants[0].lightPdf;
    gRtxdiBridge.lightPdfSide = constants[0].lightPdfSize.x;
    gRtxdiBridge.specularHitDistanceStorage = targets.specularHitDistanceStorage;
    gRtxdiBridge.stbnTexture = targets.stbnTexture;
    gRtxdiBridge.rtxdiConstants = root.rtxdiConstants;
    if (kGameDominantLightsSpec || kGameNeeAtSpec)
    {
        gRtxdiBridge.frameRoot = root;
    }
    if (kGameDominantLightsSpec)
    {
        gRtxdiBridge.dominantLightCount =
            (root.dominantLightGrid != 0 && root.lightFixtures != 0) ? min(gameDominantLightCount(root), 4u) : 0u;
        gRtxdiBridge.activeDominantCount = gRtxdiBridge.dominantLightCount;
    }
    else
    {
        gRtxdiBridge.dominantLightCount = 0u;
        gRtxdiBridge.activeDominantCount = 0u;
    }
    if (kGameNeeAtSpec && gRtxdiBridge.lightPdf != kNoneIndex && gRtxdiBridge.lightPdfSide > 0u)
    {
        const Texture2D pdf = lightPdfTexture();
        const uint side = gRtxdiBridge.lightPdfSide;
        gRtxdiBridge.totalLocalPower = pdf.Load(int3(0, 0, firstbithigh(side))).r * float(side * side);
    }
    else
    {
        gRtxdiBridge.totalLocalPower = 0.0;
    }
    gRtxdiBridge.cachedDomPos = float3(0.0, 0.0, 0.0);
    gRtxdiBridge.cachedDomLights = uint4(kNoneIndex, kNoneIndex, kNoneIndex, kNoneIndex);
    gRtxdiBridge.hasCachedDomLights = false;
    gRtxdiBridge.gameFlags = root.gameFlags;
    gRtxdiBridge.activeRegirCell = -1;
    gRtxdiBridge.brdfSurfacePos = float3(0.0, 0.0, 0.0);
    gRtxdiBridge.brdfRayOrigin = float3(0.0, 0.0, 0.0);
}

// M9F.1 / SO-1 / SO-10: cached per-surface world-space dominant-fixture lookup (refills only on position mismatch)
uint4 getDominantLightsForSurface(float3 worldPos)
{
    if (!gRtxdiBridge.hasCachedDomLights || any(worldPos != gRtxdiBridge.cachedDomPos))
    {
        gRtxdiBridge.cachedDomPos = worldPos;
        gRtxdiBridge.cachedDomLights = loadDominantLightsForWorldPos(gRtxdiBridge.frameRoot, worldPos);
        gRtxdiBridge.hasCachedDomLights = true;
    }
    return gRtxdiBridge.cachedDomLights;
}

// M9F Phase D C3: distant multi-triangle fixtures (> 8m) skip per-triangle CDF binary search
bool isNeeAtProxyFixture(GpuLightFixture fix, float3 surfacePos)
{
    const float3 toFix = fix.boundingSphere.xyz - surfacePos;
    return kGameEmissiveTailModeSpec != 0u && fix.lightCount > 4u && dot(toFix, toFix) > 64.0;
}

// Shared NEE-AT guided fixture PDF helper used by sampleLocalLightsNeeAt (Guided & Explore) and RAB_EvaluateLocalLightSourcePdf
float evalNeeAtGuidedFixturePdf(GpuLightFixture fix, float3 surfacePos, float slotProb, float triPower)
{
    if (!(slotProb > 0.0))
    {
        return 0.0;
    }
    if (isNeeAtProxyFixture(fix, surfacePos))
    {
        return fix.lightCount > 0u ? (slotProb / float(fix.lightCount)) : 0.0;
    }
    return fix.totalFlux > 0.0 ? (slotProb * (triPower / fix.totalFlux)) : 0.0;
}

// M9F.2 atomic visibility feedback for winning tail samples (1/16 subsampled so uint16 counters never overflow)
void recordNeeAtFeedback(GpuFrameRoot root, float3 worldPos, uint2 pixel, uint frameIndex, uint lightIndex,
                         bool isVisible, float radLum)
{
    if (!kGameNeeAtSpec || root.neeAtCells == 0 || root.neeAtFeedback == 0 || root.neeAtVisCounters == 0)
    {
        return;
    }
    if (((pixel.x & 3u) != (frameIndex & 3u)) || ((pixel.y & 3u) != ((frameIndex >> 2u) & 3u)))
    {
        return;
    }
    const uint cellIdx = dominantCascadeCellForWorldPos(root, worldPos);
    if (cellIdx == kNoneIndex)
    {
        return;
    }
    const uint fixId = loadLightFixtureId(root, lightIndex);
    if (fixId == kNoneIndex || fixId >= root.lightFixtureCount)
    {
        return;
    }
    const GpuNeeAtCell cell = bdaPtr<GpuNeeAtCell>(root.neeAtCells)[cellIdx];
    for (uint s = 0u; s < kNeeAtSlotsPerCell; ++s)
    {
        if (cell.fixtureIds[s] == fixId)
        {
            const uint delta = isVisible ? 0x00010001u : 0x00010000u;
            uint ignored;
            InterlockedAdd(bdaPtr<uint>(root.neeAtVisCounters)[cellIdx * kNeeAtSlotsPerCell + s], delta, ignored);
            return;
        }
    }
    if (isVisible && radLum > 0.0 && fixId < 65536u)
    {
        const uint lumHalf = f32tof16(clamp(radLum, 1e-4, 65504.0));
        const uint packed = (lumHalf << 16u) | (fixId & 0xFFFFu);
        const uint bucket = ((fixId * 2654435761u) >> 29u) & (kNeeAtFeedbackBuckets - 1u);
        uint ignored;
        InterlockedMax(bdaPtr<uint>(root.neeAtFeedback)[cellIdx * kNeeAtFeedbackBuckets + bucket], packed, ignored);
    }
}

// ReGIR's parameters for RTXDI's sampling functions, read in place
RegirParametersView regirParameters()
{
    return RegirParametersView(bdaPtr<GpuRtxdiConstants>(gRtxdiBridge.rtxdiConstants));
}

// the local light PDF; only while there is a local light (lightPdf is a heap index then)
Texture2D lightPdfTexture()
{
    return tex2D(gRtxdiBridge.lightPdf);
}

GpuRtxdiConstants loadRtxdiConstants(GpuFrameRoot root)
{
    return bdaPtr<GpuRtxdiConstants>(root.rtxdiConstants)[0];
}

//
// surface: one guide-set pixel
//

struct RAB_Surface
{
    float3 position;
    float viewDepth; // 0: no surface
    float3 normal;   // shading
    float roughness;
    float3 geoNormal;
    float3 viewDir; // unit, toward the camera of the surface's frame
    float3 diffuseAlbedo;
    float3 specularF0;
    bool isLit; // unlit (KHR_materials_unlit) surfaces take no light
};

#ifndef ENGINE_HOIST_RIS_BRDF
#define ENGINE_HOIST_RIS_BRDF false
#endif

// Call immediately before RTXDI_SampleLightsForSurface in single-surface RIS passes to hoist view/GGX/Fresnel
// invariants and dominant-light lookup across 8-32 candidates without adding VGPRs to RAB_Surface
void beginRisBrdf(RAB_Surface surface)
{
    gRtxdiBridge.activeRegirCell = -1;
    gRtxdiBridge.brdfSurfacePos = surface.position;
    if (ENGINE_HOIST_RIS_BRDF)
    {
        gRtxdiBridge.risBrdf = prepareBrdfView(surface.normal, surface.diffuseAlbedo, surface.specularF0,
                                               surface.roughness, surface.viewDir);
    }
    if (kGameDominantLightsSpec && gRtxdiBridge.activeDominantCount > 0u)
    {
        getDominantLightsForSurface(surface.position);
    }
}

// Mirror RTXDI_CalculateReGIRCellIndex jitter draws on a local copy of coherentRng so Spot-only cells,
// numLocalLightSamples == 0, and out-of-bounds fallbacks are captured accurately before RTXDI_SampleLightsForSurface.
void captureRegirActiveCell(GpuRtxdiConstants constants, RTXDI_RandomSamplerState coherentRng, RAB_Surface surface,
                            uint localLightSamplingMode, uint numLocalLightSamples)
{
    gRtxdiBridge.activeRegirCell = -1;
    if ((gRtxdiBridge.gameFlags & kGameFlagRegirBiasFix) == 0 ||
        localLightSamplingMode != ReSTIRDI_LocalLightSamplingMode_REGIR_RIS ||
        constants.lightBuffer.localLightBufferRegion.numLights == 0u)
    {
        return;
    }
    int cellIndex = -1;
    if (numLocalLightSamples == 0u)
    {
        cellIndex = RTXDI_ReGIR_WorldPosToCellIndex(regirParameters(), RAB_GetSurfaceWorldPos(surface));
    }
    else
    {
        RTXDI_RandomSamplerState cellRng = coherentRng;
        float3 cellJitter = float3(
            RTXDI_GetNextRandom(cellRng),
            RTXDI_GetNextRandom(cellRng),
            RTXDI_GetNextRandom(cellRng));
        cellJitter -= 0.5;
        float3 samplingPos = RAB_GetSurfaceWorldPos(surface);
        samplingPos += cellJitter * RTXDI_ReGIR_GetJitterScale(regirParameters(), samplingPos);
        cellIndex = RTXDI_ReGIR_WorldPosToCellIndex(regirParameters(), samplingPos);
    }
    if (cellIndex >= 0)
    {
        gRtxdiBridge.activeRegirCell = cellIndex;
    }
    else if (constants.regir.commonParams.localLightSamplingFallbackMode ==
             ReSTIRDI_LocalLightSamplingMode_POWER_RIS)
    {
        gRtxdiBridge.activeRegirCell = -2;
    }
    else
    {
        gRtxdiBridge.activeRegirCell = -3;
    }
}

struct RAB_Material
{
    float3 diffuseAlbedo;
    float3 specularF0;
    float roughness;
};

RAB_Surface RAB_EmptySurface()
{
    RAB_Surface surface = {};
    return surface;
}

RAB_Surface RAB_GetGBufferSurface(int2 pixel, bool previousFrame)
{
    RAB_Surface surface = RAB_EmptySurface();
    if (any(pixel < 0) || any(pixel >= int2(gRtxdiBridge.renderSize)))
    {
        return surface;
    }
    const GpuGuideSet set = previousFrame ? gRtxdiBridge.previous : gRtxdiBridge.current;
    const int3 texel = int3(pixel, 0);
    const uint4 packed = uint4Tex2D(set.sampled[kGuideSurface]).Load(texel);
    const float viewDepth = asfloat(packed.x);
    if (viewDepth <= 0.0)
    {
        return surface;
    }
    const float3 diffuseAlbedo = tex2D(set.sampled[kGuideDiffuseAlbedo]).Load(texel).rgb;
    const float3 cameraPos = previousFrame ? gRtxdiBridge.prevCameraPos : gRtxdiBridge.cameraPos;
    const float3 rayOrigin = previousFrame ? gRtxdiBridge.prevRayOrigin : gRtxdiBridge.rayOrigin;
    const float3 rayDx = previousFrame ? gRtxdiBridge.prevRayDx : gRtxdiBridge.rayDx;
    const float3 rayDy = previousFrame ? gRtxdiBridge.prevRayDy : gRtxdiBridge.rayDy;
    const float3 rayDirScaled = rayOrigin + float(pixel.x) * rayDx + float(pixel.y) * rayDy;

    surface.position = cameraPos + rayDirScaled * viewDepth;
    surface.viewDepth = viewDepth;
    surface.normal = unpackOct16(packed.y);
    surface.geoNormal = unpackOct16(packed.z);
    unpackSurfaceMaterial(packed.w, surface.specularF0, surface.roughness, surface.isLit);
    surface.viewDir = normalize(-rayDirScaled);
    surface.diffuseAlbedo = diffuseAlbedo;
    return surface;
}

// a ray hit (M4 G2): the decoded surface and its sampled material, seen from the ray. viewDepth holds the hit
// distance, only so the surface tests valid; no RTXDI temporal or spatial function receives a hit surface
RAB_Surface rayHitSurface(DecodedHit decoded, SampledMaterial material, float3 rayDirection, float hitDistance)
{
    const BrdfInputs brdf = fromMaterial(material);
    RAB_Surface surface;
    surface.position = decoded.surface.position;
    surface.viewDepth = hitDistance;
    surface.normal = material.n;
    surface.roughness = material.roughness;
    surface.geoNormal = decoded.surface.geoNormal;
    surface.viewDir = -rayDirection;
    surface.diffuseAlbedo = brdf.cDiff;
    // unlit: as the resolve, the weight takes the specular lobe and all light away
    surface.specularF0 = brdf.f0 * material.specularWeight;
    surface.isLit = material.specularWeight > 0.0;
    return surface;
}

bool RAB_IsSurfaceValid(RAB_Surface surface)
{
    return surface.viewDepth > 0.0;
}

float3 RAB_GetSurfaceWorldPos(RAB_Surface surface)
{
    return surface.position;
}

float3 RAB_GetSurfaceNormal(RAB_Surface surface)
{
    return surface.normal;
}

// view depth of the surface's own frame, the unit of motion.z
float RAB_GetSurfaceLinearDepth(RAB_Surface surface)
{
    return surface.viewDepth;
}

RAB_Material RAB_GetMaterial(RAB_Surface surface)
{
    RAB_Material material;
    material.diffuseAlbedo = surface.diffuseAlbedo;
    material.specularF0 = surface.specularF0;
    material.roughness = surface.roughness;
    return material;
}

// thresholds of the RTXDI sample application's bridge
static const float kMaterialRoughnessThreshold = 0.5;
static const float kMaterialReflectivityThreshold = 0.25;
static const float kMaterialAlbedoThreshold = 0.25;

bool RAB_AreMaterialsSimilar(RAB_Material a, RAB_Material b)
{
    if (!RTXDI_CompareRelativeDifference(a.roughness, b.roughness, kMaterialRoughnessThreshold))
    {
        return false;
    }
    if (abs(luminance(a.specularF0) - luminance(b.specularF0)) > kMaterialReflectivityThreshold)
    {
        return false;
    }
    return abs(luminance(a.diffuseAlbedo) - luminance(b.diffuseAlbedo)) <= kMaterialAlbedoThreshold;
}

int2 RAB_ClampSamplePositionIntoView(int2 pixel, bool previousFrame)
{
    return clamp(pixel, int2(0, 0), int2(gRtxdiBridge.renderSize) - 1);
}

//
// BRDF
//

float RAB_SurfaceEvaluateBrdfPdf(RAB_Surface surface, float3 direction)
{
    return pdfBrdf(surface.normal, surface.diffuseAlbedo, surface.specularF0, surface.roughness, surface.viewDir,
                   direction);
}

// raster surfaces carry no traced triangle, so safeSpawnPoint does not apply: offset strictly along the viewer-facing
// geometric normal with grazing-angle compensation for viewDepth / oct16 quantization (m8 I14 F24)
float3 rasterRayOrigin(RAB_Surface surface)
{
    return offsetRasterRayOrigin(surface.position, surface.viewDepth, surface.geoNormal, surface.viewDir);
}

bool RAB_SurfaceImportanceSampleBrdf(RAB_Surface surface, inout RTXDI_RandomSamplerState rng, out float3 direction)
{
    // M8.1 BUG-C3: unlit surfaces reflect no light and must not trace BRDF candidate rays
    if (!surface.isLit)
    {
        direction = float3(0.0, 0.0, 0.0);
        return false;
    }
    const float3 u = float3(RTXDI_GetNextRandom(rng), RTXDI_GetNextRandom(rng), RTXDI_GetNextRandom(rng));
    const BrdfSample brdf =
        sampleBrdf(surface.normal, surface.diffuseAlbedo, surface.specularF0, surface.roughness, surface.viewDir, u);
    direction = brdf.l;
    if (brdf.pdf <= 0.0 || dot(surface.geoNormal, brdf.l) <= 0.0)
    {
        return false;
    }
    // RTXDI_SampleBrdf passes raw surface position into RAB_TraceRayForLocalLight immediately after this call (C-I14-1)
    gRtxdiBridge.brdfSurfacePos = surface.position;
    gRtxdiBridge.brdfRayOrigin = rasterRayOrigin(surface);
    return true;
}

//
// lights: E2's world rows; point, spot and directional through evalLight, triangles through lighting.triangle_lights
//

struct RAB_LightInfo
{
    GpuLight light;
    // M9.3 world light index travels with the loaded light (fixes SpatialResampling.hlsli:301-304 bias-correction loop
    // where selectedLight is resampled after loop 1 loaded other neighbors)
    uint lightIndex;
};

// a light at the surface it was sampled for; RTXDI always scores a sample against that same surface
struct RAB_LightSample
{
    float3 l;        // unit, toward the light
    float distance;  // visibility tMax; kInfiniteDistance for directional
    // incident, before NdotL; an area sample's is radiance * invSolidAnglePdf, so the shading and the target function
    // weigh it as the RTXDI sample's bridge does
    float3 radiance;
    float3 position; // world position for local lights; unused when distance >= kInfiniteDistance
    float invSolidAnglePdf; // area samples (cos * area / d^2); 0 for deltas and zero-radiance area samples
    uint lightIndex;        // M9.3 world light index for dominant-light target-PDF exclusion (DCE'd when !kGameDominantLightsSpec)
};

// bounded endpoint margin for area targets (triangle lights and GI X2, m8 I14 F24): avoids close-range overshoot
// and far-range cm-scale gaps compared to fractional distance shortening
static const float kMinEndOffset = 5.0e-4;
static const float kMaxEndOffset = 2.0e-3;

RAB_LightInfo RAB_EmptyLightInfo()
{
    RAB_LightInfo info = {};
    info.lightIndex = kNoneIndex;
    return info;
}

RAB_LightSample RAB_EmptyLightSample()
{
    RAB_LightSample sample = {};
    sample.lightIndex = kNoneIndex;
    return sample;
}

// directional evaluation (strictly LightType.Directional); jittered over solar cone when tanAngularRadius > 0
RAB_LightSample sampleDirectionalLight(RAB_LightInfo info, float2 uv = float2(0.5, 0.5))
{
    RAB_LightSample sample = RAB_EmptyLightSample();
    const float3 towardSun = -info.light.direction;
    sample.l = info.light.tanAngularRadius > 0.0
                   ? sampleSunDirection(towardSun, info.light.tanAngularRadius, uv)
                   : towardSun;
    sample.distance = kInfiniteDistance;
    sample.radiance = info.light.color * info.light.intensity;
    return sample;
}

// previousFrame: last frame's row, or this frame's after a history reset. Out of range: the empty light, which shades
// to 0 (see CheckedBuffer)
RAB_LightInfo RAB_LoadLightInfo(uint index, bool previousFrame)
{
    if (index >= gRtxdiBridge.lightCount)
    {
        return RAB_EmptyLightInfo();
    }
    const uint64_t rows =
        previousFrame && gRtxdiBridge.prevWorldLights != 0 ? gRtxdiBridge.prevWorldLights : gRtxdiBridge.worldLights;
    RAB_LightInfo info;
    info.light = bdaPtr<GpuLight>(rows)[index];
    info.lightIndex = index;
    return info;
}

// a presampled RIS entry's light (lighting.compact_lights); single 32-byte bounds-checked row load
RAB_LightInfo RAB_LoadCompactLightInfo(uint linearIndex)
{
    const CompactLightRow row = gRtxdiBridge.risLightData[linearIndex];
    RAB_LightInfo info;
    info.light = unpackCompactLight(row.first, row.second);
    info.lightIndex = kGameDominantLightsSpec ? (gRtxdiBridge.risBuffer[linearIndex].x & 0x7fffffffu) : kNoneIndex;
    return info;
}

// false: the light keeps no compact form (spot), RTXDI loads its world row instead
bool RAB_StoreCompactLightInfo(uint linearIndex, RAB_LightInfo info)
{
    CompactLightRow row;
    if (!packCompactLight(info.light, row.first, row.second))
    {
        return false;
    }
    gRtxdiBridge.risLightData[linearIndex] = row;
    return true;
}

// ReGIR's cell weight of a light for every surface in the sphere; infinite lights take no part in it
float RAB_GetLightTargetPdfForVolume(RAB_LightInfo info, float3 volumeCenter, float volumeRadius)
{
    if (info.light.type == LightType.Triangle)
    {
        return triangleLightWeightForVolume(asTriangleLight(info.light), volumeCenter, volumeRadius);
    }
    if (info.light.type == LightType.Directional)
    {
        return 0.0;
    }
    return punctualLightWeightForVolume(info.light, volumeCenter, volumeRadius);
}

// light rows keep their index across frames until a load or unload, which resets history
int RAB_TranslateLightIndex(uint lightIndex, bool currentToPrevious)
{
    return int(lightIndex);
}

// triangles: the uniform area sample uv maps to; punctual lights are deltas, uv is unused
RAB_LightSample RAB_SamplePolymorphicLight(RAB_LightInfo info, RAB_Surface surface, float2 uv)
{
    RAB_LightSample sample;
    sample.lightIndex = kGameDominantLightsSpec ? info.lightIndex : kNoneIndex;
    if (info.light.type == LightType.Triangle)
    {
        const TriangleLightSample area = sampleTriangleLight(asTriangleLight(info.light), surface.position, uv);
        sample.l = area.l;
        sample.distance = area.distance;
        sample.radiance = area.radiance * area.invSolidAnglePdf;
        sample.position = area.position;
        sample.invSolidAnglePdf = area.invSolidAnglePdf;
        return sample;
    }
    if (info.light.type == LightType.Directional)
    {
        sample = sampleDirectionalLight(info, uv);
        sample.lightIndex = kNoneIndex;
        return sample;
    }
    const LightSample evaluated = evalLocalLight(info.light, surface.position, kHasSpotLightsSpec);
    sample.l = evaluated.l;
    sample.distance = evaluated.distance;
    sample.radiance = evaluated.radiance;
    sample.position = info.light.position;
    sample.invSolidAnglePdf = 0.0;
    return sample;
}

// no BRDF ray can hit a delta light, so RTXDI skips light/BRDF MIS for these; an area sample without light has no
// solid-angle pdf to blend
bool RAB_IsAnalyticLightSample(RAB_LightSample sample)
{
    return sample.invSolidAnglePdf <= 0.0;
}

float RAB_LightSampleSolidAnglePdf(RAB_LightSample sample)
{
    return sample.invSolidAnglePdf > 0.0 ? (1.0 / sample.invSolidAnglePdf) : 0.0;
}

void RAB_GetLightDirDistance(RAB_Surface surface, RAB_LightSample sample, out float3 direction, out float distance)
{
    direction = sample.l;
    distance = sample.distance;
}

// selection pdf of a local light hit by a BRDF ray, the light candidates' MIS weight against it. Presampled modes: its
// power over the total, as the RTXDI sample (the PDF texel over the top mip's mean times the texel count). Uniform:
// 1 / count, which the sample would take from the PDF too, biasing the MIS weights of a uniform light candidate.
// M9.3 C-F1-4: with kGameFlagRegirBiasFix under ReGIR_RIS, evaluates the exact active ReGIR cell's selection PDF
// (targetPdf(light, cell) / meanCellWeightSum) so BRDF/light MIS stays active and unbiased on nearby sconces.
float RAB_EvaluateLocalLightSourcePdf(uint lightIndex)
{
    if (lightIndex >= gRtxdiBridge.localLightCount)
    {
        return 0.0;
    }
    if (gRtxdiBridge.localLightSamplingMode == ReSTIRDI_LocalLightSamplingMode_UNIFORM)
    {
        return 1.0 / float(gRtxdiBridge.localLightCount);
    }
    if ((gRtxdiBridge.gameFlags & kGameFlagRegirBiasFix) != 0 &&
        gRtxdiBridge.localLightSamplingMode == ReSTIRDI_LocalLightSamplingMode_REGIR_RIS)
    {
        GpuRtxdiConstants* constants = bdaPtr<GpuRtxdiConstants>(gRtxdiBridge.rtxdiConstants);
        int cellIndex = gRtxdiBridge.activeRegirCell;
        if (cellIndex == -1)
        {
            cellIndex = RTXDI_ReGIR_WorldPosToCellIndex(regirParameters(), gRtxdiBridge.brdfSurfacePos);
            if (cellIndex < 0 &&
                constants->regir.commonParams.localLightSamplingFallbackMode ==
                    ReSTIRDI_LocalLightSamplingMode_POWER_RIS)
            {
                cellIndex = -2;
            }
        }
        if (cellIndex >= 0 && uint(cellIndex) < constants->regirCellCount && constants->regirCellWeightSums != 0)
        {
            float3 cellCenter;
            float cellRadius;
            if (RTXDI_ReGIR_CellIndexToWorldPos(regirParameters(), cellIndex, cellCenter, cellRadius))
            {
                cellRadius *= (constants->regir.commonParams.samplingJitter + 1.0);
                const uint partialsPerCell = max(constants->regir.commonParams.lightsPerCell / 256u, 1u);
                float* cellPartials = bdaPtr<float>(constants->regirCellWeightSums);
                float cellSum = 0.0;
                for (uint p = 0u; p < partialsPerCell; ++p)
                {
                    cellSum += cellPartials[uint(cellIndex) * partialsPerCell + p];
                }
                const float meanWeightSum = cellSum / max(float(constants->regir.commonParams.lightsPerCell), 1.0);
                if (meanWeightSum > 0.0)
                {
                    const RAB_LightInfo light = RAB_LoadLightInfo(lightIndex, false);
                    return RAB_GetLightTargetPdfForVolume(light, cellCenter, cellRadius) / meanWeightSum;
                }
                return 0.0;
            }
        }
        else if (cellIndex != -2 &&
                 constants->regir.commonParams.localLightSamplingFallbackMode ==
                     ReSTIRDI_LocalLightSamplingMode_UNIFORM)
        {
            return 1.0 / float(gRtxdiBridge.localLightCount);
        }
    }
    const Texture2D pdf = lightPdfTexture();
    const float power = pdf.Load(int3(RTXDI_LinearIndexToZCurve(lightIndex), 0)).r;
    const uint side = gRtxdiBridge.lightPdfSide;
    const float totalPower =
        (kGameNeeAtSpec && gRtxdiBridge.totalLocalPower > 0.0)
            ? gRtxdiBridge.totalLocalPower
            : (pdf.Load(int3(0, 0, firstbithigh(side))).r * float(side * side));
    const float pPower = totalPower > 0.0 ? power / totalPower : 0.0;
    // M9F.2: exact 80% NEE-AT visibility-guided fixture cache + 20% global Power_RIS mixture PDF for BRDF MIS
    if (kGameNeeAtSpec && gRtxdiBridge.frameRoot.neeAtCells != 0 && gRtxdiBridge.frameRoot.lightFixtures != 0)
    {
        const GpuFrameRoot root = gRtxdiBridge.frameRoot;
        const uint cellIdx = dominantCascadeCellForWorldPos(root, gRtxdiBridge.brdfSurfacePos);
        if (cellIdx != kNoneIndex)
        {
            const GpuNeeAtCell cell = bdaPtr<GpuNeeAtCell>(root.neeAtCells)[cellIdx];
            const float totalCellWeight = cell.cdf[kNeeAtSlotsPerCell - 1u];
            if (totalCellWeight > 0.0)
            {
                float pGuided = 0.0;
                const uint fixId = loadLightFixtureId(root, lightIndex);
                if (fixId < root.lightFixtureCount)
                {
                    const GpuLightFixture fix = bdaPtr<GpuLightFixture>(root.lightFixtures)[fixId];
                    for (uint s = 0u; s < kNeeAtSlotsPerCell; ++s)
                    {
                        if (cell.fixtureIds[s] == fixId)
                        {
                            const float slotW = cell.cdf[s] - (s > 0u ? cell.cdf[s - 1u] : 0.0);
                            pGuided = evalNeeAtGuidedFixturePdf(fix, gRtxdiBridge.brdfSurfacePos,
                                                                slotW / totalCellWeight, power);
                            break;
                        }
                    }
                }
                return 0.80 * pGuided + 0.20 * pPower;
            }
        }
    }
    return pPower;
}

float2 RAB_GetEnvironmentMapRandXYFromDir(float3 direction)
{
    return float2(0.0, 0.0);
}

float RAB_EvaluateEnvironmentMapSamplingPdf(float3 direction)
{
    return 0.0;
}

// evalBrdf · L_i · NdotL: the target function's color, and the shading of a resampled sample
void shadeLightSampleSplit(RAB_Surface surface, RAB_LightSample sample, out float3 diffuse, out float3 specular)
{
    diffuse = float3(0.0, 0.0, 0.0);
    specular = float3(0.0, 0.0, 0.0);
    if (!RAB_IsSurfaceValid(surface) || !surface.isLit)
    {
        return;
    }
    const float nDotL = dot(surface.normal, sample.l);
    // normal maps can tilt n past the triangle plane; reject lights behind geoNormal (m8 I14 F24, RAB_Surface.hlsli)
    if (nDotL <= 0.0 || dot(surface.geoNormal, sample.l) <= 0.0)
    {
        return;
    }
    float3 diffuseTerm;
    float3 specularTerm;
    evalBrdfSplit(surface.normal, surface.diffuseAlbedo, surface.specularF0, surface.roughness, surface.viewDir,
                  sample.l, diffuseTerm, specularTerm);
    const float3 factor = sample.radiance * nDotL;
    diffuse = diffuseTerm * factor;
    specular = specularTerm * factor;
}

float3 shadeLightSample(RAB_Surface surface, RAB_LightSample sample)
{
    float3 diffuse;
    float3 specular;
    shadeLightSampleSplit(surface, sample, diffuse, specular);
    return diffuse + specular;
}

// Reuses a precomputed per-surface BrdfView across dominant / infinite / winning-RIS shading (M9F SO-4)
void shadeLightSamplePreparedSplit(RAB_Surface surface, BrdfView brdfView, RAB_LightSample sample, out float3 diffuse,
                                   out float3 specular)
{
    diffuse = float3(0.0, 0.0, 0.0);
    specular = float3(0.0, 0.0, 0.0);
    if (!RAB_IsSurfaceValid(surface) || !surface.isLit)
    {
        return;
    }
    const float nDotL = dot(surface.normal, sample.l);
    if (nDotL <= 0.0 || dot(surface.geoNormal, sample.l) <= 0.0)
    {
        return;
    }
    float3 diffuseTerm;
    float3 specularTerm;
    evalBrdfPreparedSplit(surface.normal, surface.specularF0, brdfView, sample.l, nDotL, diffuseTerm, specularTerm);
    const float3 factor = sample.radiance * nDotL;
    diffuse = diffuseTerm * factor;
    specular = specularTerm * factor;
}

float3 shadeLightSamplePrepared(RAB_Surface surface, BrdfView brdfView, RAB_LightSample sample)
{
    float3 diffuse;
    float3 specular;
    shadeLightSamplePreparedSplit(surface, brdfView, sample, diffuse, specular);
    return diffuse + specular;
}

float RAB_GetLightSampleTargetPdfForSurface(RAB_LightSample sample, RAB_Surface surface)
{
    // M9F SO-9: run cheap surface/hemisphere rejections before dominant-set lookup
    if (!RAB_IsSurfaceValid(surface) || !surface.isLit)
    {
        return 0.0;
    }
    const float nDotL = dot(surface.normal, sample.l);
    if (nDotL <= 0.0 || dot(surface.geoNormal, sample.l) <= 0.0)
    {
        return 0.0;
    }
    // M9F.1 / SO-1 / SO-10: single-surface RIS uses hoisted cachedDomLights; multi-surface passes cache by worldPos
    if (kGameDominantLightsSpec && gRtxdiBridge.activeDominantCount > 0u && sample.lightIndex != kNoneIndex)
    {
        const uint fixtureId = loadLightFixtureId(gRtxdiBridge.frameRoot, sample.lightIndex);
        const uint4 domFixtures =
            ENGINE_HOIST_RIS_BRDF ? gRtxdiBridge.cachedDomLights : getDominantLightsForSurface(surface.position);
        if (isLightInDominantSet(domFixtures, gRtxdiBridge.activeDominantCount, fixtureId))
        {
            return 0.0;
        }
    }
    if (ENGINE_HOIST_RIS_BRDF)
    {
        return luminance(evalBrdfPrepared(surface.normal, surface.specularF0, gRtxdiBridge.risBrdf, sample.l, nDotL) *
                         sample.radiance * nDotL);
    }
    return luminance(evalBrdf(surface.normal, surface.diffuseAlbedo, surface.specularF0, surface.roughness,
                              surface.viewDir, sample.l) *
                     sample.radiance * nDotL);
}

//
// visibility: offset-origin segments with bounded endpoint margins (m8 I14 F24)
//

// direction and bounded tMax from an already-offset origin to target; false when target lies inside the margin
bool visibilitySegment(float3 origin, float3 target, bool isAreaTarget, out float3 direction, out float tMax)
{
    const float3 toTarget = target - origin;
    const float distSq = dot(toTarget, toTarget);
    if (!(distSq > 0.0))
    {
        direction = float3(0.0, 0.0, 1.0);
        tMax = 0.0;
        return false;
    }
    const float invDist = rsqrt(distSq);
    const float dist = distSq * invDist;
    tMax = isAreaTarget ? dist - clamp(dist * 1.0e-4, kMinEndOffset, kMaxEndOffset) : dist;
    if (tMax <= 0.0)
    {
        direction = float3(0.0, 0.0, 1.0);
        tMax = 0.0;
        return false;
    }
    direction = toTarget * invDist;
    return true;
}

RayScene prevRayScene()
{
    RayScene prevRays = gRtxdiBridge.rays;
    prevRays.tlas = gRtxdiBridge.prevTlas;
    prevRays.rayInstances = 0;
    prevRays.triToMeshlet = 0;
    return prevRays;
}

bool traceSegmentVisibilityOn(RayScene rays, float3 origin, float3 target, bool isAreaTarget)
{
    float3 direction;
    float tMax;
    if (!visibilitySegment(origin, target, isAreaTarget, direction, tMax))
    {
        return true;
    }
    return traceVisibility(rays, origin, direction, 0.0, tMax);
}

bool traceSegmentVisibility(float3 origin, float3 target, bool isAreaTarget)
{
    return traceSegmentVisibilityOn(gRtxdiBridge.rays, origin, target, isAreaTarget);
}

bool lightVisibilitySegment(float3 origin, RAB_LightSample sample, out float3 direction, out float tMax)
{
    if (sample.distance >= kInfiniteDistance)
    {
        direction = sample.l;
        tMax = kInfiniteDistance;
        return true;
    }
    return visibilitySegment(origin, sample.position, sample.invSolidAnglePdf > 0.0, direction, tMax);
}

bool traceLightVisibilityOn(RayScene rays, float3 origin, RAB_LightSample sample)
{
    float3 direction;
    float tMax;
    if (!lightVisibilitySegment(origin, sample, direction, tMax))
    {
        return true;
    }
    return traceVisibility(rays, origin, direction, 0.0, tMax);
}

bool traceLightVisibility(float3 origin, RAB_LightSample sample)
{
    return traceLightVisibilityOn(gRtxdiBridge.rays, origin, sample);
}

bool RAB_GetConservativeVisibility(RAB_Surface surface, RAB_LightSample sample)
{
    if (!RAB_IsSurfaceValid(surface))
    {
        return false;
    }
    return traceLightVisibilityOn(gRtxdiBridge.rays, rasterRayOrigin(surface), sample);
}

// Trace from previousSurface against prevTlas when rt.prevTlas is enabled and valid; otherwise fall back to current
// TLAS while still tracing from previousSurface so permutation sampling tests the matching surface domain (m8 O2, §2.7)
bool RAB_GetTemporalConservativeVisibility(RAB_Surface currentSurface, RAB_Surface previousSurface,
                                           RAB_LightSample sample)
{
    if (!RAB_IsSurfaceValid(previousSurface))
    {
        return false;
    }
    const RayScene rays = gRtxdiBridge.prevTlas != 0 ? prevRayScene() : gRtxdiBridge.rays;
    return traceLightVisibilityOn(rays, rasterRayOrigin(previousSurface), sample);
}

// BRDF rays (BrdfRayTracing in the RTXDI sample): the closest hit names its triangle light, and randXY replays the hit
// point through RAB_SamplePolymorphicLight. Uses the offset origin stashed by RAB_SurfaceImportanceSampleBrdf with
// TMin = 0 to avoid grazing self-hits and sub-mm occluder skips (m8 I14 F24, C-I14-1)
bool RAB_TraceRayForLocalLight(float3 origin, float3 direction, float tMin, float tMax, out uint lightIndex,
                               out float2 randXY)
{
    lightIndex = RTXDI_InvalidLightIndex;
    randXY = float2(0.0, 0.0);
    const float3 rayOrigin = gRtxdiBridge.brdfRayOrigin;
    // no hit can name a light: without an environment light the return value is unused (InitialSampling.hlsli:554;
    // m8 I6 O8); with one, a first-hit visibility query answers whether the sky is blocked
    if (gRtxdiBridge.triangleLights.lightCount == 0)
    {
        if (bdaPtr<GpuRtxdiConstants>(gRtxdiBridge.rtxdiConstants)->lightBuffer.environmentLightParams.lightPresent ==
            0)
        {
            return true;
        }
        return !traceVisibility(gRtxdiBridge.rays, rayOrigin, direction, 0.0, tMax);
    }
    RayDesc ray;
    ray.Origin = rayOrigin;
    ray.Direction = direction;
    ray.TMin = 0.0;
    ray.TMax = tMax;
    RayHit hit;
    if (!traceClosest(gRtxdiBridge.rays, ray, hit))
    {
        return false;
    }
    lightIndex = hitLightIndex(gRtxdiBridge.triangleLights, hit);
    if (lightIndex == kNoneIndex)
    {
        lightIndex = RTXDI_InvalidLightIndex;
    }
    else
    {
        const float2 b = hit.barycentrics;
        randXY = triangleRandFromBarycentrics(float3(1.0 - b.x - b.y, b.x, b.y));
    }
    return true;
}

//
// ReSTIR GI (spec/m4/g5_restir_gi.md): a sample is a secondary surface X2 with its outgoing radiance toward the
// surface that traced it
//

// a miss (or zero-radiance GI hit, m8 I2 F13) sits this far along the ray: M counts it for ReSTIR GI's normalization
// with Jacobian ~1. No environment light before M7
static const float kMissDistance = 1.0e5;

// evalBrdf · Lo(X2) · NdotL toward the sample: the GI target function's color, and the final shading
float3 shadeGiSample(RAB_Surface surface, float3 samplePosition, float3 sampleRadiance)
{
    if (!RAB_IsSurfaceValid(surface) || !surface.isLit)
    {
        return float3(0.0, 0.0, 0.0);
    }
    const float3 toSample = samplePosition - surface.position;
    const float distanceSq = dot(toSample, toSample);
    if (distanceSq <= 0.0)
    {
        return float3(0.0, 0.0, 0.0);
    }
    const float3 l = toSample * rsqrt(distanceSq);
    const float nDotL = dot(surface.normal, l);
    // match the initial bounce's geometric hemisphere check so reused samples cannot leak from behind normal-mapped triangles
    if (nDotL <= 0.0 || dot(surface.geoNormal, l) <= 0.0)
    {
        return float3(0.0, 0.0, 0.0);
    }
    return evalBrdf(surface.normal, surface.diffuseAlbedo, surface.specularF0, surface.roughness, surface.viewDir, l) *
           sampleRadiance * nDotL;
}

float RAB_GetGISampleTargetPdfForSurface(float3 samplePosition, float3 sampleRadiance, RAB_Surface surface)
{
    return luminance(shadeGiSample(surface, samplePosition, sampleRadiance));
}

// symmetric solid-angle ratio reject without clamping (m8 I2 F20): NVIDIA's sample accepts [0.1, 10] and clamps to
// [1/3, 3], which breaks Jacobian telescoping around multi-hop cycles (J_01 * J_12 * J_20 > 1) and pumps reservoir
// weights to +inf under jitter when maxReservoirAge is unlimited. Symmetric [1/3, 3] rejection keeps telescoping exact
bool RAB_ValidateGISampleWithJacobian(inout float jacobian)
{
    return jacobian <= 3.0 && jacobian >= 1.0 / 3.0;
}

// from a guide surface to a sample point (m8 I14 F24: offset-origin segment with bounded endpoint margin)
bool isReconnectionVisibleOn(RayScene rays, RAB_Surface surface, float3 samplePosition)
{
    if (!RAB_IsSurfaceValid(surface))
    {
        return false;
    }
    const float3 toSample = samplePosition - surface.position;
    if (dot(toSample, toSample) <= 0.0 || dot(surface.geoNormal, toSample) <= 0.0)
    {
        return false;
    }
    return traceSegmentVisibilityOn(rays, rasterRayOrigin(surface), samplePosition, true);
}

bool isReconnectionVisible(RAB_Surface surface, float3 samplePosition)
{
    return isReconnectionVisibleOn(gRtxdiBridge.rays, surface, samplePosition);
}

bool RAB_GetConservativeVisibility(RAB_Surface surface, float3 samplePosition)
{
    return isReconnectionVisibleOn(gRtxdiBridge.rays, surface, samplePosition);
}

// Test previousSurface -> samplePosition against prevTlas when rt.prevTlas is enabled and valid; otherwise match the
// single-TLAS fallback of testing currentSurface against current TLAS
bool RAB_GetTemporalConservativeVisibility(RAB_Surface currentSurface, RAB_Surface previousSurface,
                                           float3 samplePosition)
{
    if (gRtxdiBridge.prevTlas != 0)
    {
        return isReconnectionVisibleOn(prevRayScene(), previousSurface, samplePosition);
    }
    return isReconnectionVisibleOn(gRtxdiBridge.rays, currentSurface, samplePosition);
}

#endif
