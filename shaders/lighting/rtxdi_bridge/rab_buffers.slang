#ifndef ENGINE_LIGHTING_RAB_BUFFERS_SLANG
#define ENGINE_LIGHTING_RAB_BUFFERS_SLANG

#include "types.slang"
#include "core/binding.slang"
#include "core/frame.slang"

// RTXDI 3.2 compile-time bridge switches: Power_RIS + ReGIR Onion presampling enabled (M6.3).
#define RTXDI_ENABLE_PRESAMPLING 1
#define RTXDI_REGIR_MODE RTXDI_REGIR_ONION
#define RTXDI_ALLOWED_BIAS_CORRECTION RTXDI_BIAS_CORRECTION_RAY_TRACED
#define RTXDI_ENABLE_BOILING_FILTER 1
#define RTXDI_BOILING_FILTER_GROUP_SIZE 16

#include <Rtxdi/RtxdiParameters.h>
#include <Rtxdi/DI/ReSTIRDIParameters.h>
#include "lighting/rtxdi_bridge/regir_view.slang"

// Per-frame RTXDI constants block written to a HostBuffer; must match RtxdiGpuConstants in src/lighting/vk_rtxdi.cpp.
static const uint kRtxdiOutputCombined       = 0u;
static const uint kRtxdiOutputDemodulatedNrd = 1u;

static const uint kRtxdiFlagHistoryValid       = 1u << 0;
static const uint kRtxdiFlagWriteResolvedColor = 1u << 1;
static const uint kRtxdiFlagWriteConfidence    = 1u << 2;
static const uint kRtxdiFlagWriteRayCount      = 1u << 3;

struct RtxdiGpuConstants
{
    RTXDI_RuntimeParameters runtimeParams;
    RTXDI_LightBufferParameters lightBufferParams;
    RTXDI_ReservoirBufferParameters reservoirBufferParams;
    RTXDI_DIBufferIndices bufferIndices;
    RTXDI_DIInitialSamplingParameters initialSamplingParams;
    RTXDI_DITemporalResamplingParameters temporalResamplingParams;
    RTXDI_BoilingFilterParameters boilingFilterParams;
    RTXDI_DISpatialResamplingParameters spatialResamplingParams;
    RTXDI_ShadingParameters shadingParams;
    RTXDI_RISBufferSegmentParameters localLightRisSegment;
    RTXDI_RISBufferSegmentParameters envLightRisSegment;

    uint64_t worldLightsCurr;       // GpuWorldLight[currTotalLightCount]
    uint64_t worldLightsPrev;       // GpuWorldLight[prevTotalLightCount]
    uint64_t reservoirBuffer;       // RTXDI_PackedDIReservoir[reservoirCapacity]
    uint64_t neighborOffsetsBuffer; // float2[neighborOffsetCapacity]
    uint64_t risBuffer;             // uint2[risBufferCapacity] (Power_RIS tiles + ReGIR Onion cells)
    uint64_t regirParams;           // ReGIR_Parameters* (0 when ReGIR inactive)

    uint currTotalLightCount;
    uint prevTotalLightCount;
    uint reservoirCapacity;
    uint neighborOffsetCapacity;

    uint directRadianceStorage;     // RGBA16F combined direct output
    uint diffuseHitDistStorage;     // RGBA16F demodulated diffuse + hitDist (NRD mode, kNoneIndex otherwise)
    uint specularHitDistStorage;    // RGBA16F demodulated specular + hitDist (NRD mode, kNoneIndex otherwise)
    uint rayCountStorage;           // R16_UINT per-pixel ray count (RtRayHeatmap)

    uint temporalSamplePosStorage;  // RG16_SINT (optional NRD ReLAX confidence)
    uint luminanceStorage;          // RG16F (optional NRD ReLAX confidence)
    uint outputMode;                // kRtxdiOutputCombined / kRtxdiOutputDemodulatedNrd
    uint flags;                     // kRtxdiFlag*

    float previewExposure;          // M3.2 Lit preview exposure until M3.4 auto_exposure/tonemap
    float demodExposure;            // M3.3 exposure-normalized NRD demodulation factor (1.0 in M3.2)
    uint risBufferCapacity;
    uint pad1;
};

struct RtxdiDirectPushData
{
    uint64_t frameRoot;
    uint64_t rtxdiConstants;
};

[[vk::push_constant]] ConstantBuffer<RtxdiDirectPushData> rtxdiPush;

// Thread-local cached frame state initialized once per invocation before invoking RTXDI SDK helpers.
static GpuFrameRoot gRoot;
static GpuCameraData gCamera;
static GpuTargets gTargets;
static RtxdiGpuConstants gRtxdi;
static uint gPixelRayCount = 0u;
static float3 gStashedRayOriginOffset = float3(0.0, 0.0, 0.0);

static RtxdiRisBufferView gRisBufferView;

void rabInitThreadState()
{
    gRoot = bdaPtr<GpuFrameRoot>(rtxdiPush.frameRoot)[0];
    gCamera = loadCamera(gRoot);
    gTargets = loadTargets(gRoot);
    gRtxdi = bdaPtr<RtxdiGpuConstants>(rtxdiPush.rtxdiConstants)[0];
    gPixelRayCount = 0u;
    gStashedRayOriginOffset = float3(0.0, 0.0, 0.0);
    gRisBufferView.ptr = bdaPtr<uint2>(gRtxdi.risBuffer);
    gRisBufferView.capacity = gRtxdi.risBufferCapacity;
}

// Bounds-checked BDA views required by RTXDI SDK macros (prevents device loss on OOB reservoir/neighbor reads).
struct RtxdiReservoirBufferView
{
    RTXDI_PackedDIReservoir* ptr;
    uint capacity;

    __subscript(uint index) -> RTXDI_PackedDIReservoir
    {
        get
        {
            if (ptr == (RTXDI_PackedDIReservoir*)0 || index >= capacity)
            {
                RTXDI_PackedDIReservoir empty;
                empty.lightData = 0u;
                empty.uvData = 0u;
                empty.mVisibility = 0u;
                empty.distanceAge = 0u;
                empty.targetPdf = 0.0;
                empty.weight = 0.0;
                return empty;
            }
            return ptr[index];
        }
        set
        {
            if (ptr != (RTXDI_PackedDIReservoir*)0 && index < capacity)
            {
                ptr[index] = newValue;
            }
        }
    }
};

struct RtxdiNeighborOffsetBufferView
{
    float2* ptr;
    uint capacity;

    __subscript(uint index) -> float2
    {
        get
        {
            if (ptr == (float2*)0 || index >= capacity)
            {
                return float2(0.0, 0.0);
            }
            return ptr[index];
        }
    }
};

static RtxdiReservoirBufferView gReservoirBufferView;
static RtxdiNeighborOffsetBufferView gNeighborOffsetBufferView;

void rabInitBufferViews()
{
    gReservoirBufferView.ptr = bdaPtr<RTXDI_PackedDIReservoir>(gRtxdi.reservoirBuffer);
    gReservoirBufferView.capacity = gRtxdi.reservoirCapacity;
    gNeighborOffsetBufferView.ptr = bdaPtr<float2>(gRtxdi.neighborOffsetsBuffer);
    gNeighborOffsetBufferView.capacity = gRtxdi.neighborOffsetCapacity;
}

#define RTXDI_LIGHT_RESERVOIR_BUFFER gReservoirBufferView
#define RTXDI_DI_NEIGHBOR_OFFSETS_BUFFER gNeighborOffsetBufferView
#define RTXDI_RIS_BUFFER gRisBufferView

#endif
