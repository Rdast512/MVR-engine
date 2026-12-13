#ifndef ENGINE_LIGHTING_RTXDI_GI_COMMON_SLANG
#define ENGINE_LIGHTING_RTXDI_GI_COMMON_SLANG

#include "types.slang"
#include "core/binding.slang"

#define RTXDI_GI_ALLOWED_BIAS_CORRECTION RTXDI_BIAS_CORRECTION_RAY_TRACED
#define RTXDI_ENABLE_BOILING_FILTER 1
#define RTXDI_BOILING_FILTER_GROUP_SIZE 16

#include <Rtxdi/RtxdiParameters.h>
#include <Rtxdi/GI/ReSTIRGIParameters.h>

static const uint kRtxdiGiFlagHistoryValid   = 1u << 0;
static const uint kRtxdiGiFlagWriteNrdDemod  = 1u << 1;
static const uint kRtxdiGiFlagWriteDebugView = 1u << 2;
static const uint kRtxdiGiFlagFireflyClamp   = 1u << 3;

// Per-frame ReSTIR GI constants block written to a HostBuffer; must match RtxdiGiGpuConstants in src/lighting/vk_restir_gi.cpp.
struct RtxdiGiGpuConstants
{
    RTXDI_RuntimeParameters runtimeParams;
    RTXDI_ReservoirBufferParameters reservoirBufferParams;
    RTXDI_GIBufferIndices bufferIndices;
    RTXDI_GITemporalResamplingParameters temporalResamplingParams;
    RTXDI_BoilingFilterParameters boilingFilterParams;
    RTXDI_GISpatialResamplingParameters spatialResamplingParams;
    RTXDI_GIFinalShadingParameters finalShadingParams;

    uint64_t giReservoirBuffer;     // RTXDI_PackedGIReservoir[reservoirCapacity]
    uint64_t neighborOffsetsBuffer; // float2[neighborOffsetCapacity]

    uint reservoirCapacity;
    uint neighborOffsetCapacity;
    uint indirectRadianceStorage;
    uint specHitDistStorage;

    uint indirectDemodDiffStorage;
    uint indirectDemodSpecStorage;
    uint flags;
    float demodExposure;

    float maxBounceRadiance;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct RtxdiGiReservoirBufferView
{
    RTXDI_PackedGIReservoir* ptr;
    uint capacity;

    __subscript(uint index) -> RTXDI_PackedGIReservoir
    {
        get
        {
            if (ptr == (RTXDI_PackedGIReservoir*)0 || index >= capacity)
            {
                RTXDI_PackedGIReservoir empty;
                empty.position = float3(0.0, 0.0, 0.0);
                empty.packed_miscData_age_M = 0u;
                empty.packed_radiance = 0u;
                empty.weight = 0.0;
                empty.packed_normal = 0u;
                empty.unused = 0.0;
                return empty;
            }
            return ptr[index];
        }
        set
        {
            if (ptr != (RTXDI_PackedGIReservoir*)0 && index < capacity)
            {
                ptr[index] = newValue;
            }
        }
    }
};

static RtxdiGiReservoirBufferView gRtxdiGiReservoirs;

#ifndef RTXDI_GI_RESERVOIR_BUFFER
#define RTXDI_GI_RESERVOIR_BUFFER gRtxdiGiReservoirs
#endif

#include <Rtxdi/GI/Reservoir.hlsli>

RtxdiGiReservoirBufferView rtxdiGiMakeReservoirView(RtxdiGiGpuConstants gi)
{
    RtxdiGiReservoirBufferView view;
    view.ptr = bdaPtr<RTXDI_PackedGIReservoir>(gi.giReservoirBuffer);
    view.capacity = gi.reservoirCapacity;
    return view;
}

#endif
