#ifndef ENGINE_LIGHTING_RTXDI_BRIDGE_SLANG
#define ENGINE_LIGHTING_RTXDI_BRIDGE_SLANG

// Modular NVIDIA RTXDI 3.2 Application Bridge (BDA + VK_EXT_descriptor_heap + ping-ponged §9.2 guides).
#include "lighting/rtxdi_bridge/rab_buffers.slang"
#include "lighting/rtxdi_bridge/rab_material.slang"
#include "lighting/rtxdi_bridge/rab_surface.slang"
#include "lighting/rtxdi_bridge/rab_light_info.slang"
#include "lighting/rtxdi_bridge/rab_light_sample.slang"
#include "lighting/rtxdi_bridge/rab_light_sampling.slang"
#include "lighting/rtxdi_bridge/rab_visibility.slang"

// M6 §4 workaround: wrap 1.3 KB ReGIR_Parameters in 8-byte BDA view so Slang never spills 52-ring arrays by value.
#define ReGIR_Parameters RegirParametersView
#include <Rtxdi/Utils/RandomSamplerPerPassSeeds.hlsli>
#include <Rtxdi/DI/InitialSampling.hlsli>
#include <Rtxdi/DI/ReservoirStorage.hlsli>
#include <Rtxdi/DI/TemporalResampling.hlsli>
#include <Rtxdi/DI/SpatialResampling.hlsli>
#include <Rtxdi/DI/BoilingFilter.hlsli>

#endif
