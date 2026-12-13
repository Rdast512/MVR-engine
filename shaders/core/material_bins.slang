#ifndef ENGINE_CORE_MATERIAL_BINS_SLANG
#define ENGINE_CORE_MATERIAL_BINS_SLANG

#include "types.slang"

// Material resolve shader bins (M6.1): matches MaterialResolveBin in src/render/vk_material_bins.hpp.
static const uint kResolveBinBackground  = 0u;
static const uint kResolveBinStandard    = 1u;
static const uint kResolveBinUnlit       = 2u;
static const uint kResolveBinPbrExtended = 3u;
static const uint kResolveBinCount       = 4u;

// Matches GpuMaterialBinCounters in src/render/vk_material_bins.hpp (32 B).
struct GpuMaterialBinCounters
{
    uint binTileCounts[kResolveBinCount];
    uint overflowCount;
    uint dgcSequenceCount;
    uint pad0;
    uint pad1;
};

// Padded VkDispatchIndirectCommand (16 B per bin).
struct GpuBinDispatchCommand
{
    uint groupCountX;
    uint groupCountY;
    uint groupCountZ;
    uint pad0;
};

// Matches ResolveBinPushData in src/render/vk_material_bins.hpp (24 B).
struct ResolveBinPushData
{
    uint64_t frameRoot;
    uint64_t binParams;
    uint binId;
    uint pad0;
};

// Matches ResolveDgcSequence in src/render/vk_material_bins.hpp (48 B, 16-byte aligned).
struct ResolveDgcSequence
{
    uint shaderIndex;            // offset 0: VK_INDIRECT_COMMANDS_TOKEN_TYPE_EXECUTION_SET_EXT
    uint pad0;                   // offset 4
    ResolveBinPushData pushData; // offset 8: VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_DATA_EXT (24 B)
    uint groupCountX;            // offset 32: VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT (12 B)
    uint groupCountY;
    uint groupCountZ;
    uint pad1;                   // offset 44
};

// Matches GpuMaterialBinParams in src/render/vk_material_bins.hpp (64 B).
struct GpuMaterialBinParams
{
    uint64_t frameRoot;
    uint64_t counters;
    uint64_t tileLists;
    uint64_t dispatchArgs;
    uint64_t dgcSequences;
    uint binIdStorage;
    uint binIdSampled;
    uint maxTilesPerBin;
    uint tilesX;
    uint tilesY;
    uint pad0;
};

struct ClassifyPushData
{
    uint64_t binParams;
};

#endif
