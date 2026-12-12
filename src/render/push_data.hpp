#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vulkan/vulkan.hpp>

inline constexpr uint32_t kMaxDrawChunks = 64u;

// Matches VisRasterPushData in shaders/core/culling.slang (24 bytes).
struct VisRasterPushData
{
    vk::DeviceAddress frameRoot = 0;
    vk::DeviceAddress dispatchArgs = 0; // IndirectCount: GpuCullDispatchArgs BDA; DGC: 0
    uint32_t param0 = 0; // IndirectCount: phase (0/1); DGC: visibleOffset
    uint32_t param1 = 0; // IndirectCount: chunkStride; DGC: meshletCount
};
static_assert(std::is_trivially_copyable_v<VisRasterPushData>);
static_assert(offsetof(VisRasterPushData, frameRoot) == 0);
static_assert(offsetof(VisRasterPushData, dispatchArgs) == 8);
static_assert(offsetof(VisRasterPushData, param0) == 16);
static_assert(offsetof(VisRasterPushData, param1) == 20);
static_assert(sizeof(VisRasterPushData) == 24);

// Matches VisDgcSequence in shaders/core/culling.slang (48 bytes, 16-byte aligned).
struct alignas(16) VisDgcSequence
{
    VisRasterPushData pushData{};
    vk::DrawMeshTasksIndirectCommandEXT draw{};
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
    uint32_t pad2 = 0;
};
static_assert(std::is_trivially_copyable_v<VisDgcSequence>);
static_assert(offsetof(VisDgcSequence, pushData) == 0);
static_assert(offsetof(VisDgcSequence, draw) == 24);
static_assert(sizeof(VisDgcSequence) == 48);

// Matches GpuDrawPhaseBuffer in shaders/core/culling.slang (3856 bytes).
struct GpuDrawPhaseBuffer
{
    uint32_t indirectCount = 0;
    uint32_t dgcSequenceCount = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
    vk::DrawMeshTasksIndirectCommandEXT indirectCommands[kMaxDrawChunks]{};
    VisDgcSequence dgcSequences[kMaxDrawChunks]{};
};
static_assert(offsetof(GpuDrawPhaseBuffer, indirectCount) == 0);
static_assert(offsetof(GpuDrawPhaseBuffer, dgcSequenceCount) == 4);
static_assert(offsetof(GpuDrawPhaseBuffer, indirectCommands) == 16);
static_assert(offsetof(GpuDrawPhaseBuffer, dgcSequences) == 784);
static_assert(sizeof(GpuDrawPhaseBuffer) == 3856);

// Matches VisPreviewPushData in shaders/passes/vis_preview.slang (24 bytes).
struct VisPreviewPushData
{
    vk::DeviceAddress frameRoot = 0;
    uint32_t visHeapIndex = 0;
    uint32_t depthHeapIndex = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};
static_assert(std::is_trivially_copyable_v<VisPreviewPushData>);
static_assert(offsetof(VisPreviewPushData, frameRoot) == 0);
static_assert(offsetof(VisPreviewPushData, visHeapIndex) == 8);
static_assert(offsetof(VisPreviewPushData, depthHeapIndex) == 12);
static_assert(offsetof(VisPreviewPushData, width) == 16);
static_assert(offsetof(VisPreviewPushData, height) == 20);
static_assert(sizeof(VisPreviewPushData) == 24);
