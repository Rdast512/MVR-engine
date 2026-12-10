#ifndef ENGINE_CORE_DEBUG_SLANG
#define ENGINE_CORE_DEBUG_SLANG

#include "types.slang"

// shared debug-view decoding and colorization helpers for raster, compute, RT, GI, and upscaling passes

uint debugMode(GpuFrameRoot root) { return root.debugView.mode; }
uint debugFlags(GpuFrameRoot root) { return root.debugView.flags; }
float debugScale(GpuFrameRoot root) { return root.debugView.scale; }
uint debugParam(GpuFrameRoot root) { return root.debugView.param; }

bool debugHasFlag(GpuFrameRoot root, uint flag) { return (root.debugView.flags & flag) != 0u; }

uint debugChannel(GpuFrameRoot root)
{
    return (root.debugView.flags >> kDebugChannelShift) & kDebugChannelMask;
}

// pcg hash: neighbouring ids map to unrelated hues
uint debugHash(uint value)
{
    const uint state = value * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// deterministic vivid color per integer id (meshlets, triangles, primitives, CLAS clusters, SHaRC cells)
float3 debugIdColor(uint id)
{
    const uint hash = debugHash(id);
    const float hue = float(hash & 0xffffu) / 65535.0;
    const float saturation = 0.55 + 0.45 * float((hash >> 16) & 0xffu) / 255.0;
    const float3 rgb = saturate(abs(frac(hue + float3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0);
    return lerp(float3(1.0, 1.0, 1.0), rgb, saturation);
}

// 0..1 heatmap ramp (black -> blue -> cyan -> green -> yellow -> red -> white)
float3 debugHeatmap(float t)
{
    const float x = saturate(t) * 6.0;
    if (x < 1.0) { return lerp(float3(0.0, 0.0, 0.0), float3(0.0, 0.0, 1.0), x); }
    if (x < 2.0) { return lerp(float3(0.0, 0.0, 1.0), float3(0.0, 1.0, 1.0), x - 1.0); }
    if (x < 3.0) { return lerp(float3(0.0, 1.0, 1.0), float3(0.0, 1.0, 0.0), x - 2.0); }
    if (x < 4.0) { return lerp(float3(0.0, 1.0, 0.0), float3(1.0, 1.0, 0.0), x - 3.0); }
    if (x < 5.0) { return lerp(float3(1.0, 1.0, 0.0), float3(1.0, 0.0, 0.0), x - 4.0); }
    return lerp(float3(1.0, 0.0, 0.0), float3(1.0, 1.0, 1.0), x - 5.0);
}

// isolates RGB, a single scalar channel, or Rec.709 luminance
float3 debugApplyChannel(float4 value, uint channel)
{
    switch (channel)
    {
    case kDebugChannelR:
        return value.rrr;
    case kDebugChannelG:
        return value.ggg;
    case kDebugChannelB:
        return value.bbb;
    case kDebugChannelA:
        return value.aaa;
    case kDebugChannelLuma:
        return dot(value.rgb, float3(0.2126, 0.7152, 0.0722)).xxx;
    default:
        return value.rgb;
    }
}

// unit normal in [-1, 1] mapped to [0, 1]
float3 debugNormalColor(float3 normal)
{
    return saturate(normal * 0.5 + 0.5);
}

// 2D motion vector encoded as hue (direction) and value (scaled magnitude)
float3 debugMotionVectorColor(float2 mv, float scale)
{
    const float mag = saturate(length(mv) * scale);
    const float angle = atan2(mv.y, mv.x);
    const float hue = frac(angle * (0.5 / 3.14159265) + 1.0);
    const float3 rgb = saturate(abs(frac(hue + float3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0);
    return rgb * mag;
}

// ~1-pixel screen-space barycentric wireframe factor (fragment stage)
float debugWireframeEdge(float3 barycentrics)
{
    const float3 edgeDistance = barycentrics / max(fwidth(barycentrics), 1e-6);
    return 1.0 - saturate(min(edgeDistance.x, min(edgeDistance.y, edgeDistance.z)));
}

#endif
