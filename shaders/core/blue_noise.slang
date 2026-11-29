module blue_noise;

import types;
import core.binding;

// M9.1 Spatiotemporal Blue Noise (STBN): 4 independent 64x64 Void-and-Cluster spatial blue-noise masks (RGBA8)
// combined with an exact 32-bit integer Roberts R4 Kronecker temporal sequence (phi_4 = 1.1673039782614187).
// Doing the modular wrap in uint32 arithmetic prevents FP32 precision loss on arbitrary 32-bit frameIndex seeds
// while preserving the exact 2D blue-noise spatial spectrum and optimal 4D temporal low-discrepancy convergence.

// floor(2^32 * [1/phi_4, 1/phi_4^2, 1/phi_4^3, 1/phi_4^4])
static const uint4 kStbnR4Step = uint4(3679388405u, 3152041145u, 2700274115u, 2313257113u);

public float4 sampleStbn4(uint stbnTexture, uint2 pixel, uint frameIndex, uint dimSlot)
{
    const uint t = frameIndex + dimSlot * 97u;
    // Offset spatial tile per dimension slot by mutually prime strides so dimensions stay spatially uncorrelated
    const uint2 tilePixel = uint2((pixel.x + dimSlot * 29u) & 63u, (pixel.y + dimSlot * 47u) & 63u);
    const float4 base = tex2D(stbnTexture).Load(int3(int2(tilePixel), 0));
    // Exact mod-1 shift in uint32 -> [0, 1) with full 24-bit float mantissa precision for any 32-bit frameIndex
    const float4 shift = float4((t * kStbnR4Step) >> 8u) * (1.0 / 16777216.0);
    return frac(base + shift);
}

public float3 sampleStbn3(uint stbnTexture, uint2 pixel, uint frameIndex, uint dimSlot)
{
    return sampleStbn4(stbnTexture, pixel, frameIndex, dimSlot).xyz;
}

public float2 sampleStbn2(uint stbnTexture, uint2 pixel, uint frameIndex, uint dimSlot)
{
    return sampleStbn4(stbnTexture, pixel, frameIndex, dimSlot).xy;
}

public float sampleStbn1(uint stbnTexture, uint2 pixel, uint frameIndex, uint dimSlot)
{
    return sampleStbn4(stbnTexture, pixel, frameIndex, dimSlot).x;
}
