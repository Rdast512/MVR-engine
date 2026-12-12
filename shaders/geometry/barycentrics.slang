#ifndef ENGINE_GEOMETRY_BARYCENTRICS_SLANG
#define ENGINE_GEOMETRY_BARYCENTRICS_SLANG

// Perspective-correct homogeneous barycentrics + exact analytic screen-space derivatives (ddx/ddy).
// Works across near-plane clipping (w <= 0) without dividing by individual vertex clip w.
struct TriangleBarycentrics
{
    float3 lambda;
    float3 ddx;
    float3 ddy;
};

TriangleBarycentrics computeTriangleBarycentrics(
    float4 clip0,
    float4 clip1,
    float4 clip2,
    float2 pixelCenter,
    float2 invRenderSize)
{
    const float2 ndc = pixelCenter * invRenderSize * 2.0 - 1.0;
    const float3 q = float3(ndc, 1.0);

    // Adjugate rows of [clip0.xyw, clip1.xyw, clip2.xyw]: exact projective edge equations.
    const float3 e0 = cross(clip1.xyw, clip2.xyw);
    const float3 e1 = cross(clip2.xyw, clip0.xyw);
    const float3 e2 = cross(clip0.xyw, clip1.xyw);

    const float3 l = float3(dot(e0, q), dot(e1, q), dot(e2, q));
    const float sum = l.x + l.y + l.z;
    const float invSum = (abs(sum) > 1e-20) ? (1.0 / sum) : 0.0;
    const float3 bary = l * invSum;

    const float2 stepNdc = 2.0 * invRenderSize;
    const float3 lx = l + float3(e0.x, e1.x, e2.x) * stepNdc.x;
    const float sumX = lx.x + lx.y + lx.z;
    const float3 baryX = (abs(sumX) > 1e-20) ? (lx / sumX) : bary;

    const float3 ly = l + float3(e0.y, e1.y, e2.y) * stepNdc.y;
    const float sumY = ly.x + ly.y + ly.z;
    const float3 baryY = (abs(sumY) > 1e-20) ? (ly / sumY) : bary;

    TriangleBarycentrics result;
    result.lambda = bary;
    result.ddx = baryX - bary;
    result.ddy = baryY - bary;
    return result;
}

float2 interpolateFloat2(float2 a, float2 b, float2 c, float3 bary)
{
    return a * bary.x + b * bary.y + c * bary.z;
}

float3 interpolateFloat3(float3 a, float3 b, float3 c, float3 bary)
{
    return a * bary.x + b * bary.y + c * bary.z;
}

float4 interpolateFloat4(float4 a, float4 b, float4 c, float3 bary)
{
    return a * bary.x + b * bary.y + c * bary.z;
}

#endif
