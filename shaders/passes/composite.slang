#include "types.slang"
#include "core/binding.slang"
#include "core/debug.slang"
#include "core/frame.slang"

// M3.4 Display-resolution composite & tonemap shader (writes linear [0, 1] to hardware sRGB swapchain).
static const uint kTonemapAgX  = 0u;
static const uint kTonemapAces = 1u;
static const uint kTonemapNone = 2u;

static const uint kCompositeFlagAgxPunchy = 1u << 0;

struct CompositePushData
{
    uint64_t frameRoot;
    uint tonemapOperator;
    uint flags;
};

[[vk::push_constant]] ConstantBuffer<CompositePushData> push;

struct FullscreenVertOut
{
    float4 pos : SV_Position;
};

// Exact sRGB EOTF (display sRGB -> linear) for AgX, whose fitted curve targets display sRGB directly.
float3 srgbToLinear(float3 srgb)
{
    const float3 s = saturate(srgb);
    const float3 low = s / 12.92;
    const float3 high = pow((s + 0.055) / 1.055, float3(2.4, 2.4, 2.4));
    return select(s <= 0.04045, low, high);
}

// Troy Sobotka / Benjamin Wrensch AgX (6th-order polynomial contrast fit + inset/outset matrices).
float3 agxDefaultContrastApprox(float3 x)
{
    const float3 x2 = x * x;
    const float3 x4 = x2 * x2;
    return +15.5 * x4 * x2
           - 40.14 * x4 * x
           + 31.96 * x4
           - 6.868 * x2 * x
           + 0.4298 * x2
           + 0.1191 * x
           - 0.00232;
}

float3 tonemapAgX(float3 linearHdr, bool punchy)
{
    static const float3x3 kAgxInset = float3x3(
        0.842479062253094, 0.0784335999999992, 0.0792237451477643,
        0.0423282422610123, 0.878468636469772, 0.0791661274605434,
        0.0423756549057051, 0.0784336, 0.879142973793104);

    static const float3x3 kAgxOutset = float3x3(
        1.19687900512017, -0.0980208811401368, -0.0990297440797205,
        -0.0528968517574562, 1.15190312990417, -0.0989611768448433,
        -0.0529716355144438, -0.0980434501171241, 1.15107367264116);

    static const float kMinEv = -12.47393;
    static const float kMaxEv = 4.026069;

    float3 val = mul(kAgxInset, max(linearHdr, float3(0.0, 0.0, 0.0)));
    val = clamp(log2(max(val, float3(1e-10, 1e-10, 1e-10))), kMinEv, kMaxEv);
    val = (val - kMinEv) / (kMaxEv - kMinEv);
    val = agxDefaultContrastApprox(val);

    if (punchy)
    {
        const float luma = dot(val, float3(0.2126, 0.7152, 0.0722));
        val = pow(saturate(val), float3(1.35, 1.35, 1.35));
        val = float3(luma, luma, luma) + 1.4 * (val - float3(luma, luma, luma));
    }

    val = saturate(mul(kAgxOutset, val));
    // Hardware swapchain is eB8G8R8A8Srgb: convert AgX display sRGB back to linear for exact OETF encoding
    return srgbToLinear(val);
}

// Stephen Hill ACES RRT+ODT fit (linear Rec.709 -> linear Rec.709 [0, 1]).
float3 tonemapAces(float3 linearHdr)
{
    static const float3x3 kAcesInput = float3x3(
        0.59719, 0.35458, 0.04823,
        0.07600, 0.90834, 0.01566,
        0.02840, 0.13383, 0.83777);

    static const float3x3 kAcesOutput = float3x3(
        1.60475, -0.53108, -0.07367,
        -0.10208, 1.10813, -0.00605,
        -0.00327, -0.07276, 1.07602);

    const float3 v = mul(kAcesInput, max(linearHdr, float3(0.0, 0.0, 0.0)));
    const float3 a = v * (v + 0.0245786) - 0.000090537;
    const float3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return saturate(mul(kAcesOutput, a / b));
}

float3 applyTonemap(float3 linearHdr, uint op, uint flags)
{
    const float3 safeHdr = all(isfinite(linearHdr)) ? max(linearHdr, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);
    if (op == kTonemapAces)
    {
        return tonemapAces(safeHdr);
    }
    if (op == kTonemapNone)
    {
        return saturate(safeHdr);
    }
    return tonemapAgX(safeHdr, (flags & kCompositeFlagAgxPunchy) != 0u);
}

[shader("vertex")]
FullscreenVertOut compositeVertMain(uint vertexId : SV_VertexID)
{
    const float2 uv = float2((vertexId << 1u) & 2u, vertexId & 2u);
    FullscreenVertOut outVert;
    outVert.pos = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return outVert;
}

[shader("fragment")]
float4 compositeFragMain(FullscreenVertOut vertIn) : SV_TARGET
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    const uint mode = debugMode(root);
    const uint channel = debugChannel(root);
    const float scale = debugScale(root);

    const float exposure = (root.exposureBuffer != 0ull) ? bdaPtr<GpuExposure>(root.exposureBuffer)[0].exposure : 1.0;

    const int2 displayMax = int2(max(int(targets.displayWidth) - 1, 0), max(int(targets.displayHeight) - 1, 0));
    const int2 displayPix = clamp(int2(vertIn.pos.xy), int2(0, 0), displayMax);

    if (mode == kDebugViewLit && targets.denoisedColorSampled != kNoneIndex)
    {
        const float3 hdr = tex2D(targets.denoisedColorSampled).Load(int3(displayPix, 0)).rgb;
        return float4(applyTonemap(hdr * exposure, push.tonemapOperator, push.flags), 1.0);
    }

    const float2 uv = (float2(displayPix) + float2(0.5, 0.5)) /
        max(float2(float(targets.displayWidth), float(targets.displayHeight)), float2(1.0, 1.0));
    const int2 renderMax = int2(max(int(targets.renderWidth) - 1, 0), max(int(targets.renderHeight) - 1, 0));
    const int2 renderPix = clamp(int2(floor(uv * float2(float(targets.renderWidth), float(targets.renderHeight)))),
                                 int2(0, 0), renderMax);

    if (mode == kDebugViewDlssInput && targets.noisyColorSampled != kNoneIndex)
    {
        const float4 noisy = tex2D(targets.noisyColorSampled).Load(int3(renderPix, 0));
        const float3 mapped = applyTonemap(noisy.rgb * exposure * scale, push.tonemapOperator, push.flags);
        return float4(debugApplyChannel(float4(mapped, noisy.a), channel), 1.0);
    }

    return tex2D(targets.resolvedColorSampled).Load(int3(renderPix, 0));
}
