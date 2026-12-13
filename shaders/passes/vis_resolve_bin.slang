#include "types.slang"
#include "core/binding.slang"
#include "core/debug.slang"
#include "core/frame.slang"
#include "core/material_bins.slang"
#include "core/math.slang"
#include "geometry/barycentrics.slang"
#include "geometry/mesh.slang"
#include "material/pbr.slang"

// M6.1: Specialized per-bin visibility-buffer resolve (1 workgroup = 1 classified 8x8 tile).
// Uses compile-time Slang generic parameter kBin (zero preprocessor macros) so each bin executes uniform control flow.

[[vk::push_constant]] ConstantBuffer<ResolveBinPushData> push;

static const uint kVisTriangleBits = 7u;
static const uint kVisTriangleMask = (1u << kVisTriangleBits) - 1u;

uint3 loadDecodedTriangleBin(GpuModel model, uint nodeFlags, GpuMeshletDesc meshlet, uint ti)
{
    uint8_t* corners = bdaPtr<uint8_t>(model.meshletTriangles);
    const uint base = meshlet.triangleOffset + ti * 3u;
    const uint3 tri = uint3(uint(corners[base + 0u]), uint(corners[base + 1u]), uint(corners[base + 2u]));
    return ((nodeFlags & kNodeFlagFlipWinding) != 0u) ? tri.xzy : tri;
}

void writeBackgroundPixelBin(GpuTargets targets, uint2 pix)
{
    rwTex2DFloat4(targets.normalRoughnessStorage)[pix] = float4(0.0, 0.0, 0.0, 1.0);
    rwTex2DFloat4(targets.diffuseAlbedoStorage)[pix] = float4(0.0, 0.0, 0.0, 1.0);
    rwTex2DFloat4(targets.specAlbedoStorage)[pix] = float4(0.0, 0.0, 0.0, 0.0);
    rwTex2DFloat4(targets.emissiveStorage)[pix] = float4(0.0, 0.0, 0.0, 0.0);
    rwTex2DFloat4(targets.motionStorage)[pix] = float4(0.0, 0.0, 0.0, 0.0);
    rwTex2DUint4(targets.surfaceStorage)[pix] = uint4(0u, 0u, 0u, 0u);
    rwTex2DFloat4(targets.resolvedColorStorage)[pix] = float4(0.0, 0.0, 0.0, 1.0);
}

void resolveBinTile<let kBin : uint>(uint3 wgId, uint3 lid)
{
    const GpuMaterialBinParams params = bdaPtr<GpuMaterialBinParams>(push.binParams)[0];
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);

    const uint packedTile = bdaPtr<uint>(params.tileLists)[kBin * params.maxTilesPerBin + wgId.x];
    const uint2 tileCoord = uint2(packedTile & 0xffffu, packedTile >> 16u);
    const uint2 pix = tileCoord * 8u + lid.xy;
    if (pix.x >= targets.renderWidth || pix.y >= targets.renderHeight)
    {
        return;
    }

    // Overlap guard: shade each pixel strictly once in its classified bin
    const uint pixelBin = tex2DUint(params.binIdSampled).Load(int3(int2(pix), 0));
    if (pixelBin != kBin)
    {
        return;
    }

    if (kBin == kResolveBinBackground)
    {
        writeBackgroundPixelBin(targets, pix);
        return;
    }

    const uint visPayload = tex2DUint(targets.visBufferSampled).Load(int3(int2(pix), 0));
    const uint visIdx = visPayload >> kVisTriangleBits;
    const uint triIdx = visPayload & kVisTriangleMask;

    const GpuVisibleMeshlet vm = bdaPtr<GpuVisibleMeshlet>(root.visibleMeshlets)[visIdx];
    const GpuNodeInstance ni = bdaPtr<GpuNodeInstance>(root.nodeInstances)[vm.nodeInstanceIndex];
    const GpuModel model = bdaPtr<GpuModel>(root.models)[ni.modelIndex];
    const GpuMeshletDesc meshlet = bdaPtr<GpuMeshletDesc>(model.meshlets)[vm.meshletRow];
    const GpuMeshletBounds bounds = loadMeshletBounds(model, vm.meshletRow);

    const uint3 tri = loadDecodedTriangleBin(model, ni.flags, meshlet, triIdx);
    const uint v0 = bdaPtr<uint>(model.meshletVertices)[meshlet.vertexOffset + tri.x];
    const uint v1 = bdaPtr<uint>(model.meshletVertices)[meshlet.vertexOffset + tri.y];
    const uint v2 = bdaPtr<uint>(model.meshletVertices)[meshlet.vertexOffset + tri.z];

    const float3 lp0 = loadPosition(model, v0);
    const float3 lp1 = loadPosition(model, v1);
    const float3 lp2 = loadPosition(model, v2);

    const GpuCameraData camera = loadCamera(root);
    const float4 wp0 = mul(ni.worldMatrix, float4(lp0, 1.0));
    const float4 wp1 = mul(ni.worldMatrix, float4(lp1, 1.0));
    const float4 wp2 = mul(ni.worldMatrix, float4(lp2, 1.0));
    const float4 c0 = mul(camera.jitteredViewProj, wp0);
    const float4 c1 = mul(camera.jitteredViewProj, wp1);
    const float4 c2 = mul(camera.jitteredViewProj, wp2);

    const float2 pixelCenter = float2(pix) + float2(0.5, 0.5);
    const float2 invRenderSize = float2(1.0 / float(targets.renderWidth), 1.0 / float(targets.renderHeight));
    const TriangleBarycentrics bary = computeTriangleBarycentrics(c0, c1, c2, pixelCenter, invRenderSize);

    const float3 localPos = interpolateFloat3(lp0, lp1, lp2, bary.lambda);
    const float3 worldPos = interpolateFloat3(wp0.xyz, wp1.xyz, wp2.xyz, bary.lambda);
    const float3 viewVec = camera.cameraPos - worldPos;
    const float viewDist = max(length(viewVec), 1e-6);
    const float3 viewDir = viewVec / viewDist;

    const float4 currClip = mul(camera.viewProj, float4(worldPos, 1.0));
    const float4 prevWorld = mul(ni.prevWorldMatrix, float4(localPos, 1.0));
    const float4 prevClip = mul(camera.prevViewProj, prevWorld);
    const float viewDepth = max(currClip.w, 1e-6);
    const float prevViewDepth = max(prevClip.w, 1e-6);

    float2 motionPx = float2(0.0, 0.0);
    if (currClip.w > 1e-6 && prevClip.w > 1e-6)
    {
        const float2 renderSize = float2(targets.renderWidth, targets.renderHeight);
        const float2 currPx = (currClip.xy / currClip.w * 0.5 + 0.5) * renderSize;
        const float2 prevPx = (prevClip.xy / prevClip.w * 0.5 + 0.5) * renderSize;
        motionPx = prevPx - currPx;
    }

    const bool isMirrored = (ni.flags & kNodeFlagFlipWinding) != 0u;
    const float windingSign = isMirrored ? -1.0 : 1.0;
    float3 worldGeoN = cross(wp1.xyz - wp0.xyz, wp2.xyz - wp0.xyz);
    const float geoLen = length(worldGeoN);
    worldGeoN = (geoLen > 1e-12) ? (worldGeoN / geoLen) : viewDir;

    const float3x3 world3x3 = float3x3(ni.worldMatrix);
    const float3x3 normalMat = cofactor3x3(world3x3) * windingSign;
    const float3 ln = interpolateFloat3(loadNormal(model, v0), loadNormal(model, v1), loadNormal(model, v2), bary.lambda);
    float3 worldN = mul(normalMat, ln);
    const float nLen = length(worldN);
    worldN = (nLen > 1e-8) ? (worldN / nLen) : worldGeoN;

    float3 worldT = float3(1.0, 0.0, 0.0);
    float tangentHandedness = 1.0;
    if (kBin != kResolveBinUnlit)
    {
        const float4 t0 = loadTangent(model, v0);
        const float4 t1 = loadTangent(model, v1);
        const float4 t2 = loadTangent(model, v2);
        const float3 lt = interpolateFloat3(t0.xyz, t1.xyz, t2.xyz, bary.lambda);
        worldT = mul(world3x3, lt);
        tangentHandedness = t0.w * windingSign;
    }

    const uint primIndex = model.firstPrimitive + meshletPrimitiveLocalIndex(bounds);
    const GpuPrimitive prim = bdaPtr<GpuPrimitive>(root.primitives)[primIndex];
    const uint matRow = (prim.materialId == kNoneIndex) ? 0u : prim.materialId;
    const GpuMaterial mat = bdaPtr<GpuMaterial>(root.materials)[matRow];

    if ((mat.flags & kMaterialFlagDoubleSided) != 0u && dot(worldGeoN, viewDir) < 0.0)
    {
        worldGeoN = -worldGeoN;
        worldN = -worldN;
        tangentHandedness = -tangentHandedness;
    }

    const float2 uv0_0 = loadUv0(model, v0);
    const float2 uv0_1 = loadUv0(model, v1);
    const float2 uv0_2 = loadUv0(model, v2);
    const float2 uv1_0 = loadUv1(model, v0);
    const float2 uv1_1 = loadUv1(model, v1);
    const float2 uv1_2 = loadUv1(model, v2);

    MaterialSurfaceInput surfIn;
    surfIn.uv0 = interpolateFloat2(uv0_0, uv0_1, uv0_2, bary.lambda);
    surfIn.uv0Dx = interpolateFloat2(uv0_0, uv0_1, uv0_2, bary.ddx);
    surfIn.uv0Dy = interpolateFloat2(uv0_0, uv0_1, uv0_2, bary.ddy);
    surfIn.uv1 = interpolateFloat2(uv1_0, uv1_1, uv1_2, bary.lambda);
    surfIn.uv1Dx = interpolateFloat2(uv1_0, uv1_1, uv1_2, bary.ddx);
    surfIn.uv1Dy = interpolateFloat2(uv1_0, uv1_1, uv1_2, bary.ddy);
    surfIn.vertexColor = interpolateFloat4(loadColor(model, v0), loadColor(model, v1), loadColor(model, v2), bary.lambda);
    surfIn.worldNormal = worldN;
    surfIn.worldGeoNormal = worldGeoN;
    surfIn.worldTangent = float4(worldT, tangentHandedness);
    surfIn.viewDir = viewDir;
    surfIn.mipLodBias = targets.mipLodBias;
    surfIn.explicitLod = 0.0;

    MaterialSample matSample;
    if (kBin == kResolveBinStandard)
    {
        matSample = sampleMaterialStandardGrad(mat, surfIn);
    }
    else if (kBin == kResolveBinUnlit)
    {
        matSample = sampleMaterialUnlitGrad(root, mat, surfIn);
    }
    else
    {
        matSample = sampleMaterialGrad(root, mat, surfIn);
    }

    // Write all §9.2 guide targets
    rwTex2DFloat4(targets.normalRoughnessStorage)[pix] = float4(matSample.worldNormal, matSample.roughness);
    rwTex2DFloat4(targets.diffuseAlbedoStorage)[pix] = float4(matSample.diffuseAlbedo, matSample.ao);
    rwTex2DFloat4(targets.specAlbedoStorage)[pix] = float4(matSample.specAlbedo, matSample.metallic);
    rwTex2DFloat4(targets.emissiveStorage)[pix] = float4(matSample.emissive, 0.0);
    rwTex2DFloat4(targets.motionStorage)[pix] = float4(motionPx, prevViewDepth - viewDepth, 1.0);

    uint surfFlags = kSurfaceFlagValid;
    if (kBin == kResolveBinUnlit)
    {
        surfFlags |= kSurfaceFlagUnlit;
    }
    if ((mat.flags & kMaterialFlagDoubleSided) != 0u)
    {
        surfFlags |= kSurfaceFlagDoubleSided;
    }
    if (kBin != kResolveBinStandard && mat.extensionIndex != kNoneIndex)
    {
        surfFlags |= kSurfaceFlagHasExtension;
    }
    if (kBin == kResolveBinPbrExtended && (mat.flags & kMaterialFlagSpecularGlossiness) != 0u)
    {
        surfFlags |= kSurfaceFlagSpecGloss;
    }
    rwTex2DUint4(targets.surfaceStorage)[pix] = uint4(
        asuint(viewDepth),
        packOct16Normal(matSample.worldNormal),
        packOct16Normal(matSample.worldGeoNormal),
        packSurfaceWord3(matSample.f0, matSample.roughness, surfFlags));

    // Write resolved preview / active debug view into resolvedColor
    const uint mode = debugMode(root);
    const uint channel = debugChannel(root);
    const float scale = debugScale(root);
    float3 outColor = float3(0.0, 0.0, 0.0);

    if (mode == kDebugViewMeshlets || mode == kDebugViewTriangles || mode == kDebugViewPrimitives ||
        mode == kDebugViewNodeInstances)
    {
        uint id = (vm.meshletRow << kVisTriangleBits) | triIdx;
        if (mode == kDebugViewMeshlets)
        {
            id = vm.meshletRow;
        }
        else if (mode == kDebugViewPrimitives)
        {
            id = primIndex;
        }
        else if (mode == kDebugViewNodeInstances)
        {
            id = vm.nodeInstanceIndex;
        }
        outColor = debugIdColor(id);
        const float headlight = abs(dot(worldGeoN, viewDir));
        outColor *= 0.35 + 0.65 * headlight;

        if (debugHasFlag(root, kDebugFlagEdges))
        {
            const float3 bw = max(abs(bary.ddx) + abs(bary.ddy), float3(1e-6, 1e-6, 1e-6));
            const float3 edge = smoothstep(float3(0.0, 0.0, 0.0), bw * 1.25, bary.lambda);
            const float wire = 1.0 - min(edge.x, min(edge.y, edge.z));
            outColor = lerp(outColor, float3(0.0, 0.0, 0.0), wire);
        }
    }
    else if (mode == kDebugViewBaseColor)
    {
        outColor = debugApplyChannel(float4(matSample.baseColor.rgb, matSample.ao), channel);
    }
    else if (mode == kDebugViewWorldNormals)
    {
        outColor = debugApplyChannel(float4(debugNormalColor(matSample.worldNormal), 1.0), channel);
    }
    else if (mode == kDebugViewMetallicRoughness)
    {
        outColor = debugApplyChannel(float4(matSample.ao, matSample.roughness, matSample.metallic, 1.0), channel);
    }
    else if (mode == kDebugViewEmissive)
    {
        outColor = debugApplyChannel(float4(matSample.emissive * scale, 1.0), channel);
    }
    else if (mode == kDebugViewDepth)
    {
        const float d = saturate(viewDepth * scale);
        outColor = float3(d, d, d);
    }
    else if (mode == kDebugViewDlssMotionVectors)
    {
        outColor = debugMotionVectorColor(motionPx * invRenderSize, scale);
    }
    else if (mode == kDebugViewDlssDiffuseAlbedo)
    {
        outColor = debugApplyChannel(float4(matSample.diffuseAlbedo, matSample.ao), channel);
    }
    else if (mode == kDebugViewDlssSpecularAlbedo)
    {
        outColor = debugApplyChannel(float4(matSample.specAlbedo, matSample.metallic), channel);
    }
    else if (mode == kDebugViewDlssNormalsRoughness)
    {
        outColor = debugApplyChannel(float4(debugNormalColor(matSample.worldNormal), matSample.roughness), channel);
    }
    else
    {
        outColor = (matSample.diffuseAlbedo + matSample.specAlbedo) * matSample.ao + matSample.emissive;
    }

    rwTex2DFloat4(targets.resolvedColorStorage)[pix] = float4(outColor, 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void visResolveBin0Main(uint3 wgId : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    resolveBinTile<kResolveBinBackground>(wgId, lid);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void visResolveBin1Main(uint3 wgId : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    resolveBinTile<kResolveBinStandard>(wgId, lid);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void visResolveBin2Main(uint3 wgId : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    resolveBinTile<kResolveBinUnlit>(wgId, lid);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void visResolveBin3Main(uint3 wgId : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    resolveBinTile<kResolveBinPbrExtended>(wgId, lid);
}
