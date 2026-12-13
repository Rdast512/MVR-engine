#pragma once

#include "../core/types.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

// Engine-wide debug view IDs; must match kDebugView* in shaders/types.slang.
// To add a new debug view:
//   1. Append an enumerator before Count (and mirror its ID in shaders/types.slang).
//   2. Add one matching DebugViewSpec row to kDebugViews below (compile-time checked).
//   3. Enable the matching DebugViewFeature bit in Renderer::availableDebugFeatures() once wired.
enum class DebugView : uint32_t
{
    Lit = 0,
    // Geometry
    Meshlets,
    Triangles,
    Primitives,
    NodeInstances,
    // Culling
    HiZPyramid,
    ClusterLod,
    // Material / G-Buffer
    BaseColor,
    WorldNormals,
    MetallicRoughness,
    Emissive,
    Depth,
    // Ray Tracing
    RtDirect,
    RtIndirect,
    RtHitDistance,
    RtRayHeatmap,
    RtClusters,
    // Global Illumination
    SharcCache,
    NrcCache,
    // Upscaling / DLSS-RR
    DlssInput,
    DlssMotionVectors,
    DlssDiffuseAlbedo,
    DlssSpecularAlbedo,
    DlssNormalsRoughness,
    Count,
};

enum class DebugViewCategory : uint8_t
{
    Lit,
    Geometry,
    Culling,
    Material,
    RayTracing,
    Gi,
    Upscaling,
};

[[nodiscard]] constexpr const char* debugViewCategoryName(DebugViewCategory category) noexcept
{
    switch (category) {
    case DebugViewCategory::Lit:
        return "Lit";
    case DebugViewCategory::Geometry:
        return "Geometry";
    case DebugViewCategory::Culling:
        return "Culling";
    case DebugViewCategory::Material:
        return "Material / G-Buffer";
    case DebugViewCategory::RayTracing:
        return "Ray Tracing";
    case DebugViewCategory::Gi:
        return "Global Illumination";
    case DebugViewCategory::Upscaling:
        return "Upscaling (DLSS-RR)";
    }
    return "";
}

// Which rendering stage owns producing the debug output
enum class DebugViewPass : uint8_t
{
    Main = 0,
    GeometryDebug,
    Culling,
    Material,
    RayTracing,
    Gi,
    Upscaling,
};

// Runtime subsystem capability bits; Renderer reports active bits every frame
namespace DebugViewFeature
{
    inline constexpr uint32_t None = 0u;
    inline constexpr uint32_t GeometryRaster = 1u << 0;
    inline constexpr uint32_t Culling = 1u << 1;
    inline constexpr uint32_t Material = 1u << 2;
    inline constexpr uint32_t RayTracing = 1u << 3;
    inline constexpr uint32_t Sharc = 1u << 4;
    inline constexpr uint32_t Nrc = 1u << 5;
    inline constexpr uint32_t Dlss = 1u << 6;
} // namespace DebugViewFeature

// Declarative UI inspection controls enabled for a view
namespace DebugViewControl
{
    inline constexpr uint32_t None = 0u;
    inline constexpr uint32_t Edges = 1u << 0; // barycentric wireframe overlay
    inline constexpr uint32_t Scale = 1u << 1; // float scale / exposure / range multiplier
    inline constexpr uint32_t Channels = 1u << 2; // RGB / R / G / B / A / Luma channel filter
    inline constexpr uint32_t Param = 1u << 3; // integer selector (mip, cascade, bounce)
} // namespace DebugViewControl

// Packed into GpuDebugView::flags; must match kDebugFlag* / kDebugChannel* in shaders/types.slang
namespace DebugViewFlag
{
    inline constexpr uint32_t Edges = 1u << 0;
    inline constexpr uint32_t RemapSigned = 1u << 1;
    inline constexpr uint32_t ChannelShift = 4u;
    inline constexpr uint32_t ChannelMask = 0xfu;
} // namespace DebugViewFlag

enum class DebugViewChannel : uint8_t
{
    Rgb = 0,
    R,
    G,
    B,
    A,
    Luma,
    Count,
};

inline constexpr std::array<const char*, std::to_underlying(DebugViewChannel::Count)> kDebugViewChannelNames = {
    "RGB", "R", "G", "B", "A", "Luminance",
};

[[nodiscard]] constexpr const char* debugViewChannelName(DebugViewChannel channel) noexcept
{
    return kDebugViewChannelNames[std::to_underlying(channel)];
}

struct DebugViewSpec
{
    DebugView id;
    const char* name;
    const char* description;
    DebugViewCategory category;
    DebugViewPass pass;
    uint32_t requiredFeatures;
    uint32_t controls;
    float defaultScale;
    const char* paramLabel;
    uint32_t maxParam;
    bool isImplemented;
};

// Indexed by DebugView; single source of truth for UI, shader dispatch, availability, and overlay
inline constexpr std::array<DebugViewSpec, std::to_underlying(DebugView::Count)> kDebugViews = {{
    // Lit
    {DebugView::Lit, "Lit", "Final rendered output", DebugViewCategory::Lit, DebugViewPass::Main,
     DebugViewFeature::None, DebugViewControl::None, 1.0f, nullptr, 0, true},

    // Geometry
    {DebugView::Meshlets, "Meshlets", "Per-model meshlet IDs (shared across instances)", DebugViewCategory::Geometry,
     DebugViewPass::GeometryDebug, DebugViewFeature::GeometryRaster, DebugViewControl::Edges, 1.0f, nullptr, 0, true},
    {DebugView::Triangles, "Triangles", "Per-triangle IDs within each meshlet", DebugViewCategory::Geometry,
     DebugViewPass::GeometryDebug, DebugViewFeature::GeometryRaster, DebugViewControl::Edges, 1.0f, nullptr, 0, true},
    {DebugView::Primitives, "Primitives", "Per-primitive draw IDs", DebugViewCategory::Geometry,
     DebugViewPass::GeometryDebug, DebugViewFeature::GeometryRaster, DebugViewControl::Edges, 1.0f, nullptr, 0, true},
    {DebugView::NodeInstances, "Node instances", "Per-entity scene node instance IDs", DebugViewCategory::Geometry,
     DebugViewPass::GeometryDebug, DebugViewFeature::GeometryRaster, DebugViewControl::Edges, 1.0f, nullptr, 0, true},

    // Culling
    {DebugView::HiZPyramid, "Hi-Z pyramid", "Hierarchical depth mip used for occlusion culling",
     DebugViewCategory::Culling, DebugViewPass::Culling, DebugViewFeature::Culling,
     DebugViewControl::Scale | DebugViewControl::Param, 1.0f, "Hi-Z mip", 12, true},
    {DebugView::ClusterLod, "Cluster LOD", "Selected cluster LOD level per visible group", DebugViewCategory::Culling,
     DebugViewPass::Culling, DebugViewFeature::Culling, DebugViewControl::Edges, 1.0f, nullptr, 0, false},

    // Material / G-Buffer
    {DebugView::BaseColor, "Base color", "Surface base color / diffuse albedo", DebugViewCategory::Material,
     DebugViewPass::Material, DebugViewFeature::Material, DebugViewControl::Channels, 1.0f, nullptr, 0, true},
    {DebugView::WorldNormals, "World normals", "World-space shading normals", DebugViewCategory::Material,
     DebugViewPass::Material, DebugViewFeature::Material, DebugViewControl::Channels, 1.0f, nullptr, 0, true},
    {DebugView::MetallicRoughness, "Metallic / roughness", "R = occlusion, G = roughness, B = metallic",
     DebugViewCategory::Material, DebugViewPass::Material, DebugViewFeature::Material, DebugViewControl::Channels, 1.0f,
     nullptr, 0, true},
    {DebugView::Emissive, "Emissive", "HDR emissive radiance", DebugViewCategory::Material, DebugViewPass::Material,
     DebugViewFeature::Material, DebugViewControl::Scale | DebugViewControl::Channels, 1.0f, nullptr, 0, true},
    {DebugView::Depth, "Linear depth", "Linear view-space depth scaled by range", DebugViewCategory::Material,
     DebugViewPass::Material, DebugViewFeature::Material, DebugViewControl::Scale, 0.05f, nullptr, 0, true},

    // Ray Tracing
    {DebugView::RtDirect, "RT direct", "Direct ray-traced lighting (RTXDI / ReSTIR)", DebugViewCategory::RayTracing,
     DebugViewPass::RayTracing, DebugViewFeature::RayTracing, DebugViewControl::Scale | DebugViewControl::Channels,
     1.0f, nullptr, 0, true},
    {DebugView::RtIndirect, "RT indirect", "Indirect ray-traced lighting (0=Total, 1=Diff, 2=Spec, 3=SpecHitDist)",
     DebugViewCategory::RayTracing, DebugViewPass::RayTracing, DebugViewFeature::RayTracing,
     DebugViewControl::Scale | DebugViewControl::Channels | DebugViewControl::Param, 1.0f, "Mode", 3, true},
    {DebugView::RtHitDistance, "RT hit distance", "Primary/secondary ray hit distance heatmap",
     DebugViewCategory::RayTracing, DebugViewPass::RayTracing, DebugViewFeature::RayTracing, DebugViewControl::Scale,
     0.1f, nullptr, 0, true},
    {DebugView::RtRayHeatmap, "RT ray heatmap", "Per-pixel ray / traversal cost heatmap", DebugViewCategory::RayTracing,
     DebugViewPass::RayTracing, DebugViewFeature::RayTracing, DebugViewControl::Scale, 1.0f, nullptr, 0, true},
    {DebugView::RtClusters, "RT CLAS / PTLAS", "Ray-traced CLAS cluster and PTLAS partition IDs",
     DebugViewCategory::RayTracing, DebugViewPass::RayTracing, DebugViewFeature::RayTracing, DebugViewControl::Edges,
     1.0f, nullptr, 0, true},

    // Global Illumination
    {DebugView::SharcCache, "SHaRC cache",
     "SHaRC spatial hash cache (0=Radiance, 1=Voxel Grid, 2=Cascade Level, 3=Collisions, 4=Occupancy)",
     DebugViewCategory::Gi, DebugViewPass::Gi, DebugViewFeature::Sharc,
     DebugViewControl::Scale | DebugViewControl::Channels | DebugViewControl::Param, 1.0f, "Mode", 4, true},
    {DebugView::NrcCache, "NRC cache", "Neural radiance cache (0=Direct Cache @ X1, 1=Bounce-1 Query Delta)",
     DebugViewCategory::Gi, DebugViewPass::Gi, DebugViewFeature::Nrc,
     DebugViewControl::Scale | DebugViewControl::Channels | DebugViewControl::Param, 1.0f, "Mode", 1, true},

    // Upscaling / DLSS-RR
    {DebugView::DlssInput, "DLSS-RR input", "Noisy render-resolution color fed to DLSS-RR",
     DebugViewCategory::Upscaling, DebugViewPass::Upscaling, DebugViewFeature::Dlss,
     DebugViewControl::Scale | DebugViewControl::Channels, 1.0f, nullptr, 0, true},
    {DebugView::DlssMotionVectors, "DLSS-RR motion vectors", "Screen-space motion vectors (hue = dir, value = speed)",
     DebugViewCategory::Upscaling, DebugViewPass::Upscaling, DebugViewFeature::Dlss, DebugViewControl::Scale, 16.0f,
     nullptr, 0, true},
    {DebugView::DlssDiffuseAlbedo, "DLSS-RR diffuse albedo", "Diffuse albedo guide buffer",
     DebugViewCategory::Upscaling, DebugViewPass::Upscaling, DebugViewFeature::Dlss, DebugViewControl::Channels, 1.0f,
     nullptr, 0, true},
    {DebugView::DlssSpecularAlbedo, "DLSS-RR specular albedo", "Specular albedo guide buffer",
     DebugViewCategory::Upscaling, DebugViewPass::Upscaling, DebugViewFeature::Dlss, DebugViewControl::Channels, 1.0f,
     nullptr, 0, true},
    {DebugView::DlssNormalsRoughness, "DLSS-RR normals & roughness", "World normals (RGB) and roughness (A) guide",
     DebugViewCategory::Upscaling, DebugViewPass::Upscaling, DebugViewFeature::Dlss, DebugViewControl::Channels, 1.0f,
     nullptr, 0, true},
}};

// guarantees kDebugViews stays in 1:1 order with enum class DebugView
[[nodiscard]] consteval bool validateDebugViewTable()
{
    for (size_t i = 0; i < kDebugViews.size(); ++i) {
        if (std::to_underlying(kDebugViews[i].id) != i) {
            return false;
        }
        if (kDebugViews[i].name == nullptr || kDebugViews[i].description == nullptr) {
            return false;
        }
        if ((kDebugViews[i].controls & DebugViewControl::Param) != 0 && kDebugViews[i].paramLabel == nullptr) {
            return false;
        }
    }
    return true;
}
static_assert(validateDebugViewTable());

[[nodiscard]] constexpr const DebugViewSpec& debugViewSpec(DebugView view) noexcept
{
    const auto idx = std::to_underlying(view);
    return kDebugViews[idx < kDebugViews.size() ? idx : 0];
}

[[nodiscard]] constexpr bool isDebugViewAvailable(DebugView view, uint32_t availableFeatures) noexcept
{
    const DebugViewSpec& spec = debugViewSpec(view);
    return spec.isImplemented && (availableFeatures & spec.requiredFeatures) == spec.requiredFeatures;
}

// Human-readable label for disabled UI tooltips when runtime features are missing
[[nodiscard]] inline std::string debugViewUnavailableReason(DebugView view, uint32_t availableFeatures)
{
    const DebugViewSpec& spec = debugViewSpec(view);
    if (!spec.isImplemented) {
        return "Not implemented yet";
    }
    const uint32_t missing = spec.requiredFeatures & ~availableFeatures;
    if (missing == 0u) {
        return {};
    }
    std::string out = "Requires active subsystem: ";
    bool first = true;
    const auto append = [&](uint32_t bit, const char* label)
    {
        if ((missing & bit) != 0u) {
            if (!first) {
                out += ", ";
            }
            out += label;
            first = false;
        }
    };
    append(DebugViewFeature::GeometryRaster, "Geometry raster");
    append(DebugViewFeature::Culling, "GPU culling");
    append(DebugViewFeature::Material, "Material / G-Buffer");
    append(DebugViewFeature::RayTracing, "Ray tracing");
    append(DebugViewFeature::Sharc, "SHaRC");
    append(DebugViewFeature::Nrc, "NRC");
    append(DebugViewFeature::Dlss, "DLSS-RR");
    return out;
}

// Case-insensitive lookup by view name (spaces/dashes/underscores ignored) for ENGINE_DEBUG_VIEW
[[nodiscard]] inline std::optional<DebugView> findDebugViewByName(std::string_view query)
{
    const auto normalize = [](std::string_view s)
    {
        std::string out;
        out.reserve(s.size());
        for (const unsigned char ch : s) {
            if (std::isalnum(ch) != 0) {
                out.push_back(static_cast<char>(std::tolower(ch)));
            }
        }
        return out;
    };
    const std::string needle = normalize(query);
    if (needle.empty()) {
        return std::nullopt;
    }
    for (const DebugViewSpec& spec : kDebugViews) {
        if (normalize(spec.name) == needle) {
            return spec.id;
        }
    }
    return std::nullopt;
}

// Linked mesh + fragment shader pair the main raster pass uses
enum class RasterVariant : uint32_t
{
    Lit = 0,
    GeometryDebug,
    Count,
};

inline constexpr size_t kRasterVariantCount = std::to_underlying(RasterVariant::Count);

[[nodiscard]] constexpr RasterVariant rasterVariantFor(DebugView view) noexcept
{
    return debugViewSpec(view).pass == DebugViewPass::GeometryDebug ? RasterVariant::GeometryDebug : RasterVariant::Lit;
}

struct DebugViewSettings
{
    DebugView view = DebugView::Lit;
    bool showEdges = false;
    DebugViewChannel channel = DebugViewChannel::Rgb;
    float scale = 1.0f;
    uint32_t param = 0;

    void select(DebugView next) noexcept
    {
        if (next == view) {
            return;
        }
        view = next;
        const DebugViewSpec& spec = debugViewSpec(next);
        scale = spec.defaultScale;
        param = 0;
        channel = DebugViewChannel::Rgb;
    }

    void resetToLit() noexcept { select(DebugView::Lit); }

    // Clamps back to Lit if the active view's subsystem was disabled at runtime
    void sanitize(uint32_t availableFeatures) noexcept
    {
        if (!isDebugViewAvailable(view, availableFeatures)) {
            resetToLit();
            return;
        }
        const DebugViewSpec& spec = debugViewSpec(view);
        if ((spec.controls & DebugViewControl::Param) != 0u) {
            param = std::min(param, spec.maxParam);
        } else {
            param = 0;
        }
    }

    [[nodiscard]] RasterVariant rasterVariant() const noexcept { return rasterVariantFor(view); }
    [[nodiscard]] DebugViewPass activePass() const noexcept { return debugViewSpec(view).pass; }

    [[nodiscard]] GpuDebugView packGpu() const noexcept
    {
        const DebugViewSpec& spec = debugViewSpec(view);
        uint32_t flags = 0u;
        if (showEdges && (spec.controls & DebugViewControl::Edges) != 0u) {
            flags |= DebugViewFlag::Edges;
        }
        if ((spec.controls & DebugViewControl::Channels) != 0u) {
            flags |= (std::to_underlying(channel) & DebugViewFlag::ChannelMask) << DebugViewFlag::ChannelShift;
        }
        return GpuDebugView{
            .mode = std::to_underlying(view),
            .flags = flags,
            .scale = (spec.controls & DebugViewControl::Scale) != 0u ? scale : 1.0f,
            .param = (spec.controls & DebugViewControl::Param) != 0u ? std::min(param, spec.maxParam) : 0u,
        };
    }
};
