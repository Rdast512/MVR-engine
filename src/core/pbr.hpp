#pragma once

#include "../util/vk_utils.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <glm/glm.hpp>
#include <vulkan/vulkan_raii.hpp>

class MaterialStore;

inline constexpr uint32_t kNoneIndex = ~0u;
inline constexpr uint32_t kMaterialUvSlotCount = 5;

namespace GpuMaterialFlag
{
    inline constexpr uint32_t AlphaOpaque = 0;
    inline constexpr uint32_t AlphaMask = 1;
    inline constexpr uint32_t AlphaBlend = 2;
    inline constexpr uint32_t AlphaModeMask = 3u;
    inline constexpr uint32_t DoubleSided = 1u << 2;
    inline constexpr uint32_t Unlit = 1u << 3;
    // KHR_materials_pbrSpecularGlossiness: base-color slot holds diffuse, metal-rough slot specular-glossiness
    inline constexpr uint32_t SpecularGlossiness = 1u << 4;
} // namespace GpuMaterialFlag

// Compact core GPU PBR material row (128 B, 2 cache lines; mirrors shaders/types.slang GpuMaterial).
// MaterialStore keeps authored values; packMaterial folds emissiveStrength and writes extensionIndex before upload.
struct alignas(16) GpuMaterial
{
    glm::vec4 baseColorFactor{1.0f, 1.0f, 1.0f, 1.0f};
    glm::vec3 emissiveFactor{0.0f};
    float metallicFactor = 1.0f;
    float roughnessFactor = 1.0f;
    float normalScale = 1.0f;
    float occlusionStrength = 1.0f;
    float alphaCutoff = 0.5f;
    uint32_t flags = 0;

    uint32_t baseColorTex = kNoneIndex;
    uint32_t metalRoughTex = kNoneIndex;
    uint32_t normalTex = kNoneIndex;
    uint32_t occlusionTex = kNoneIndex;
    uint32_t emissiveTex = kNoneIndex;

    uint32_t baseColorSamp = kNoneIndex;
    uint32_t metalRoughSamp = kNoneIndex;
    uint32_t normalSamp = kNoneIndex;
    uint32_t occlusionSamp = kNoneIndex;
    uint32_t emissiveSamp = kNoneIndex;

    uint8_t baseColorUv = 0;
    uint8_t metalRoughUv = 0;
    uint8_t normalUv = 0;
    uint8_t occlusionUv = 0;
    uint8_t emissiveUv = 0;
    uint8_t pad0 = 0;
    uint8_t pad1 = 0;
    uint8_t pad2 = 0;

    // read only under GpuMaterialFlag::SpecularGlossiness
    glm::vec3 specularFactor{1.0f};
    float glossinessFactor = 1.0f;
    // sparse row in GpuFrameRoot.pbrExtensions; kNoneIndex when no extensions or UV transforms are present
    uint32_t extensionIndex = kNoneIndex;
    std::array<uint32_t, 2> pad3{};

    bool operator==(const GpuMaterial&) const = default;
};
static_assert(sizeof(GpuMaterial) == 128);
static_assert(offsetof(GpuMaterial, baseColorFactor) == 0);
static_assert(offsetof(GpuMaterial, emissiveFactor) == 16);
static_assert(offsetof(GpuMaterial, metallicFactor) == 28);
static_assert(offsetof(GpuMaterial, flags) == 48);
static_assert(offsetof(GpuMaterial, baseColorTex) == 52);
static_assert(offsetof(GpuMaterial, baseColorSamp) == 72);
static_assert(offsetof(GpuMaterial, baseColorUv) == 92);
static_assert(offsetof(GpuMaterial, emissiveUv) == 96);
static_assert(offsetof(GpuMaterial, specularFactor) == 100);
static_assert(offsetof(GpuMaterial, glossinessFactor) == 112);
static_assert(offsetof(GpuMaterial, extensionIndex) == 116);

// CPU authoring form of KHR_texture_transform and KHR PBR-next material extensions.
struct MaterialUvTransform
{
    glm::vec2 offset{0.0f, 0.0f};
    glm::vec2 scale{1.0f, 1.0f};
    float rotation = 0.0f;

    bool operator==(const MaterialUvTransform&) const = default;
};

struct MaterialTextureRef
{
    uint32_t tex = kNoneIndex;
    uint32_t samp = kNoneIndex;
    uint8_t uv = 0;
    float normalScale = 1.0f;
    MaterialUvTransform uvXform{};

    bool operator==(const MaterialTextureRef&) const = default;
};

namespace MaterialExtFlag
{
    inline constexpr uint32_t Unlit = 1u << 0;
    inline constexpr uint32_t Clearcoat = 1u << 1;
    inline constexpr uint32_t Sheen = 1u << 2;
    inline constexpr uint32_t Transmission = 1u << 3;
    inline constexpr uint32_t Volume = 1u << 4;
    inline constexpr uint32_t Ior = 1u << 5;
    inline constexpr uint32_t Specular = 1u << 6;
    inline constexpr uint32_t Iridescence = 1u << 7;
    inline constexpr uint32_t Anisotropy = 1u << 8;
    inline constexpr uint32_t EmissiveStrength = 1u << 9;
    inline constexpr uint32_t Dispersion = 1u << 10;
    inline constexpr uint32_t DiffuseTransmission = 1u << 11;
    // packed GPU-only bits: non-identity KHR_texture_transform per core GpuMaterialExtension::uvMatrices slot
    inline constexpr uint32_t UvTransformBaseColor = 1u << 12;
    inline constexpr uint32_t UvTransformMetalRough = 1u << 13;
    inline constexpr uint32_t UvTransformNormal = 1u << 14;
    inline constexpr uint32_t UvTransformOcclusion = 1u << 15;
    inline constexpr uint32_t UvTransformEmissive = 1u << 16;
} // namespace MaterialExtFlag

struct MaterialPbrExtension
{
    uint32_t flags = 0;

    MaterialUvTransform baseColorUv{};
    MaterialUvTransform metalRoughUv{};
    MaterialUvTransform normalUv{};
    MaterialUvTransform occlusionUv{};
    MaterialUvTransform emissiveUv{};

    float ior = 1.5f;
    float emissiveStrength = 1.0f;
    float dispersion = 0.0f;

    float specularFactor = 1.0f;
    glm::vec3 specularColorFactor{1.0f};
    MaterialTextureRef specular;
    MaterialTextureRef specularColor;

    float clearcoatFactor = 0.0f;
    float clearcoatRoughnessFactor = 0.0f;
    MaterialTextureRef clearcoat;
    MaterialTextureRef clearcoatRoughness;
    MaterialTextureRef clearcoatNormal;

    glm::vec3 sheenColorFactor{0.0f};
    float sheenRoughnessFactor = 0.0f;
    MaterialTextureRef sheenColor;
    MaterialTextureRef sheenRoughness;

    float transmissionFactor = 0.0f;
    MaterialTextureRef transmission;

    float thicknessFactor = 0.0f;
    float attenuationDistance = 0.0f; // 0 = infinite
    glm::vec3 attenuationColor{1.0f};
    MaterialTextureRef thickness;

    float iridescenceFactor = 0.0f;
    float iridescenceIor = 1.3f;
    float iridescenceThicknessMin = 100.0f;
    float iridescenceThicknessMax = 400.0f;
    MaterialTextureRef iridescence;
    MaterialTextureRef iridescenceThickness;

    float anisotropyStrength = 0.0f;
    float anisotropyRotation = 0.0f;
    MaterialTextureRef anisotropy;

    float diffuseTransmissionFactor = 0.0f;
    glm::vec3 diffuseTransmissionColorFactor{1.0f};
    MaterialTextureRef diffuseTransmission;
    MaterialTextureRef diffuseTransmissionColor;

    bool operator==(const MaterialPbrExtension&) const = default;
};

// Rows of M = T * R * S: uv' = M * (uv, 1); gradients use the 2x2 linear part.
struct GpuUvMatrix
{
    glm::vec3 row0{1.0f, 0.0f, 0.0f};
    glm::vec3 row1{0.0f, 1.0f, 0.0f};

    bool operator==(const GpuUvMatrix&) const = default;
};
static_assert(sizeof(GpuUvMatrix) == 24);
static_assert(offsetof(GpuUvMatrix, row1) == 12);

// GpuTextureRef::uvAndFlags bit layout: low 8 bits hold UV set, bit 8 marks a non-identity uvMatrix.
inline constexpr uint32_t kTextureRefUvMask = 0xffu;
inline constexpr uint32_t kTextureRefFlagUvTransform = 1u << 8;

struct GpuTextureRef
{
    uint32_t tex = kNoneIndex;
    uint32_t samp = kNoneIndex;
    uint32_t uvAndFlags = 0;
    GpuUvMatrix uvMatrix{};
};
static_assert(sizeof(GpuTextureRef) == 36);
static_assert(offsetof(GpuTextureRef, uvMatrix) == 12);

// Sparse GPU extension row (752 B, 16 B aligned; mirrors shaders/types.slang GpuMaterialExtension).
// Allocated only for materials where hasGpuExtension() is true; indexed by GpuMaterial::extensionIndex.
struct alignas(16) GpuMaterialExtension
{
    uint32_t flags = 0;
    float ior = 1.5f;
    float dispersion = 0.0f;
    float specularFactor = 1.0f;

    glm::vec3 specularColorFactor{1.0f};
    float clearcoatFactor = 0.0f;

    float clearcoatRoughnessFactor = 0.0f;
    float clearcoatNormalScale = 1.0f;
    float sheenRoughnessFactor = 0.0f;
    float transmissionFactor = 0.0f;

    glm::vec3 sheenColorFactor{0.0f};
    float thicknessFactor = 0.0f;

    glm::vec3 attenuationColor{1.0f};
    float attenuationDistance = 0.0f; // 0 = infinite

    float iridescenceFactor = 0.0f;
    float iridescenceIor = 1.3f;
    float iridescenceThicknessMin = 100.0f;
    float iridescenceThicknessMax = 400.0f;

    glm::vec3 diffuseTransmissionColorFactor{1.0f};
    float diffuseTransmissionFactor = 0.0f;

    float anisotropyStrength = 0.0f;
    float anisotropyRotation = 0.0f;

    // base color, metal-rough, normal, occlusion, emissive; valid when its MaterialExtFlag::UvTransform* bit is set
    std::array<GpuUvMatrix, kMaterialUvSlotCount> uvMatrices{};

    GpuTextureRef specular;
    GpuTextureRef specularColor;
    GpuTextureRef clearcoat;
    GpuTextureRef clearcoatRoughness;
    GpuTextureRef clearcoatNormal;
    GpuTextureRef sheenColor;
    GpuTextureRef sheenRoughness;
    GpuTextureRef transmission;
    GpuTextureRef thickness;
    GpuTextureRef iridescence;
    GpuTextureRef iridescenceThickness;
    GpuTextureRef anisotropy;
    GpuTextureRef diffuseTransmission;
    GpuTextureRef diffuseTransmissionColor;

    std::array<uint32_t, 2> pad0{};
};
static_assert(sizeof(GpuMaterialExtension) == 752);
static_assert(offsetof(GpuMaterialExtension, specularColorFactor) == 16);
static_assert(offsetof(GpuMaterialExtension, sheenColorFactor) == 48);
static_assert(offsetof(GpuMaterialExtension, attenuationColor) == 64);
static_assert(offsetof(GpuMaterialExtension, iridescenceFactor) == 80);
static_assert(offsetof(GpuMaterialExtension, diffuseTransmissionColorFactor) == 96);
static_assert(offsetof(GpuMaterialExtension, anisotropyStrength) == 112);
static_assert(offsetof(GpuMaterialExtension, uvMatrices) == 120);
static_assert(offsetof(GpuMaterialExtension, specular) == 240);
static_assert(offsetof(GpuMaterialExtension, clearcoat) == 312);
static_assert(offsetof(GpuMaterialExtension, sheenColor) == 420);
static_assert(offsetof(GpuMaterialExtension, transmission) == 492);
static_assert(offsetof(GpuMaterialExtension, iridescence) == 564);
static_assert(offsetof(GpuMaterialExtension, anisotropy) == 636);
static_assert(offsetof(GpuMaterialExtension, diffuseTransmission) == 672);

// One contiguous span of packed rows within a PackedMaterialBatch.
struct MaterialRowRun
{
    uint32_t firstRow = 0;
    uint32_t rowCount = 0;
    uint32_t packedOffset = 0;
};

// Sorted, deduplicated dirty rows packed into GPU form and grouped into contiguous copy runs.
struct PackedMaterialBatch
{
    std::vector<GpuMaterial> materials;
    std::vector<MaterialRowRun> materialRuns;
    std::vector<GpuMaterialExtension> extensions;
    std::vector<MaterialRowRun> extensionRuns;

    [[nodiscard]] bool empty() const noexcept { return materialRuns.empty() && extensionRuns.empty(); }
};

// True when ext carries data not already folded into GpuMaterial (Unlit and EmissiveStrength live in GpuMaterial).
[[nodiscard]] bool hasGpuExtension(const MaterialPbrExtension& ext) noexcept;

// M = T * R * S with v growing down (Khronos KHR_texture_transform convention).
[[nodiscard]] GpuUvMatrix packUvMatrix(const MaterialUvTransform& uv) noexcept;
[[nodiscard]] GpuTextureRef packTextureRef(const MaterialTextureRef& ref) noexcept;
[[nodiscard]] GpuMaterial packMaterial(GpuMaterial material, const MaterialPbrExtension& ext,
                                       uint32_t extensionIndex) noexcept;
[[nodiscard]] GpuMaterialExtension packMaterialExtension(const MaterialPbrExtension& ext) noexcept;

// Packs dirty rows from MaterialStore into GPU-ready contiguous copy runs for Materials and sparse PbrExt buffers.
[[nodiscard]] PackedMaterialBatch packMaterialBatch(const MaterialStore& store, std::span<const uint32_t> dirtyRows);

// Direct ReBAR VRAM write for material and sparse extension batches (zero staging, zero submit).
// Caller guarantees in-flight frames are not reading overwritten rows.
void writeMaterialBatchDirect(const GpuBuffer& materialBuffer, const GpuBuffer& extensionBuffer,
                              const PackedMaterialBatch& batch);

// Non-blocking staged upload for async/streaming queues: records copies into an already-begun cmd and returns the
// StagingBuffer for the caller to retire once the submission's timeline semaphore signals.
[[nodiscard]] StagingBuffer recordMaterialBatchUploads(const vk::raii::Device& device, VmaAllocator allocator,
                                                       const std::vector<uint32_t>& queueFamilyIndices,
                                                       const vk::raii::CommandBuffer& cmd, vk::Buffer materialBuffer,
                                                       vk::Buffer extensionBuffer, const PackedMaterialBatch& batch);
