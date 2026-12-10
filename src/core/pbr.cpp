#include "pbr.hpp"

#include "material_store.hpp"
#include "util/vk_tracy.hpp"

#include <algorithm>
#include <cmath>
#include <ranges>
#include <utility>

namespace
{
    void buildRowRuns(std::span<const uint32_t> sortedRowIds, std::vector<MaterialRowRun>& outRuns)
    {
        for (size_t first = 0; first < sortedRowIds.size();) {
            size_t last = first + 1;
            while (last < sortedRowIds.size() && sortedRowIds[last] == sortedRowIds[last - 1] + 1) {
                ++last;
            }
            outRuns.push_back(MaterialRowRun{
                .firstRow = sortedRowIds[first],
                .rowCount = static_cast<uint32_t>(last - first),
                .packedOffset = static_cast<uint32_t>(first),
            });
            first = last;
        }
    }
} // namespace

bool hasGpuExtension(const MaterialPbrExtension& ext) noexcept
{
    constexpr uint32_t kFoldedCoreFlags = MaterialExtFlag::Unlit | MaterialExtFlag::EmissiveStrength;
    if ((ext.flags & ~kFoldedCoreFlags) != 0) {
        return true;
    }
    const MaterialUvTransform identity{};
    return ext.baseColorUv != identity || ext.metalRoughUv != identity || ext.normalUv != identity ||
        ext.occlusionUv != identity || ext.emissiveUv != identity;
}

GpuUvMatrix packUvMatrix(const MaterialUvTransform& uv) noexcept
{
    const float c = std::cos(uv.rotation);
    const float s = std::sin(uv.rotation);
    return {.row0 = {c * uv.scale.x, s * uv.scale.y, uv.offset.x},
            .row1 = {-s * uv.scale.x, c * uv.scale.y, uv.offset.y}};
}

GpuTextureRef packTextureRef(const MaterialTextureRef& ref) noexcept
{
    const bool hasTransform = ref.uvXform != MaterialUvTransform{};
    return {.tex = ref.tex,
            .samp = ref.samp,
            .uvAndFlags =
                static_cast<uint32_t>(ref.uv & kTextureRefUvMask) | (hasTransform ? kTextureRefFlagUvTransform : 0u),
            .uvMatrix = hasTransform ? packUvMatrix(ref.uvXform) : GpuUvMatrix{}};
}

GpuMaterial packMaterial(GpuMaterial material, const MaterialPbrExtension& ext, uint32_t extensionIndex) noexcept
{
    material.emissiveFactor *= ext.emissiveStrength;
    material.extensionIndex = extensionIndex;
    return material;
}

GpuMaterialExtension packMaterialExtension(const MaterialPbrExtension& ext) noexcept
{
    GpuMaterialExtension packed{
        .flags = ext.flags,
        .ior = ext.ior,
        .dispersion = ext.dispersion,
        .specularFactor = ext.specularFactor,
        .specularColorFactor = ext.specularColorFactor,
        .clearcoatFactor = ext.clearcoatFactor,
        .clearcoatRoughnessFactor = ext.clearcoatRoughnessFactor,
        .clearcoatNormalScale = ext.clearcoatNormal.normalScale,
        .sheenRoughnessFactor = ext.sheenRoughnessFactor,
        .transmissionFactor = ext.transmissionFactor,
        .sheenColorFactor = ext.sheenColorFactor,
        .thicknessFactor = ext.thicknessFactor,
        .attenuationColor = ext.attenuationColor,
        .attenuationDistance = ext.attenuationDistance,
        .iridescenceFactor = ext.iridescenceFactor,
        .iridescenceIor = ext.iridescenceIor,
        .iridescenceThicknessMin = ext.iridescenceThicknessMin,
        .iridescenceThicknessMax = ext.iridescenceThicknessMax,
        .diffuseTransmissionColorFactor = ext.diffuseTransmissionColorFactor,
        .diffuseTransmissionFactor = ext.diffuseTransmissionFactor,
        .anisotropyStrength = ext.anisotropyStrength,
        .anisotropyRotation = ext.anisotropyRotation,
        .uvMatrices = {},
        .specular = packTextureRef(ext.specular),
        .specularColor = packTextureRef(ext.specularColor),
        .clearcoat = packTextureRef(ext.clearcoat),
        .clearcoatRoughness = packTextureRef(ext.clearcoatRoughness),
        .clearcoatNormal = packTextureRef(ext.clearcoatNormal),
        .sheenColor = packTextureRef(ext.sheenColor),
        .sheenRoughness = packTextureRef(ext.sheenRoughness),
        .transmission = packTextureRef(ext.transmission),
        .thickness = packTextureRef(ext.thickness),
        .iridescence = packTextureRef(ext.iridescence),
        .iridescenceThickness = packTextureRef(ext.iridescenceThickness),
        .anisotropy = packTextureRef(ext.anisotropy),
        .diffuseTransmission = packTextureRef(ext.diffuseTransmission),
        .diffuseTransmissionColor = packTextureRef(ext.diffuseTransmissionColor),
        .pad0 = {},
    };

    const std::array<MaterialUvTransform, kMaterialUvSlotCount> transforms = {
        ext.baseColorUv, ext.metalRoughUv, ext.normalUv, ext.occlusionUv, ext.emissiveUv};
    for (uint32_t slot = 0; slot < kMaterialUvSlotCount; ++slot) {
        if (transforms[slot] != MaterialUvTransform{}) {
            packed.uvMatrices[slot] = packUvMatrix(transforms[slot]);
            packed.flags |= MaterialExtFlag::UvTransformBaseColor << slot;
        }
    }
    return packed;
}

PackedMaterialBatch packMaterialBatch(const MaterialStore& store, std::span<const uint32_t> dirtyRows)
{
    ZoneScopedN("packMaterialBatch");
    PackedMaterialBatch batch;
    if (dirtyRows.empty()) {
        return batch;
    }

    std::vector<uint32_t> rowIds(dirtyRows.begin(), dirtyRows.end());
    std::ranges::sort(rowIds);
    // deduplicate so no two copy regions overwrite the same GPU row without a barrier
    const auto [uniqueEnd, end] = std::ranges::unique(rowIds);
    rowIds.erase(uniqueEnd, end);

    std::vector<std::pair<uint32_t, uint32_t>> extRows; // {extensionId, materialRowId}
    batch.materials.reserve(rowIds.size());
    for (const uint32_t id : rowIds) {
        const MaterialStore::MaterialInfo& info = store.infos[id];
        batch.materials.push_back(packMaterial(info.material, info.extension, info.extensionId));
        if (info.extensionId != kNoneIndex) {
            extRows.emplace_back(info.extensionId, id);
        }
    }
    buildRowRuns(rowIds, batch.materialRuns);

    if (!extRows.empty()) {
        std::ranges::sort(extRows, {}, &std::pair<uint32_t, uint32_t>::first);
        std::vector<uint32_t> extIds;
        extIds.reserve(extRows.size());
        batch.extensions.reserve(extRows.size());
        for (const auto& [extId, matId] : extRows) {
            extIds.push_back(extId);
            batch.extensions.push_back(packMaterialExtension(store.infos[matId].extension));
        }
        buildRowRuns(extIds, batch.extensionRuns);
    }
    return batch;
}

void writeMaterialBatchDirect(const GpuBuffer& materialBuffer, const GpuBuffer& extensionBuffer,
                              const PackedMaterialBatch& batch)
{
    ZoneScopedN("writeMaterialBatchDirect");
    if (batch.empty()) {
        return;
    }
    const std::span<const GpuMaterial> materials(batch.materials);
    for (const MaterialRowRun& run : batch.materialRuns) {
        writeGpuBufferDirect(materialBuffer, static_cast<vk::DeviceSize>(run.firstRow) * sizeof(GpuMaterial),
                             std::as_bytes(materials.subspan(run.packedOffset, run.rowCount)));
    }
    const std::span<const GpuMaterialExtension> extensions(batch.extensions);
    for (const MaterialRowRun& run : batch.extensionRuns) {
        writeGpuBufferDirect(extensionBuffer, static_cast<vk::DeviceSize>(run.firstRow) * sizeof(GpuMaterialExtension),
                             std::as_bytes(extensions.subspan(run.packedOffset, run.rowCount)));
    }
}

StagingBuffer recordMaterialBatchUploads(const vk::raii::Device& device, VmaAllocator allocator,
                                         const std::vector<uint32_t>& queueFamilyIndices,
                                         const vk::raii::CommandBuffer& cmd, vk::Buffer materialBuffer,
                                         vk::Buffer extensionBuffer, const PackedMaterialBatch& batch)
{
    ZoneScopedN("recordMaterialBatchUploads");
    if (batch.empty()) {
        return {};
    }
    const std::span<const GpuMaterial> materials(batch.materials);
    const std::span<const GpuMaterialExtension> extensions(batch.extensions);
    std::vector<BufferCopyWrite> writes;
    writes.reserve(batch.materialRuns.size() + batch.extensionRuns.size());
    if (materialBuffer) {
        for (const MaterialRowRun& run : batch.materialRuns) {
            writes.push_back(BufferCopyWrite{
                .dstBuffer = materialBuffer,
                .dstOffset = static_cast<vk::DeviceSize>(run.firstRow) * sizeof(GpuMaterial),
                .bytes = std::as_bytes(materials.subspan(run.packedOffset, run.rowCount)),
            });
        }
    }
    if (extensionBuffer) {
        for (const MaterialRowRun& run : batch.extensionRuns) {
            writes.push_back(BufferCopyWrite{
                .dstBuffer = extensionBuffer,
                .dstOffset = static_cast<vk::DeviceSize>(run.firstRow) * sizeof(GpuMaterialExtension),
                .bytes = std::as_bytes(extensions.subspan(run.packedOffset, run.rowCount)),
            });
        }
    }
    return recordStagedCopies(device, allocator, queueFamilyIndices, cmd, writes, "MaterialStaging");
}
