#pragma once

#include "types.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <format>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

// Shared material table. Rows are deduplicated by value across every loaded model and refcounted by the models that
// reference them. Ids are absolute GPU rows and never shift: a freed row's slot is reused by the next new material.
// Row 0 is the default material, permanent and not refcounted.
class MaterialStore
{
public:
    struct MaterialInfo
    {
        std::string name;
        GpuMaterial material;
        MaterialPbrExtension extension;
        // sparse row in PbrExtBuffer; kNoneIndex when !hasGpuExtension(extension)
        uint32_t extensionId = kNoneIndex;
        // models holding the row; the row is freed when this reaches 0
        uint32_t refCount = 0;
        // loads answered by this row after it was created: add() dedup and model instancing
        uint32_t dedupHits = 0;
        bool isFree = false;
    };

    // indexed by row id; free rows keep their slot until reused
    std::vector<MaterialInfo> infos;
    // rows created since the last flush; their GPU slot still holds stale data
    std::vector<uint32_t> dirtyRows;
    uint32_t cacheHits = 0;
    uint32_t cacheMisses = 0;

    MaterialStore()
    {
        infos.push_back({.name = "engine:default", .material = {}, .extension = {}});
        dirtyRows.push_back(kDefaultId);
        lookup.emplace(materialHash(infos[kDefaultId].material), kDefaultId);
    }

    [[nodiscard]] uint32_t defaultMaterialId() const noexcept { return kDefaultId; }

    // starts collecting the rows the next model references
    void beginModel() { loadRows.clear(); }

    uint32_t add(const GpuMaterial& material, const MaterialPbrExtension& ext = {}, std::string_view name = {})
    {
        const size_t hash = materialHash(material);
        const auto [first, last] = lookup.equal_range(hash);
        for (auto it = first; it != last; ++it) {
            MaterialInfo& info = infos[it->second];
            if (info.material == material && info.extension == ext) {
                ++cacheHits;
                ++info.dedupHits;
                noteLoadRow(it->second);
                return it->second;
            }
        }

        uint32_t id = static_cast<uint32_t>(infos.size());
        if (freeRows.empty()) {
            infos.emplace_back();
        } else {
            id = freeRows.back();
            freeRows.pop_back();
        }
        uint32_t extId = kNoneIndex;
        if (hasGpuExtension(ext)) {
            if (freeExtensionRows.empty()) {
                extId = extensionTableSize++;
            } else {
                extId = freeExtensionRows.back();
                freeExtensionRows.pop_back();
            }
        }
        infos[id] = {.name = std::string(name), .material = material, .extension = ext, .extensionId = extId};
        lookup.emplace(hash, id);
        dirtyRows.push_back(id);
        ++cacheMisses;
        noteLoadRow(id);
        return id;
    }

    // GPU table rows, free slots included
    [[nodiscard]] uint32_t size() const noexcept { return static_cast<uint32_t>(infos.size()); }
    [[nodiscard]] uint32_t liveCount() const noexcept
    {
        return size() - static_cast<uint32_t>(freeRows.size()) - pendingFreeRows;
    }
    [[nodiscard]] uint32_t liveExtensionCount() const noexcept
    {
        return extensionTableSize - static_cast<uint32_t>(freeExtensionRows.size()) - pendingFreeExtRows;
    }

    // the model being flushed takes one reference to every row its load touched; returns those rows
    [[nodiscard]] std::vector<uint32_t> commitModel()
    {
        retain(loadRows);
        return std::exchange(loadRows, {});
    }

    // failed load: rows only it created were never uploaded to GPU, so return them directly to the free lists
    void discardModel()
    {
        RetiredRows retired;
        for (const uint32_t id : loadRows) {
            if (id != kDefaultId && infos[id].refCount == 0 && !infos[id].isFree) {
                retireRow(id, retired);
            }
        }
        reclaimRetired(retired.materialRows, retired.extensionRows);
        loadRows.clear();
        std::erase_if(dirtyRows, [this](uint32_t id) { return infos[id].isFree; });
    }

    // cached model instanced: its rows are reused without passing through add()
    void noteReuse(std::span<const uint32_t> rows)
    {
        for (const uint32_t id : rows) {
            if (id != kDefaultId) {
                ++cacheHits;
                ++infos[id].dedupHits;
            }
        }
    }

    void retain(std::span<const uint32_t> rows)
    {
        for (const uint32_t id : rows) {
            if (id != kDefaultId) {
                ++infos[id].refCount;
            }
        }
    }

    struct RetiredRows
    {
        std::vector<uint32_t> materialRows;
        std::vector<uint32_t> extensionRows;
        [[nodiscard]] bool empty() const noexcept { return materialRows.empty() && extensionRows.empty(); }
    };

    // Unlinks zero-refcount rows from deduplication without returning their ReBAR slots to active free lists yet.
    // Call reclaimRetired() once frames referencing those rows have finished on the GPU (M7.1 / R5).
    [[nodiscard]] RetiredRows releaseDeferred(std::span<const uint32_t> rows)
    {
        for (const uint32_t id : rows) {
            if (id != kDefaultId && (id >= infos.size() || infos[id].refCount == 0)) {
                throw std::logic_error(std::format("MaterialStore::release: row {} is not held", id));
            }
        }
        RetiredRows retired;
        for (const uint32_t id : rows) {
            if (id == kDefaultId) {
                continue;
            }
            if (--infos[id].refCount == 0) {
                retireRow(id, retired);
            }
        }
        return retired;
    }

    // Returns retired row indices to active free lists after their GPU timeline completes.
    void reclaimRetired(std::span<const uint32_t> materialRows, std::span<const uint32_t> extensionRows) noexcept
    {
        for (const uint32_t id : materialRows) {
            freeRows.push_back(id);
        }
        for (const uint32_t extId : extensionRows) {
            freeExtensionRows.push_back(extId);
        }
        pendingFreeRows -= static_cast<uint32_t>(materialRows.size());
        pendingFreeExtRows -= static_cast<uint32_t>(extensionRows.size());
    }

    // Immediate release when GPU is idle.
    void release(std::span<const uint32_t> rows)
    {
        const RetiredRows retired = releaseDeferred(rows);
        reclaimRetired(retired.materialRows, retired.extensionRows);
    }

private:
    static constexpr uint32_t kDefaultId = 0;

    // buckets by the fields that differ most between materials; equality decides
    [[nodiscard]] static size_t materialHash(const GpuMaterial& material) noexcept
    {
        size_t hash = 0;
        const auto mix = [&hash](uint32_t value) { hash = (hash ^ value) * 0x100000001b3ull; };
        const auto mixFloat = [&mix](float value) { mix(std::bit_cast<uint32_t>(value == 0.0f ? 0.0f : value)); };
        mix(material.baseColorTex);
        mix(material.normalTex);
        mix(material.metalRoughTex);
        mix(material.flags);
        mixFloat(material.baseColorFactor.r);
        mixFloat(material.baseColorFactor.g);
        mixFloat(material.baseColorFactor.b);
        mixFloat(material.roughnessFactor);
        return hash;
    }

    void noteLoadRow(uint32_t id)
    {
        if (std::ranges::find(loadRows, id) == loadRows.end()) {
            loadRows.push_back(id);
        }
    }

    void retireRow(uint32_t id, RetiredRows& retired)
    {
        const auto [first, last] = lookup.equal_range(materialHash(infos[id].material));
        for (auto it = first; it != last; ++it) {
            if (it->second == id) {
                lookup.erase(it);
                break;
            }
        }
        if (infos[id].extensionId != kNoneIndex) {
            retired.extensionRows.push_back(infos[id].extensionId);
            ++pendingFreeExtRows;
        }
        infos[id] = {.name = {},
                     .material = {},
                     .extension = {},
                     .extensionId = kNoneIndex,
                     .refCount = 0,
                     .dedupHits = 0,
                     .isFree = true};
        retired.materialRows.push_back(id);
        ++pendingFreeRows;
    }

    std::unordered_multimap<size_t, uint32_t> lookup;
    std::vector<uint32_t> freeRows;
    std::vector<uint32_t> freeExtensionRows;
    uint32_t pendingFreeRows = 0;
    uint32_t pendingFreeExtRows = 0;
    uint32_t extensionTableSize = 0;
    // distinct rows add() returned since beginModel
    std::vector<uint32_t> loadRows;
};
