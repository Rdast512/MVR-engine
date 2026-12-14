#pragma once
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include "geometry_store.hpp"
#include "light_store.hpp"
#include "material_store.hpp"
#include "object_storage.hpp"
#include "texture_manager.hpp"
#include "types.hpp"


namespace tf
{
    class Executor;
}

// Self-contained CPU-only glTF parse + spatial meshlet output produced off the main thread (M7.4).
// All texture, sampler, and material indices are model-local (0-based or kNoneIndex).
struct CpuLoadedGltfModel
{
    std::filesystem::path resolvedPath;
    GeometryStore geometryStore;
    MaterialStore materialStore;
    LightStore lightStore;
    std::vector<SamplerOmmParams> samplers;
    std::vector<CacheTextureSource> textureSources;
    MeshletDraw unionMeshletDraw{};
};

class AssetsLoader
{
public:
    explicit AssetsLoader(ObjectStorage& objectStorage, TextureManager& textureManager, GeometryStore& geometryStore,
                          MaterialStore& materialStore, LightStore& lightStore);
    ~AssetsLoader() = default;

    // Load a model into CPU mesh vectors and create a SoA entity in objectStorage.
    // nullopt on failure; flush the scratch to the GPU before the next load (one model per flush).
    [[nodiscard]] std::optional<EntityId> loadModel(std::string modelPath, glm::vec3 xyz);
    // Thread-safe pure-CPU glTF loader (parse, shading attributes, spatial meshlets, vertex fetch opt);
    // never touches TextureManager or Scene. Uses executor->corun() when invoked inside a Taskflow worker.
    [[nodiscard]] static std::optional<CpuLoadedGltfModel> loadGltfCpuOnly(const std::filesystem::path& resolvedPath,
                                                                           tf::Executor* executor = nullptr);
    // model file a folder pack or file path loads; also the model cache key. nullopt when the folder has none
    [[nodiscard]] static std::optional<std::filesystem::path> resolveModelPath(const std::filesystem::path& modelPath);

    ObjectStorage& objectStorage;
    TextureManager& textureManager;
    GeometryStore& geometryStore;
    MaterialStore& materialStore;
    LightStore& lightStore;

private:
    [[nodiscard]] std::optional<EntityId> loadGltfModel(const std::string& modelPath, glm::vec3 xyz);
};
