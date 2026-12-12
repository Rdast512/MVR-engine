#pragma once

#include <vulkan/vulkan_raii.hpp>
#include "../core/types.hpp"
#include "debug_view.hpp"

#include <array>
#include <string_view>

// linked mesh + fragment VK_EXT_shader_object pairs, one per RasterVariant; all raster state is dynamic
class ShaderObjects
{
public:
    ShaderObjects(const vk::raii::Device& device, vk::SampleCountFlagBits msaaSamples);
    ~ShaderObjects() = default;

    void init();
    void createMeshShaders();

    // binds the variant's shaders and every state a monolithic pipeline would bake; viewport/scissor stay with the
    // caller. state is identical across variants
    void bindMeshState(const vk::raii::CommandBuffer& cmd, RasterVariant variant) const;
    void bindCulledMeshState(const vk::raii::CommandBuffer& cmd, RasterVariant variant) const;

    const vk::raii::Device& device;
    vk::SampleCountFlagBits msaaSamples;
    // startup switch (ENGINE_DGC=1 enables DGC; default off = plain indirect)
    bool isDgcEnabled = false;

    struct MeshShaderPair
    {
        vk::raii::ShaderEXT mesh = nullptr;
        vk::raii::ShaderEXT fragment = nullptr;
    };

    struct FullscreenShaderPair
    {
        vk::raii::ShaderEXT vertex = nullptr;
        vk::raii::ShaderEXT fragment = nullptr;
    };

    // standalone compute shader object (eDescriptorHeap, zero pipelines)
    [[nodiscard]] vk::raii::ShaderEXT createComputeShader(std::string_view spvFile, const char* entry,
                                                          std::string_view debugName) const;

    // linked vertex + fragment fullscreen shader object pair (eLinkStage | eDescriptorHeap)
    [[nodiscard]] FullscreenShaderPair createFullscreenShaderPair(std::string_view spvFile, const char* vertexEntry,
                                                                  const char* fragmentEntry,
                                                                  std::string_view debugName) const;

    // binds a fullscreen vertex + fragment pair and sets all dynamic state (depth off, no vertex inputs)
    void bindFullscreenState(const vk::raii::CommandBuffer& cmd, const FullscreenShaderPair& pair,
                             vk::SampleCountFlagBits samples) const;

    // indexed by RasterVariant
    std::array<MeshShaderPair, kRasterVariantCount> meshShaders;
    std::array<MeshShaderPair, kRasterVariantCount> culledMeshShaders;

    [[nodiscard]] const MeshShaderPair& pair(RasterVariant variant) const
    {
        return meshShaders[std::to_underlying(variant)];
    }

    [[nodiscard]] const MeshShaderPair& culledPair(RasterVariant variant) const
    {
        return culledMeshShaders[std::to_underlying(variant)];
    }

private:
    void bindMeshPairState(const vk::raii::CommandBuffer& cmd, const MeshShaderPair& shaderPair) const;
    struct MeshShaderSource
    {
        // files under ENGINE_SHADER_DIR/passes; both stages may share one module
        std::string_view meshFile;
        std::string_view fragmentFile;
        const char* meshEntry;
        const char* fragmentEntry;
        std::string_view debugName;
    };

    [[nodiscard]] MeshShaderPair createMeshShaderPair(const MeshShaderSource& source) const;
};
