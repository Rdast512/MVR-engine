#pragma once

#include <vulkan/vulkan_raii.hpp>
#include "../core/types.hpp"
#include "debug_view.hpp"

#include <string_view>

// Linked VK_EXT_shader_object pairs for visibility-buffer raster, preview composite, and compute passes.
class ShaderObjects
{
public:
    explicit ShaderObjects(const vk::raii::Device& device);
    ~ShaderObjects() = default;

    void init();

    // Binds single-sample (1x) R32_UINT visibility-buffer mesh + fragment shader objects and all dynamic raster state.
    void bindVisRasterState(const vk::raii::CommandBuffer& cmd, bool useDgc, bool alphaTested = false) const;

    const vk::raii::Device& device;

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

    // Standalone compute shader object (eDescriptorHeap, zero pipelines; extraFlags e.g. eIndirectBindable).
    [[nodiscard]] vk::raii::ShaderEXT createComputeShader(std::string_view spvFile, const char* entry,
                                                          std::string_view debugName,
                                                          vk::ShaderCreateFlagsEXT extraFlags = {}) const;

    // Linked vertex + fragment fullscreen shader object pair (eLinkStage | eDescriptorHeap).
    [[nodiscard]] FullscreenShaderPair createFullscreenShaderPair(std::string_view spvFile, const char* vertexEntry,
                                                                  const char* fragmentEntry,
                                                                  std::string_view debugName) const;

    // Binds a fullscreen vertex + fragment pair and sets all dynamic state (depth off, no vertex inputs).
    void bindFullscreenState(const vk::raii::CommandBuffer& cmd, const FullscreenShaderPair& pair,
                             vk::SampleCountFlagBits samples = vk::SampleCountFlagBits::e1) const;

    MeshShaderPair visIndirectShaders;
    MeshShaderPair visDgcShaders;
    MeshShaderPair visAlphaIndirectShaders;
    MeshShaderPair visAlphaDgcShaders;

private:
    struct MeshShaderSource
    {
        std::string_view meshFile;
        std::string_view fragmentFile;
        const char* meshEntry;
        const char* fragmentEntry;
        std::string_view debugName;
    };

    [[nodiscard]] MeshShaderPair createMeshShaderPair(const MeshShaderSource& source) const;
};
