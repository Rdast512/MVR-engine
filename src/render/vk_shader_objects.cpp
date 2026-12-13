#include "vk_shader_objects.hpp"
#include "../Constants.h"
#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"

#include <array>
#include <filesystem>
#include <format>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace
{
    std::vector<char> readFile(const std::string& filename)
    {
        std::ifstream file(filename, std::ios::ate | std::ios::binary);

        if (!file.is_open()) {
            throw std::runtime_error("failed to open shader: " + filename);
        }
        std::vector<char> buffer(file.tellg());
        file.seekg(0, std::ios::beg);
        file.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        return buffer;
    }
} // namespace

ShaderObjects::ShaderObjects(const vk::raii::Device& device) : device(device) {}

void ShaderObjects::init()
{
    visIndirectShaders = createMeshShaderPair({
        .meshFile = "vis_raster.spv",
        .fragmentFile = "vis_raster.spv",
        .meshEntry = "visMeshIndirectMain",
        .fragmentEntry = "visFragMain",
        .debugName = "VisRasterIndirect",
    });
    visDgcShaders = createMeshShaderPair({
        .meshFile = "vis_raster.spv",
        .fragmentFile = "vis_raster.spv",
        .meshEntry = "visMeshDgcMain",
        .fragmentEntry = "visFragMain",
        .debugName = "VisRasterDgc",
    });
    visAlphaIndirectShaders = createMeshShaderPair({
        .meshFile = "vis_raster_alpha.spv",
        .fragmentFile = "vis_raster_alpha.spv",
        .meshEntry = "visAlphaMeshIndirectMain",
        .fragmentEntry = "visAlphaFragMain",
        .debugName = "VisRasterAlphaIndirect",
    });
    visAlphaDgcShaders = createMeshShaderPair({
        .meshFile = "vis_raster_alpha.spv",
        .fragmentFile = "vis_raster_alpha.spv",
        .meshEntry = "visAlphaMeshDgcMain",
        .fragmentEntry = "visAlphaFragMain",
        .debugName = "VisRasterAlphaDgc",
    });
}

ShaderObjects::MeshShaderPair ShaderObjects::createMeshShaderPair(const MeshShaderSource& source) const
{
    const auto passDir = std::filesystem::path(ENGINE_SHADER_DIR) / "passes";
    const auto meshSpirv = readFile((passDir / source.meshFile).string());
    const auto fragSpirv =
        source.fragmentFile == source.meshFile ? meshSpirv : readFile((passDir / source.fragmentFile).string());

    // link stage lets the driver optimize the mesh->fragment interface like a monolithic pipeline;
    // descriptor heap mode runs without set layouts or push constant ranges
    const vk::ShaderCreateFlagsEXT linkFlags =
        vk::ShaderCreateFlagBitsEXT::eLinkStage | vk::ShaderCreateFlagBitsEXT::eDescriptorHeap;

    const std::array createInfos = {
        // mesh-only: no task stage, no vertex input
        vk::ShaderCreateInfoEXT{
            .flags = linkFlags | vk::ShaderCreateFlagBitsEXT::eNoTaskShader,
            .stage = vk::ShaderStageFlagBits::eMeshEXT,
            .nextStage = vk::ShaderStageFlagBits::eFragment,
            .codeType = vk::ShaderCodeTypeEXT::eSpirv,
            .codeSize = meshSpirv.size(),
            .pCode = meshSpirv.data(),
            .pName = source.meshEntry,
        },
        vk::ShaderCreateInfoEXT{
            .flags = linkFlags,
            .stage = vk::ShaderStageFlagBits::eFragment,
            .codeType = vk::ShaderCodeTypeEXT::eSpirv,
            .codeSize = fragSpirv.size(),
            .pCode = fragSpirv.data(),
            .pName = source.fragmentEntry,
        },
    };

    // linked stages must be created in one call
    std::vector<vk::raii::ShaderEXT> shaders = device.createShadersEXT(createInfos);
    MeshShaderPair result{.mesh = std::move(shaders[0]), .fragment = std::move(shaders[1])};
    setDebugName(device, result.mesh, std::format("ShaderObject_{}_Mesh", source.debugName));
    setDebugName(device, result.fragment, std::format("ShaderObject_{}_Fragment", source.debugName));
    return result;
}

void ShaderObjects::bindVisRasterState(const vk::raii::CommandBuffer& cmd, bool useDgc, bool alphaTested) const
{
    const MeshShaderPair& shaderPair = alphaTested ? (useDgc ? visAlphaDgcShaders : visAlphaIndirectShaders)
                                                   : (useDgc ? visDgcShaders : visIndirectShaders);
    // with meshShader/taskShader enabled every supported graphics stage must be bound explicitly
    constexpr std::array stages = {
        vk::ShaderStageFlagBits::eVertex,
        vk::ShaderStageFlagBits::eTaskEXT,
        vk::ShaderStageFlagBits::eMeshEXT,
        vk::ShaderStageFlagBits::eFragment,
    };
    const std::array<vk::ShaderEXT, stages.size()> shaders = {nullptr, nullptr, *shaderPair.mesh, *shaderPair.fragment};
    cmd.bindShadersEXT(stages, shaders);

    // rasterization: double-sided triangles are flipped in mesh shader so eBack handles everything
    cmd.setRasterizerDiscardEnable(vk::False);
    cmd.setPolygonModeEXT(vk::PolygonMode::eFill);
    cmd.setCullMode(vk::CullModeFlagBits::eBack);
    cmd.setFrontFace(vk::FrontFace::eCounterClockwise);
    cmd.setDepthBiasEnable(vk::False);

    // single-sample visibility buffer (zero MSAA)
    constexpr vk::SampleMask allSamples = ~0u;
    cmd.setRasterizationSamplesEXT(vk::SampleCountFlagBits::e1);
    cmd.setSampleMaskEXT(vk::SampleCountFlagBits::e1, allSamples);
    cmd.setAlphaToCoverageEnableEXT(vk::False);

    // depth / stencil (reverse-Z: closer fragments have greater depth)
    cmd.setDepthTestEnable(vk::True);
    cmd.setDepthWriteEnable(vk::True);
    cmd.setDepthCompareOp(vk::CompareOp::eGreater);
    cmd.setStencilTestEnable(vk::False);

    // R32_UINT visibility attachment 0: single channel, no blending
    cmd.setColorBlendEnableEXT(0, vk::False);
    cmd.setColorWriteMaskEXT(0, vk::ColorComponentFlags{vk::ColorComponentFlagBits::eR});
}

vk::raii::ShaderEXT ShaderObjects::createComputeShader(std::string_view spvFile, const char* entry,
                                                       std::string_view debugName,
                                                       vk::ShaderCreateFlagsEXT extraFlags) const
{
    const auto passDir = std::filesystem::path(ENGINE_SHADER_DIR) / "passes";
    const auto spirv = readFile((passDir / spvFile).string());

    const vk::ShaderCreateInfoEXT createInfo{
        .flags = vk::ShaderCreateFlagBitsEXT::eDescriptorHeap | extraFlags,
        .stage = vk::ShaderStageFlagBits::eCompute,
        .nextStage = {},
        .codeType = vk::ShaderCodeTypeEXT::eSpirv,
        .codeSize = spirv.size(),
        .pCode = spirv.data(),
        .pName = entry,
    };

    vk::raii::ShaderEXT shader(device, createInfo);
    setDebugName(device, shader, std::format("{}ComputeShader", debugName));
    logInfo(std::format("Created compute shader object '{}': {} ({} B)", debugName, entry, spirv.size()),
            "ShaderObjects");
    return shader;
}

ShaderObjects::FullscreenShaderPair ShaderObjects::createFullscreenShaderPair(std::string_view spvFile,
                                                                              const char* vertexEntry,
                                                                              const char* fragmentEntry,
                                                                              std::string_view debugName) const
{
    const auto passDir = std::filesystem::path(ENGINE_SHADER_DIR) / "passes";
    const auto spirv = readFile((passDir / spvFile).string());

    const vk::ShaderCreateFlagsEXT linkFlags =
        vk::ShaderCreateFlagBitsEXT::eLinkStage | vk::ShaderCreateFlagBitsEXT::eDescriptorHeap;
    const std::array createInfos = {
        vk::ShaderCreateInfoEXT{
            .flags = linkFlags,
            .stage = vk::ShaderStageFlagBits::eVertex,
            .nextStage = vk::ShaderStageFlagBits::eFragment,
            .codeType = vk::ShaderCodeTypeEXT::eSpirv,
            .codeSize = spirv.size(),
            .pCode = spirv.data(),
            .pName = vertexEntry,
        },
        vk::ShaderCreateInfoEXT{
            .flags = linkFlags,
            .stage = vk::ShaderStageFlagBits::eFragment,
            .codeType = vk::ShaderCodeTypeEXT::eSpirv,
            .codeSize = spirv.size(),
            .pCode = spirv.data(),
            .pName = fragmentEntry,
        },
    };

    std::vector<vk::raii::ShaderEXT> shaders = device.createShadersEXT(createInfos);
    FullscreenShaderPair result{.vertex = std::move(shaders[0]), .fragment = std::move(shaders[1])};
    setDebugName(device, result.vertex, std::format("{}VertShader", debugName));
    setDebugName(device, result.fragment, std::format("{}FragShader", debugName));
    logInfo(
        std::format("Created fullscreen shader objects '{}': vert={} frag={}", debugName, vertexEntry, fragmentEntry),
        "ShaderObjects");
    return result;
}

void ShaderObjects::bindFullscreenState(const vk::raii::CommandBuffer& cmd, const FullscreenShaderPair& pair,
                                        vk::SampleCountFlagBits samples) const
{
    constexpr std::array stages = {
        vk::ShaderStageFlagBits::eVertex,
        vk::ShaderStageFlagBits::eTaskEXT,
        vk::ShaderStageFlagBits::eMeshEXT,
        vk::ShaderStageFlagBits::eFragment,
    };
    const std::array<vk::ShaderEXT, stages.size()> shaders = {*pair.vertex, nullptr, nullptr, *pair.fragment};
    cmd.bindShadersEXT(stages, shaders);

    // vertex input & assembly (fullscreen triangle generated from SV_VertexID)
    cmd.setVertexInputEXT({}, {});
    cmd.setPrimitiveTopology(vk::PrimitiveTopology::eTriangleList);
    cmd.setPrimitiveRestartEnable(vk::False);

    // rasterization
    cmd.setRasterizerDiscardEnable(vk::False);
    cmd.setPolygonModeEXT(vk::PolygonMode::eFill);
    cmd.setCullMode(vk::CullModeFlagBits::eNone);
    cmd.setFrontFace(vk::FrontFace::eCounterClockwise);
    cmd.setDepthBiasEnable(vk::False);

    // multisample
    constexpr vk::SampleMask allSamples = ~0u;
    cmd.setRasterizationSamplesEXT(samples);
    cmd.setSampleMaskEXT(samples, allSamples);
    cmd.setAlphaToCoverageEnableEXT(vk::False);

    // depth / stencil off for fullscreen overlay
    cmd.setDepthTestEnable(vk::False);
    cmd.setDepthWriteEnable(vk::False);
    cmd.setStencilTestEnable(vk::False);

    // color attachment 0
    cmd.setColorBlendEnableEXT(0, vk::False);
    cmd.setColorWriteMaskEXT(0,
                             vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                                 vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA);
}
