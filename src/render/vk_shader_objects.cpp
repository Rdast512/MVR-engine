#include "vk_shader_objects.hpp"
#include "../Constants.h"
#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"

#include <array>
#include <cstdlib>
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

    // ENGINE_DGC unset or 0 -> plain indirect (default); 1 -> DGC
    [[nodiscard]] bool isDgcRequested()
    {
        const char* text = std::getenv("ENGINE_DGC");
        if (text == nullptr || *text == '\0') {
            return false;
        }
        const std::string_view value(text);
        if (value != "0" && value != "1") {
            logError(std::format("ENGINE_DGC='{}' is unknown (0 or 1); DGC stays off", value), "ShaderObjects");
        }
        return value == "1";
    }
} // namespace

ShaderObjects::ShaderObjects(const vk::raii::Device& device, vk::SampleCountFlagBits msaaSamples) :
    device(device), msaaSamples(msaaSamples), isDgcEnabled(isDgcRequested())
{
    logInfo(isDgcEnabled ? "Command path: DGC (ENGINE_DGC=1)" : "Command path: plain indirect", "ShaderObjects");
}

void ShaderObjects::init() { createMeshShaders(); }

void ShaderObjects::createMeshShaders()
{
    meshShaders[std::to_underlying(RasterVariant::Lit)] = createMeshShaderPair({
        .meshFile = "mesh_raster.spv",
        .fragmentFile = "mesh_fragment.spv",
        .meshEntry = isDgcEnabled ? "meshMain" : "meshIndirectMain",
        .fragmentEntry = "fragMain",
        .debugName = "MeshRaster",
    });
    meshShaders[std::to_underlying(RasterVariant::GeometryDebug)] = createMeshShaderPair({
        .meshFile = "mesh_debug.spv",
        .fragmentFile = "mesh_debug.spv",
        .meshEntry = isDgcEnabled ? "meshDebugMain" : "meshDebugIndirectMain",
        .fragmentEntry = "fragDebugMain",
        .debugName = "MeshDebug",
    });

    culledMeshShaders[std::to_underlying(RasterVariant::Lit)] = createMeshShaderPair({
        .meshFile = "mesh_culled.spv",
        .fragmentFile = "mesh_culled.spv",
        .meshEntry = "meshCulledMain",
        .fragmentEntry = "fragCulledMain",
        .debugName = "MeshCulledRaster",
    });
    culledMeshShaders[std::to_underlying(RasterVariant::GeometryDebug)] = createMeshShaderPair({
        .meshFile = "mesh_culled.spv",
        .fragmentFile = "mesh_culled.spv",
        .meshEntry = "meshDebugCulledMain",
        .fragmentEntry = "fragDebugCulledMain",
        .debugName = "MeshCulledDebug",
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

void ShaderObjects::bindMeshState(const vk::raii::CommandBuffer& cmd, RasterVariant variant) const
{
    bindMeshPairState(cmd, pair(variant));
}

void ShaderObjects::bindCulledMeshState(const vk::raii::CommandBuffer& cmd, RasterVariant variant) const
{
    bindMeshPairState(cmd, culledPair(variant));
}

void ShaderObjects::bindMeshPairState(const vk::raii::CommandBuffer& cmd, const MeshShaderPair& shaderPair) const
{
    // with meshShader/taskShader enabled every supported graphics stage must be bound explicitly
    constexpr std::array stages = {
        vk::ShaderStageFlagBits::eVertex,
        vk::ShaderStageFlagBits::eTaskEXT,
        vk::ShaderStageFlagBits::eMeshEXT,
        vk::ShaderStageFlagBits::eFragment,
    };
    const std::array<vk::ShaderEXT, stages.size()> shaders = {nullptr, nullptr, *shaderPair.mesh, *shaderPair.fragment};
    cmd.bindShadersEXT(stages, shaders);

    // rasterization
    cmd.setRasterizerDiscardEnable(vk::False);
    cmd.setPolygonModeEXT(vk::PolygonMode::eFill);
    cmd.setCullMode(vk::CullModeFlagBits::eBack);
    cmd.setFrontFace(vk::FrontFace::eCounterClockwise);
    cmd.setDepthBiasEnable(vk::False);

    // multisample
    constexpr vk::SampleMask allSamples = ~0u;
    cmd.setRasterizationSamplesEXT(msaaSamples);
    cmd.setSampleMaskEXT(msaaSamples, allSamples);
    cmd.setAlphaToCoverageEnableEXT(vk::False);

    // depth / stencil (reverse-Z: closer fragments have greater depth)
    cmd.setDepthTestEnable(vk::True);
    cmd.setDepthWriteEnable(vk::True);
    cmd.setDepthCompareOp(vk::CompareOp::eGreater);
    cmd.setStencilTestEnable(vk::False);

    // color attachment 0
    cmd.setColorBlendEnableEXT(0, vk::False);
    cmd.setColorWriteMaskEXT(0,
                             vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                                 vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA);
}

vk::raii::ShaderEXT ShaderObjects::createComputeShader(std::string_view spvFile, const char* entry,
                                                       std::string_view debugName) const
{
    const auto passDir = std::filesystem::path(ENGINE_SHADER_DIR) / "passes";
    const auto spirv = readFile((passDir / spvFile).string());

    const vk::ShaderCreateInfoEXT createInfo{
        .flags = vk::ShaderCreateFlagBitsEXT::eDescriptorHeap,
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
