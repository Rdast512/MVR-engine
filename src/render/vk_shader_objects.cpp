#include "vk_shader_objects.hpp"
#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <stdexcept>
#include <vector>

#ifndef ENGINE_SHADER_DIR
    #define ENGINE_SHADER_DIR "./shaders"
#endif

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
    const MeshShaderPair& shaderPair = pair(variant);
    // with meshShader/taskShader/geometryShader enabled every graphics stage must be bound explicitly
    constexpr std::array stages = {
        vk::ShaderStageFlagBits::eVertex, vk::ShaderStageFlagBits::eGeometry, vk::ShaderStageFlagBits::eTaskEXT,
        vk::ShaderStageFlagBits::eMeshEXT, vk::ShaderStageFlagBits::eFragment,
    };
    const std::array<vk::ShaderEXT, stages.size()> shaders = {nullptr, nullptr, nullptr, *shaderPair.mesh,
                                                              *shaderPair.fragment};
    cmd.bindShadersEXT(stages, shaders);

    // rasterization
    cmd.setRasterizerDiscardEnable(vk::False);
    cmd.setPolygonModeEXT(vk::PolygonMode::eFill);
    cmd.setCullMode(vk::CullModeFlagBits::eBack);
    cmd.setFrontFace(vk::FrontFace::eCounterClockwise);
    cmd.setDepthBiasEnable(vk::False);
    // pipelineFragmentShadingRate is enabled, so the rate is required state
    cmd.setFragmentShadingRateKHR({1, 1}, {vk::FragmentShadingRateCombinerOpKHR::eKeep,
                                           vk::FragmentShadingRateCombinerOpKHR::eKeep});

    // multisample
    constexpr vk::SampleMask allSamples = ~0u;
    cmd.setRasterizationSamplesEXT(msaaSamples);
    cmd.setSampleMaskEXT(msaaSamples, allSamples);
    cmd.setAlphaToCoverageEnableEXT(vk::False);

    // depth / stencil
    cmd.setDepthTestEnable(vk::True);
    cmd.setDepthWriteEnable(vk::True);
    cmd.setDepthCompareOp(vk::CompareOp::eLess);
    cmd.setStencilTestEnable(vk::False);

    // color attachment 0
    cmd.setColorBlendEnableEXT(0, vk::False);
    cmd.setColorWriteMaskEXT(0, vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                                    vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA);
}
