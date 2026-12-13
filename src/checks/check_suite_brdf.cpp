#include "check_harness.hpp"

#include "static_headers/logger.hpp"
#include "util/vk_utils.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <string_view>

namespace
{
    constexpr uint32_t kBrdfCheckCaseCount = 24u;
    constexpr uint32_t kBrdfCheckSampleCount = 16384u;
    constexpr float kPi = 3.14159265358979323846f;

    struct BrdfCheckPushData
    {
        uint64_t resultsBuffer = 0;
        uint32_t sampleCount = 0;
        uint32_t caseCount = 0;
    };
    static_assert(sizeof(BrdfCheckPushData) == 16);

    struct BrdfCheckCaseResult
    {
        float rhoR = 0.0f;
        float rhoG = 0.0f;
        float rhoB = 0.0f;
        float pdfCosIntegral = 0.0f;
        float maxRecipErr = 0.0f;
        float maxSplitErr = 0.0f;
        float metricA = 0.0f;
        float metricB = 0.0f;
        uint32_t nanInfCount = 0u;
        uint32_t invalidPdfCount = 0u;
        uint32_t validSampleCount = 0u;
        uint32_t pad0 = 0u;
    };
    static_assert(sizeof(BrdfCheckCaseResult) == 48);
    static_assert(offsetof(BrdfCheckCaseResult, nanInfCount) == 32);

    constexpr std::array<std::string_view, kBrdfCheckCaseCount> kCaseNames = {
        "worked_white_plastic", "worked_gltf_default",  "worked_dark_rubber",      "furnace_white_lambert",
        "furnace_mirror_r0",    "rough_white_metal",    "grazing_r0_stress",       "dielectric_30deg",
        "dielectric_80deg",     "gold_metal_45deg",     "semi_metallic",           "ior24_tinted_spec",
        "specular_weight_0",    "aniso_metal_T",        "aniso_metal_B",           "aniso_extreme_r0",
        "clearcoat_dielectric", "clearcoat_r0_grazing", "clearcoat_tilted_normal", "sheen_velvet_30deg",
        "sheen_velvet_78deg",   "sheen_r0_clamped",     "iridescence_dielectric",  "iridescence_metal_coat",
    };

    // M3.1 isolated GPU verification runner: dispatches brdf_check.spv once on the device and verifies
    // energy conservation, PDF/sampling consistency, white-furnace sanity, reciprocity, and NaN/Inf safety.
    class BrdfCheckRunner final : public ICheckRunner
    {
    public:
        [[nodiscard]] std::string_view name() const noexcept override { return "brdf"; }

        void onInit(EngineCheckContext& ctx) override
        {
            const vk::DeviceSize bufferSize = sizeof(BrdfCheckCaseResult) * kBrdfCheckCaseCount;
            const std::vector<uint32_t> families{ctx.device.graphicsIndex};
            CounterReadback readback = createCounterReadback(bufferSize, ctx.allocator.allocator, ctx.device.vkdevice,
                                                             families, "BrdfCheckResults");

            const ShaderObjects localShaders(ctx.device.vkdevice);
            vk::raii::ShaderEXT shader =
                localShaders.createComputeShader("brdf_check.spv", "brdfCheckMain", "BrdfCheck");

            vk::raii::CommandBuffer cmd =
                std::move(ctx.device.vkdevice
                              .allocateCommandBuffers({.commandPool = *ctx.frameSync.commandPool,
                                                       .level = vk::CommandBufferLevel::ePrimary,
                                                       .commandBufferCount = 1})
                              .front());

            cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
            recordCounterReset(cmd, readback);

            const vk::ShaderStageFlagBits computeStage = vk::ShaderStageFlagBits::eCompute;
            const vk::ShaderEXT shaderHandle = *shader;
            cmd.bindShadersEXT(computeStage, shaderHandle);

            const BrdfCheckPushData pushData{
                .resultsBuffer = readback.address,
                .sampleCount = kBrdfCheckSampleCount,
                .caseCount = kBrdfCheckCaseCount,
            };
            cmd.pushDataEXT(vk::PushDataInfoEXT{
                .offset = 0,
                .data = {.address = &pushData, .size = sizeof(pushData)},
            });
            cmd.dispatch(1u, 1u, 1u);

            recordCounterReadback(cmd, readback, vk::PipelineStageFlagBits2::eComputeShader);
            submitAndWait(cmd, ctx.device.graphicsQueue);

            std::array<BrdfCheckCaseResult, kBrdfCheckCaseCount> results{};
            std::memcpy(results.data(), readback.readback.mapped, bufferSize);

            destroyCounterReadback(ctx.allocator.allocator, readback);

            ok = evaluateResults(results);
            finished = true;
        }

        void onBeforeFrame(EngineCheckContext&, uint64_t) override {}
        void onAfterFrame(EngineCheckContext&, uint64_t) override {}

        [[nodiscard]] bool isFinished() const noexcept override { return finished; }
        [[nodiscard]] bool passed() const noexcept override { return ok; }

    private:
        static bool evaluateResults(const std::array<BrdfCheckCaseResult, kBrdfCheckCaseCount>& results)
        {
            uint32_t failures = 0u;

            for (uint32_t i = 0u; i < kBrdfCheckCaseCount; ++i) {
                const BrdfCheckCaseResult& r = results[i];
                const float maxRho = std::max({r.rhoR, r.rhoG, r.rhoB});
                const float minRho = std::min({r.rhoR, r.rhoG, r.rhoB});
                const bool allFinite = std::isfinite(r.rhoR) && std::isfinite(r.rhoG) && std::isfinite(r.rhoB) &&
                    std::isfinite(r.pdfCosIntegral) && std::isfinite(r.maxRecipErr) && std::isfinite(r.maxSplitErr) &&
                    std::isfinite(r.metricA) && std::isfinite(r.metricB) && r.nanInfCount == 0u;
                const bool pdfValid = (r.invalidPdfCount == 0u) && (r.validSampleCount > 0u);

                // Energy conservation: hemispherical reflectance <= 1.0 (+ tiny MC noise tolerance).
                const bool energyOk = (minRho >= -1e-4f) && (maxRho <= 1.015f);

                // Balance-heuristic MIS verification of sampleBrdf <-> pdfBrdf: exact analytic value == pi for ALL
                // cases including r=0 mirrors, grazing angles, and strong anisotropy.
                const float pdfRelErr = std::abs(r.pdfCosIntegral - kPi) / kPi;
                const bool pdfMatchOk = (pdfRelErr <= 0.01f);

                // Reciprocity + split parity
                const bool recipOk = (r.maxRecipErr <= 1e-3f);
                const bool splitOk = (r.maxSplitErr <= 1e-4f);

                // Case-specific analytical gates
                bool specificOk = true;
                if (i == 0u) {
                    // White plastic head-on f*NdotL = 0.2954 (docs/pbr_lighting_materials.html §7: 0.295)
                    specificOk = std::abs(r.metricA - 0.2954f) <= 0.001f;
                } else if (i == 1u) {
                    // glTF default head-on f*NdotL = 1/(4*pi) ~ 0.0796
                    specificOk = std::abs(r.metricA - 0.07958f) <= 0.001f;
                } else if (i == 2u) {
                    // Dark rubber head-on f*NdotL = 0.0185 (docs/pbr_lighting_materials.html §7: 0.0185)
                    specificOk = std::abs(r.metricA - 0.01846f) <= 0.001f;
                } else if (i == 3u) {
                    // Pure white Lambertian white furnace: rho == 1.0
                    specificOk = std::abs(r.rhoR - 1.0f) <= 0.01f && std::abs(r.rhoG - 1.0f) <= 0.01f &&
                        std::abs(r.rhoB - 1.0f) <= 0.01f;
                } else if (i == 4u) {
                    // Mirror white metal at roughness = 0.0 white furnace: rho == 1.0
                    specificOk = std::abs(r.rhoR - 1.0f) <= 0.01f;
                } else if (i == 12u) {
                    // KHR_materials_specular weight=0: zero specular lobe and zero specAlbedo
                    specificOk = (r.metricA == 0.0f) && (r.metricB == 0.0f) && std::abs(r.rhoR - 0.9f) <= 0.015f;
                }

                const bool caseOk = allFinite && pdfValid && energyOk && pdfMatchOk && recipOk && splitOk && specificOk;
                if (!caseOk) {
                    ++failures;
                }

                const std::string line =
                    std::format("BrdfCheck [{:02d} {:23}] rho=({:.4f},{:.4f},{:.4f}) pdfCos={:.4f}(err={:.2f}%) "
                                "recip={:.2e} split={:.2e} mA={:.4f} mB={:.4f} valid={}/{} nan={} -> {}",
                                i, kCaseNames[i], r.rhoR, r.rhoG, r.rhoB, r.pdfCosIntegral, pdfRelErr * 100.0f,
                                r.maxRecipErr, r.maxSplitErr, r.metricA, r.metricB, r.validSampleCount,
                                kBrdfCheckSampleCount, r.nanInfCount, caseOk ? "PASS" : "FAIL");
                if (caseOk) {
                    logInfo(line, "Checks");
                } else {
                    logError(line, "Checks");
                }
            }

            logInfo(std::format("BrdfCheck summary: {}/{} cases passed -> {}", kBrdfCheckCaseCount - failures,
                                kBrdfCheckCaseCount, failures == 0u ? "PASS" : "FAIL"),
                    "Checks");
            return failures == 0u;
        }

        bool finished = false;
        bool ok = false;
    };

    const CheckRunnerRegistrar kBrdfRegistrar{"brdf", []() -> std::unique_ptr<ICheckRunner>
                                              { return std::make_unique<BrdfCheckRunner>(); }};
} // namespace
