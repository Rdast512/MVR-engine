#include "check_harness.hpp"

#include "static_headers/logger.hpp"

#include <filesystem>
#include <format>
#include <memory>
#include <string_view>

namespace
{
    // M2.3 automated PTLAS check: verifies full build, 0-op static fast path, partial single-partition in-place
    // update on entity move, and in-place visibility mask update across MAX_FRAMES_IN_FLIGHT readback latency.
    class PtlasCheckRunner final : public ICheckRunner
    {
    public:
        [[nodiscard]] std::string_view name() const noexcept override { return "ptlas"; }

        void onInit(EngineCheckContext& ctx) override
        {
            if (ctx.setUiOpen) {
                ctx.setUiOpen(false);
            }
            ctx.camera.focusOn(glm::vec3(0.0f, 0.0f, 0.0f), 6.0f);

            // Instantiate a second Sponza entity far away so the two entities occupy distinct static partitions.
            const std::filesystem::path sponzaDir = std::filesystem::path(ENGINE_MODELS_DIR) / "Sponza";
            if (!ctx.loadModel || !ctx.loadModel(sponzaDir, glm::vec3(100.0f, 0.0f, 0.0f))) {
                logError("PtlasCheck: failed to instantiate second Sponza entity", "Checks");
                ok = false;
                finished = true;
                return;
            }
            if (ctx.scene.objectStorage.size() < 2u) {
                logError(std::format("PtlasCheck: expected >= 2 entities, got {}", ctx.scene.objectStorage.size()),
                         "Checks");
                ok = false;
                finished = true;
                return;
            }

            entity0Prims = ctx.scene.objectStorage.primitiveCounts[0];
            entity1Prims = ctx.scene.objectStorage.primitiveCounts[1];
            logInfo(std::format("PtlasCheck initialized: entities={} prims=({}, {})", ctx.scene.objectStorage.size(),
                                entity0Prims, entity1Prims),
                    "Checks");
        }

        void onBeforeFrame(EngineCheckContext& ctx, uint64_t frameIndex) override
        {
            if (finished) {
                return;
            }
            // Frame 4: move only entity 1 to trigger a single-partition in-place PTLAS update.
            if (frameIndex == 4) {
                ctx.scene.objectStorage.transforms[1].position.x += 2.5f;
                logInfo("PtlasCheck frame 4: moved entity 1 (+2.5 X)", "Checks");
            }
            // Frame 6: hide only entity 1 to trigger an in-place instanceMask = 0x00 update.
            if (frameIndex == 6) {
                ctx.scene.objectStorage.flags[1] &= ~EntityFlag::Active;
                logInfo("PtlasCheck frame 6: hid entity 1 (Active=false)", "Checks");
            }
        }

        void onAfterFrame(EngineCheckContext& ctx, uint64_t frameIndex) override
        {
            if (finished) {
                return;
            }
            // Readback lag is MAX_FRAMES_IN_FLIGHT (2): frame F's ops are harvested at beginFrame of frame F + 2.
            const PtlasStats& s = ctx.renderer.ptlasStats();
            const uint32_t totalExpected = entity0Prims + entity1Prims;

            if (frameIndex == 0) {
                check(s.valid && ctx.renderer.tlasAddress() != 0, "PTLAS address valid after frame 0");
                check(s.rayInstanceCount == totalExpected,
                      std::format("rayInstanceCount={} == {}", s.rayInstanceCount, totalExpected));
                check(s.partitionCount >= 2u, std::format("partitionCount={} >= 2", s.partitionCount));
            } else if (frameIndex == 2) {
                // Harvested from frame 0 (initial full build)
                check(s.lastBuildWasFull, "frame 0 was full build");
                check(s.lastUpdatedOps == totalExpected && s.lastIndirectOpCount == 1u,
                      std::format("frame 0 full build ops={} (expected {}), opCount={}", s.lastUpdatedOps,
                                  totalExpected, s.lastIndirectOpCount));
            } else if (frameIndex == 3) {
                // Harvested from frame 1 (static frame -> zero-op fast path)
                check(!s.lastBuildWasFull, "frame 1 was in-place");
                check(s.lastUpdatedOps == 0u && s.lastIndirectOpCount == 0u,
                      std::format("frame 1 static ops={} opCount={} (expected 0/0)", s.lastUpdatedOps,
                                  s.lastIndirectOpCount));
            } else if (frameIndex == 6) {
                // Harvested from frame 4 (only entity 1 moved)
                check(!s.lastBuildWasFull, "frame 4 was in-place");
                check(s.lastUpdatedOps == entity1Prims && s.lastIndirectOpCount == 1u,
                      std::format("frame 4 entity-move ops={} (expected {}), opCount={}", s.lastUpdatedOps,
                                  entity1Prims, s.lastIndirectOpCount));
            } else if (frameIndex == 7) {
                // Harvested from frame 5 (static after move -> back to 0 ops)
                check(s.lastUpdatedOps == 0u && s.lastIndirectOpCount == 0u,
                      std::format("frame 5 post-move static ops={} opCount={} (expected 0/0)", s.lastUpdatedOps,
                                  s.lastIndirectOpCount));
            } else if (frameIndex == 8) {
                // Harvested from frame 6 (only entity 1 hidden)
                check(!s.lastBuildWasFull, "frame 6 was in-place");
                check(s.lastUpdatedOps == entity1Prims && s.lastIndirectOpCount == 1u,
                      std::format("frame 6 entity-hide ops={} (expected {}), opCount={}", s.lastUpdatedOps,
                                  entity1Prims, s.lastIndirectOpCount));
            } else if (frameIndex == 9) {
                // Harvested from frame 7 (static after hide -> back to 0 ops)
                check(s.lastUpdatedOps == 0u && s.lastIndirectOpCount == 0u,
                      std::format("frame 7 post-hide static ops={} opCount={} (expected 0/0)", s.lastUpdatedOps,
                                  s.lastIndirectOpCount));
                finished = true;
                logInfo(std::format("PtlasCheck finished: totalInst={} partitions={} -> {}", s.rayInstanceCount,
                                    s.partitionCount, ok ? "PASS" : "FAIL"),
                        "Checks");
            }
        }

        [[nodiscard]] bool isFinished() const noexcept override { return finished; }
        [[nodiscard]] bool passed() const noexcept override { return ok; }

    private:
        void check(bool condition, std::string_view detail)
        {
            if (!condition) {
                logError(std::format("PtlasCheck FAILED: {}", detail), "Checks");
                ok = false;
            } else {
                logInfo(std::format("PtlasCheck OK: {}", detail), "Checks");
            }
        }

        uint32_t entity0Prims = 0;
        uint32_t entity1Prims = 0;
        bool finished = false;
        bool ok = true;
    };

    const CheckRunnerRegistrar kPtlasRegistrar{"ptlas", []() -> std::unique_ptr<ICheckRunner>
                                               { return std::make_unique<PtlasCheckRunner>(); }};
} // namespace
