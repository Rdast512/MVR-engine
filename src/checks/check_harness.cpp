#include "check_harness.hpp"

#include "static_headers/logger.hpp"

#include <charconv>
#include <cstdlib>
#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    struct RunnerEntry
    {
        std::string_view name;
        CheckRunnerFactory factory = nullptr;
    };

    [[nodiscard]] std::vector<RunnerEntry>& runnerRegistry()
    {
        static std::vector<RunnerEntry> entries;
        return entries;
    }

    [[nodiscard]] std::string formatAvailableRunners()
    {
        std::string list;
        for (const RunnerEntry& entry : runnerRegistry()) {
            if (!list.empty()) {
                list += ", ";
            }
            list += entry.name;
        }
        return list.empty() ? "(none)" : list;
    }
    [[nodiscard]] uint32_t parseEnvUint(const char* name, uint32_t fallback)
    {
        const char* text = std::getenv(name);
        if (text == nullptr || *text == '\0') {
            return fallback;
        }
        const std::string_view sv(text);
        uint32_t value = 0;
        const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), value);
        if (res.ec == std::errc{} && res.ptr == sv.data() + sv.size()) {
            return value;
        }
        logWarn(std::format("Invalid {}='{}' (expected unsigned integer); using default {}", name, sv, fallback),
                "Checks");
        return fallback;
    }

    // Minimal M0.3 verification runner: deterministic camera pose, swapchain readback, finite/non-black gate, PNG save.
    class SmokeCheckRunner final : public ICheckRunner
    {
    public:
        [[nodiscard]] std::string_view name() const noexcept override { return "smoke"; }

        void onInit(EngineCheckContext& ctx) override
        {
            captureFrame = (ctx.targetFrames > 0) ? (ctx.targetFrames - 1) : 0;
            if (ctx.setUiOpen) {
                ctx.setUiOpen(false);
            }
            ctx.camera.focusOn(glm::vec3(0.0f, 0.0f, 0.0f), 6.0f);
            if (const char* envView = std::getenv("ENGINE_DEBUG_VIEW"); envView == nullptr || *envView == '\0') {
                ctx.renderer.debugView.select(DebugView::Lit);
            }
            logInfo(std::format("SmokeCheck initialized: captureFrame={} seed={} out='{}'", captureFrame, ctx.seed,
                                ctx.outputDir.string()),
                    "Checks");
        }

        void onBeforeFrame(EngineCheckContext& ctx, uint64_t frameIndex) override
        {
            if (frameIndex == captureFrame && ctx.readback != nullptr) {
                const vk::Buffer dst =
                    ctx.readback->prepareBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
                ctx.renderer.requestSwapchainCopy(dst);
                capturePending = true;
            }
        }

        void onAfterFrame(EngineCheckContext& ctx, uint64_t frameIndex) override
        {
            if (!capturePending || frameIndex != captureFrame) {
                return;
            }
            capturePending = false;
            ctx.device.vkdevice.waitIdle();

            const CapturedImage image =
                ctx.readback->readPreparedBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
            const std::filesystem::path pngPath = ctx.outputDir / "smoke" / "final.png";
            const bool saved = CheckReadback::savePng(pngPath, image);

            const ImageStats& s = image.stats;
            const bool finite = (s.nanCount == 0 && s.infCount == 0);
            const bool nonBlack = (s.nonBlackPixels > 0);
            ok = saved && finite && nonBlack;
            finished = true;

            logInfo(std::format("SmokeCheck frame {}: {}x{} nonBlack={}/{} meanLum={:.4f} nan={} inf={} png='{}' -> {}",
                                frameIndex, s.width, s.height, s.nonBlackPixels, s.pixelCount, s.meanLuminance,
                                s.nanCount, s.infCount, pngPath.string(), ok ? "PASS" : "FAIL"),
                    "Checks");
        }

        [[nodiscard]] bool isFinished() const noexcept override { return finished; }
        [[nodiscard]] bool passed() const noexcept override { return ok; }

    private:
        uint64_t captureFrame = 3;
        bool capturePending = false;
        bool finished = false;
        bool ok = false;
    };

    const CheckRunnerRegistrar kSmokeRegistrar{"smoke", []() -> std::unique_ptr<ICheckRunner>
                                               { return std::make_unique<SmokeCheckRunner>(); }};

    [[nodiscard]] std::unique_ptr<ICheckRunner> createRunner(std::string_view runnerName)
    {
        for (const RunnerEntry& entry : runnerRegistry()) {
            if (entry.name == runnerName && entry.factory != nullptr) {
                return entry.factory();
            }
        }
        return nullptr;
    }
} // namespace

void registerCheckRunner(std::string_view name, CheckRunnerFactory factory)
{
    if (name.empty() || factory == nullptr) {
        return;
    }
    auto& entries = runnerRegistry();
    for (RunnerEntry& entry : entries) {
        if (entry.name == name) {
            entry.factory = factory;
            return;
        }
    }
    entries.push_back(RunnerEntry{.name = name, .factory = factory});
}

CheckHarness::CheckHarness() = default;
CheckHarness::~CheckHarness() = default;

void CheckHarness::afterInit(EngineCheckContext ctx)
{
    const char* envCheck = std::getenv("ENGINE_CHECK");
    if (envCheck == nullptr || *envCheck == '\0') {
        return;
    }

    const std::string_view runnerName(envCheck);
    active = true;
    frameIndex = 0;

    ctx.seed = parseEnvUint("ENGINE_CHECK_SEED", 0);
    ctx.targetFrames = std::max(1u, parseEnvUint("ENGINE_CHECK_FRAMES", 4));
    const char* envOut = std::getenv("ENGINE_CHECK_OUT");
    ctx.outputDir = (envOut != nullptr && *envOut != '\0') ? std::filesystem::path(envOut)
                                                           : (std::filesystem::current_path() / "checks");

    readback = std::make_unique<CheckReadback>(ctx.device, ctx.allocator);
    ctx.readback = readback.get();
    context = std::make_unique<EngineCheckContext>(std::move(ctx));

    runner = createRunner(runnerName);
    if (!runner) {
        logError(std::format("Unknown ENGINE_CHECK='{}' (available: {})", runnerName, formatAvailableRunners()),
                 "Checks");
        checkPassed = false;
        quitRequested = true;
        summaryLogged = true;
        return;
    }

    logInfo(std::format("CheckHarness starting runner '{}'", runner->name()), "Checks");
    runner->onInit(*context);
    if (runner->isFinished()) {
        checkPassed = runner->passed();
        quitRequested = true;
        if (!summaryLogged) {
            summaryLogged = true;
            if (checkPassed) {
                logInfo(std::format("CheckHarness [PASS] runner='{}' frames={}", runner->name(), frameIndex), "Checks");
            } else {
                logError(std::format("CheckHarness [FAIL] runner='{}' frames={}", runner->name(), frameIndex),
                         "Checks");
            }
        }
    }
}

void CheckHarness::beforeFrame()
{
    if (!active || quitRequested || !runner) {
        return;
    }
    runner->onBeforeFrame(*context, frameIndex);
}

void CheckHarness::afterFrame()
{
    if (!active || quitRequested || !runner) {
        return;
    }
    runner->onAfterFrame(*context, frameIndex);
    ++frameIndex;

    if (runner->isFinished()) {
        checkPassed = runner->passed();
        quitRequested = true;
        if (!summaryLogged) {
            summaryLogged = true;
            if (checkPassed) {
                logInfo(std::format("CheckHarness [PASS] runner='{}' frames={}", runner->name(), frameIndex), "Checks");
            } else {
                logError(std::format("CheckHarness [FAIL] runner='{}' frames={}", runner->name(), frameIndex),
                         "Checks");
            }
        }
    }
}
