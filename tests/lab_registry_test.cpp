// settings lab registry and plans (spec/features/planned/full_testing.md §7 T1, T4): config strings round-trip, sets apply
// before overrides, every built-in plan parses. CPU only: no device, no engine run
#include "test_support.hpp"

#include "checks/lab/engine_lab.hpp"
#include "checks/lab/lab_cases.hpp"
#include "checks/lab/lab_plan.hpp"
#include "render/settings_registry.hpp"
#include "ui/settings_rows.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    constexpr std::array kBuiltInPlanNames{"sets", "di-ofat", "gi-ofat", "cafe", "leak", "stability-levers"};

    std::vector<std::string> allPlanNames()
    {
        std::vector<std::string> names(kBuiltInPlanNames.begin(), kBuiltInPlanNames.end());
        const std::filesystem::path labDir = std::filesystem::path(ENGINE_MODELS_DIR).parent_path() / "tests" / "lab";
        std::vector<std::string> filePlans;
        std::error_code ec;
        for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(labDir, ec)) {
            if (entry.is_regular_file() && entry.path().extension() == ".lab") {
                filePlans.push_back(entry.path().stem().string());
            }
        }
        std::ranges::sort(filePlans);
        names.insert(names.end(), filePlans.begin(), filePlans.end());
        return names;
    }

    bool roundTrips(const LabConfig& config)
    {
        const std::string text = formatLabConfig(config);
        const LabConfigParse parse = parseLabConfig(text);
        return parse.config && isSameConfig(*parse.config, config) && formatLabConfig(*parse.config) == text;
    }

    // a value guaranteed distinct from the current one, within valid switch ranges
    double otherValue(const LabSwitch& entry, double value)
    {
        switch (entry.type) {
        case LabSwitchType::Bool:
            return value != 0.0 ? 0.0 : 1.0;
        case LabSwitchType::Uint:
            return value > 1.0 ? value - 1.0 : value + 1.0;
        case LabSwitchType::Float:
            return std::abs(value - 0.5) < 0.01 ? 0.75 : value * 0.5 + 0.25;
        case LabSwitchType::Enum:
            for (size_t index = 0; index < entry.valueNames.size(); ++index) {
                const bool isPlanned =
                    index < entry.plannedValues.size() && entry.plannedValues[index] != nullptr;
                if (static_cast<double>(index) != value && *entry.valueNames[index] != '\0' && !isPlanned) {
                    return static_cast<double>(index);
                }
            }
            return value;
        }
        return value;
    }
} // namespace

int main()
{
    for (const char* text :
         {"di=shipped gi=shipped frame=shipped", "di=nvidia gi=nvidia", "di=converged gi=converged", "di=reference",
          "gi=nvidia frame.indirectMode=nrc", "di=fast", "di=medium", "di=unbiased", "di=ultra",
          "frame.denoiser=off frame.aa=accumulation frame.accumulationFrames=64", "di.temporalOnly=1", "di=tuned gi=tuned",
          "pipeline=targetRis", "pipeline=rtxpt", "pipeline=rtxdi",
          "pipeline=rtxgi", "pipeline=gameBalanced", "pipeline=game", "pipeline=gameSharc", "pipeline=gameRestir",
          "pipeline=gameClean", "pipeline=gameSmooth", "pipeline=solis", "di=solis gi=solis",
          "frame.denoiser=nrdRelax nrd.maxFrames=16 nrd.atrousIterations=4 nrd.antiFirefly=0",
          "frame.directMode=off frame.indirectBounce=off frame.radianceCache=off",
          "frame.radianceCache=sharc", "frame.radianceCache=sharc sharc.capacityShift=20 sharc.debugMode=occupancy"}) {
        const LabConfigParse parse = parseLabConfig(text);
        test::check(parse.config.has_value() && roundTrips(*parse.config),
                    std::format("'{}' round-trips", text).c_str());
    }
    // M8.4: SHaRC is built and pipeline=rtxpt uses RadianceCacheMode::Sharc
    {
        const LabConfigParse parse = parseLabConfig("frame.radianceCache=sharc");
        test::check(parse.config && !parse.isPlanned && parse.config->radianceCache == RadianceCacheMode::Sharc,
                    "frame.radianceCache=sharc parses cleanly (M8.4)");
    }
    // M8.3: legacy alias semantics (di.reference=off must not clobber di.temporalOnly=on) and pipeline= precedence
    {
        const LabConfigParse temporalKeep = parseLabConfig("di.temporalOnly=on di.reference=off");
        test::check(temporalKeep.config &&
                        temporalKeep.config->directMode == DirectMode::RestirDi &&
                        temporalKeep.config->directResampling == DirectResamplingMode::Temporal,
                    "di.reference=off preserves di.temporalOnly=on");
        const LabConfigParse overridePipeline = parseLabConfig("di=medium pipeline=rtxpt");
        test::check(overridePipeline.config &&
                        overridePipeline.config->directMode == DirectMode::RestirDi &&
                        overridePipeline.config->di == RtxdiContext::nvidiaSettings() &&
                        overridePipeline.config->indirectBounce == IndirectBounceMode::RawPt &&
                        overridePipeline.config->radianceCache == RadianceCacheMode::Sharc,
                    "pipeline= applies before di= domain sets");
        const std::array kPresets{
            std::pair{"targetRis", PipelinePreset::EngineTargetRis},
            std::pair{"rtxpt", PipelinePreset::RtxptAnalog},
            std::pair{"rtxdi", PipelinePreset::RtxdiAnalog},
            std::pair{"rtxgi", PipelinePreset::RtxgiAnalog},
            std::pair{"gameBalanced", PipelinePreset::GameBalancedNrc},
            std::pair{"gameSharc", PipelinePreset::GamePureVulkanSharc},
            std::pair{"gameRestir", PipelinePreset::GameRestir},
            std::pair{"gameClean", PipelinePreset::GameCleanMotion},
            std::pair{"gameSmooth", PipelinePreset::GameSmoothQuality},
            std::pair{"solis", PipelinePreset::Solis},
        };
        for (size_t i = 0; i < kPresets.size(); ++i) {
            const auto& [name, preset] = kPresets[i];
            const LabConfigParse parse = parseLabConfig(std::format("pipeline={}", name));
            test::check(parse.config && isSameConfig(*parse.config, pipelinePresetConfig(preset)),
                        std::format("pipeline={} matches pipelinePresetConfig", name).c_str());
            for (size_t j = i + 1; j < kPresets.size(); ++j) {
                test::check(!isSameConfig(pipelinePresetConfig(preset), pipelinePresetConfig(kPresets[j].second)),
                            std::format("pipeline presets {} and {} are distinct", name, kPresets[j].first).c_str());
            }
        }
        {
            LabConfig customBase;
            customBase.glass.maxLayers = 8;
            customBase.nrc.trainingIterations = 3;
            customBase.isJitterEnabled = false;
            customBase.dlssGuides.isSpecularHitDistanceUsed = false;
            customBase.sharc.maxQueryBounces = 1;
            const LabConfigParse preserved = parseLabConfig("pipeline=rtxpt", customBase);
            test::check(preserved.config && preserved.config->directMode == DirectMode::StreamingRis &&
                            preserved.config->radianceCache == RadianceCacheMode::Sharc &&
                            preserved.config->glass.maxLayers == 8 && preserved.config->nrc.trainingIterations == 3 &&
                            !preserved.config->isJitterEnabled &&
                            !preserved.config->dlssGuides.isSpecularHitDistanceUsed &&
                            preserved.config->sharc.maxQueryBounces == 1,
                        "1.0 pipeline= preserves non-preset base fields, dlssGuides, and sharc settings");
        }
        test::check(std::string_view(kLegacyIndirectModes[0].id) == "nrc-restir-gi" &&
                        std::string_view(kLegacyIndirectModes[1].id) == "nrc" &&
                        std::string_view(kLegacyIndirectModes[2].id) == "restir-gi",
                    "ENGINE_INDIRECT_MODE legacy ids stay hyphenated");
    }

    std::set<std::string_view> names;
    for (const LabSwitch& entry : labSwitches()) {
        test::check(names.insert(entry.name).second, std::format("{} is registered once", entry.name).c_str());
        if (entry.notBuilt != nullptr) {
            const LabConfigParse parse = parseLabConfig(std::format("{}=1", entry.name));
            test::check(!parse.config && parse.isPlanned, std::format("{} is refused as planned", entry.name).c_str());
            continue;
        }
        LabConfig config;
        const double before = entry.get(config);
        const double value = otherValue(entry, before);
        entry.set(config, value);
        const std::string text = formatLabConfig(config);
        const LabConfigParse parse = parseLabConfig(text);
        test::check(entry.get(config) != before && parse.config && entry.get(*parse.config) == entry.get(config) &&
                        roundTrips(config),
                    std::format("{}: '{}' round-trips", entry.name, text).c_str());
    }

    {
        const LabConfigParse parse = parseLabConfig("di.spatialSamples=4 di=nvidia");
        test::check(parse.config && parse.config->di.spatialSamples == 4 &&
                        parse.config->di.isPermutationSamplingEnabled ==
                            RtxdiContext::nvidiaSettings().isPermutationSamplingEnabled,
                    "sets apply before overrides");
    }
    for (const char* text : {"di.spatialSample=2", "di.spatialSamples=two", "gi.temporalCorrection=pairwise",
                             "di=nvidiaa", "spatialSamples"}) {
        const LabConfigParse parse = parseLabConfig(text);
        test::check(!parse.config && !parse.isPlanned && !parse.error.empty(),
                    std::format("'{}' is refused: {}", text, parse.error).c_str());
    }

    // NVIDIA's presets (UserInterface.cpp UIData::ApplyPreset); spatial counts normalized to the stratified walk
    using Preset = RtxdiContext::QualityPreset;
    test::check(RtxdiContext::nvidiaSettings() == RtxdiContext::nvidiaPreset(Preset::Medium),
                "the NVIDIA defaults are the Medium preset");
    test::check(RtxdiContext::defaultSettings() == RtxdiContext::nvidiaSettings() &&
                    RtxdiContext::defaultGiSettings() == RtxdiContext::nvidiaGiSettings() &&
                    LabConfig{}.directMode == DirectMode::RestirDi &&
                    LabConfig{}.directResampling == DirectResamplingMode::TemporalAndSpatial &&
                    LabConfig{}.indirectBounce == IndirectBounceMode::RawPt &&
                    LabConfig{}.radianceCache == RadianceCacheMode::Nrc,
                "the shipped settings are NVIDIA's, in Raw 1-Bounce PT + NRC mode");
    {
        const RtxdiContext::Settings fast = RtxdiContext::nvidiaPreset(Preset::Fast);
        test::check(fast.localLightSamplingMode == ReSTIRDI_LocalLightSamplingMode::Power_RIS &&
                        fast.localLightSamples[std::to_underlying(ReSTIRDI_LocalLightSamplingMode::Power_RIS)] == 4 &&
                        fast.brdfSamples == 0 &&
                        fast.temporalBiasCorrection == ReSTIRDI_TemporalBiasCorrectionMode::Off &&
                        fast.spatialBiasCorrection == ReSTIRDI_SpatialBiasCorrectionMode::Off &&
                        fast.spatialSamples == 2 && fast.disocclusionBoostSamples == 2 && fast.isBoilingFilterEnabled,
                    "Fast preset");
        const RtxdiContext::Settings unbiased = RtxdiContext::nvidiaPreset(Preset::Unbiased);
        test::check(unbiased.localLightSamplingMode == ReSTIRDI_LocalLightSamplingMode::Uniform &&
                        unbiased.spatialBiasCorrection == ReSTIRDI_SpatialBiasCorrectionMode::Raytraced &&
                        !unbiased.isBoilingFilterEnabled && !unbiased.isVisibilityShortcutEnabled &&
                        !unbiased.isFinalVisibilityReused && unbiased.disocclusionBoostSamples == 8,
                    "Unbiased preset");
        const LabConfigParse parse = parseLabConfig("di=ultra");
        test::check(parse.config && parse.config->di == RtxdiContext::nvidiaPreset(Preset::Ultra),
                    "di=ultra is the Ultra preset");
    }

    // the settings window: every row edits a registered switch, and every switch an NVIDIA preset, pipeline preset
    // or the converged set changes has a row to highlight (nvidia_settings_layout.md §5)
    for (const SettingsRows rows : settingsRows::kAll) {
        for (const SettingsRow& row : rows) {
            test::check(findLabSwitch(row.switchName) != nullptr,
                        std::format("settings row {} is a lab switch", row.switchName).c_str());
        }
    }
    std::vector<LabConfig> comparisons;
    for (const Preset preset : {Preset::Fast, Preset::Medium, Preset::Unbiased, Preset::Ultra, Preset::Reference}) {
        LabConfig config;
        config.di = RtxdiContext::nvidiaPreset(preset);
        config.directMode = DirectMode::RestirDi;
        config.directResampling =
            preset == Preset::Reference ? DirectResamplingMode::Reference : DirectResamplingMode::TemporalAndSpatial;
        config.gi = RtxdiContext::nvidiaGiSettings();
        config.indirectBounce = IndirectBounceMode::RestirGi;
        config.radianceCache = RadianceCacheMode::Off;
        config.dlss.quality = Dlss::Quality::Dlaa;
        comparisons.push_back(config);
    }
    for (const PipelinePreset preset :
         {PipelinePreset::EngineTargetRis, PipelinePreset::RtxptAnalog, PipelinePreset::RtxdiAnalog,
          PipelinePreset::RtxgiAnalog, PipelinePreset::GameBalancedNrc, PipelinePreset::GamePureVulkanSharc,
          PipelinePreset::GameRestir, PipelinePreset::GameCleanMotion, PipelinePreset::GameSmoothQuality,
          PipelinePreset::Solis}) {
        comparisons.push_back(pipelinePresetConfig(preset));
    }
    comparisons.emplace_back();
    comparisons.back().di = RtxdiContext::tunedSettings();
    comparisons.back().gi = RtxdiContext::tunedGiSettings();
    comparisons.back().indirectBounce = IndirectBounceMode::RestirGi;
    comparisons.back().radianceCache = RadianceCacheMode::Nrc;
    comparisons.emplace_back();
    comparisons.back().di = RtxdiContext::convergedSettings();
    comparisons.back().gi = RtxdiContext::convergedGiSettings();
    for (const LabConfig& comparison : comparisons) {
        for (const LabSwitchValue& difference : differingSwitches(comparison, LabConfig{})) {
            test::check(settingsRows::hasRow(difference.entry->name),
                        std::format("{} has a settings row", difference.entry->name).c_str());
        }
    }
    // M8.2 S5 (C-NS-1) + M8.3: Compare with Shipped highlights nothing; Compare with NVIDIA Medium highlights exactly
    // {frame.indirectBounce, frame.radianceCache, frame.dlssQuality} and closed-section counts match deduplicated
    // settingsRows
    {
        const LabConfig shipped{};
        test::check(differingSwitches(shipped, shipped).empty(), "Compare with Shipped highlights 0 rows");
        const LabConfig& nvidiaMedium = comparisons[1];
        const std::vector<LabSwitchValue> mediumDiff = differingSwitches(nvidiaMedium, shipped);
        std::set<std::string_view> mediumDiffNames;
        for (const LabSwitchValue& diff : mediumDiff) {
            mediumDiffNames.insert(diff.entry->name);
        }
        const std::set<std::string_view> expectedMediumDiff{"frame.indirectBounce", "frame.radianceCache",
                                                            "frame.dlssQuality"};
        test::check(mediumDiffNames == expectedMediumDiff,
                    "Compare with NVIDIA Medium highlights exact {frame.indirectBounce, frame.radianceCache, "
                    "frame.dlssQuality}");
        // closed section distinct counts (with Show Advanced Settings on/off): shared DI/GI thresholds count once
        const auto countSection = [](const std::vector<LabSwitchValue>& diffs,
                                     std::initializer_list<SettingsRows> lists, bool showAdvanced) -> uint32_t {
            std::set<std::string_view> seen;
            for (const SettingsRows rows : lists) {
                for (const SettingsRow& row : rows) {
                    if (row.isAdvanced && !showAdvanced) {
                        continue;
                    }
                    for (const LabSwitchValue& diff : diffs) {
                        if (std::string_view(diff.entry->name) == row.switchName) {
                            seen.insert(row.switchName);
                        }
                    }
                }
            }
            return static_cast<uint32_t>(seen.size());
        };
        using namespace settingsRows;
        test::check(countSection(mediumDiff, {kPipeline}, false) == 2 &&
                        countSection(mediumDiff, {kIndirect, kIndirectReuse, kIndirectNrc, kIndirectSharc,
                                                  kIndirectTemporal, kIndirectSpatial, kIndirectEngine,
                                                  kIndirectPtProfile},
                                     false) == 0 &&
                        countSection(mediumDiff, {kDenoising, kDenoisingDlss}, false) == 1 &&
                        countSection(mediumDiff, {kDirect, kDirectLocalLights, kDirectInitial, kDirectTemporal,
                                                  kDirectSpatial, kDirectFinal, kDirectEngine},
                                     true) == 0,
                    "Compare with NVIDIA Medium closed-section counts (Pipeline=2, Indirect=0, Denoising=1, Direct=0)");
        // shared threshold deduplication: editing di.depthThreshold appears in both kDirectTemporal and kDirectSpatial
        LabConfig thresholdEdit{};
        thresholdEdit.di.depthThreshold = shipped.di.depthThreshold + 0.1f;
        const std::vector<LabSwitchValue> thresholdDiff = differingSwitches(shipped, thresholdEdit);
        test::check(countSection(thresholdDiff, {kDirectTemporal, kDirectSpatial}, false) == 0 &&
                        countSection(thresholdDiff, {kDirectTemporal, kDirectSpatial}, true) == 1,
                    "shared advanced DI threshold hidden when !showAdvanced and counted once when showAdvanced");
    }

    std::set<std::string_view> caseNames;
    for (const LabCase& labCase : kLabCases) {
        test::check(caseNames.insert(labCase.name).second && labCase.kinds != 0,
                    std::format("case {} is unique and has kinds", labCase.name).c_str());
    }
    for (const char* name : {"sponza.curtain", "cafe.bar"}) {
        const LabCase* labCase = findLabCase(name);
        test::check(labCase != nullptr && labCase->notBuilt == nullptr && labCase->framing == LabFraming::Pose,
                    std::format("user test scene {} is built and framed by pose", name).c_str());
    }
    test::check(checkPoses(CheckScene::Sponza).size() == 3 &&
                    std::string_view(checkPoses(CheckScene::Sponza)[2].name) == "curtain" &&
                    checkPoses(CheckScene::BistroCafe).size() == 3 &&
                    std::string_view(checkPoses(CheckScene::BistroCafe)[2].name) == "cafe bar",
                "checkPoses exposes sponza curtain and bistro cafe bar");
    const std::vector<std::string> planNames = allPlanNames();
    test::check(planNames.size() > kBuiltInPlanNames.size(), "discovered .lab plan files under tests/lab");
    for (const std::string& name : planNames) {
        const LabPlanParse parse = loadLabPlan(name);
        test::check(parse.plan.has_value() && !parse.plan->entries.empty(),
                    std::format("plan {} parses{}{}", name, parse.error.empty() ? "" : ": ", parse.error).c_str());
        if (parse.plan) {
            for (const std::string& skipped : parse.plan->skipped) {
                std::printf("       %s skips %s\n", name.c_str(), skipped.c_str());
            }
        }
    }
    // the runner's expansion without a device: every run, floor, comparison and cost request of each plan
    for (const std::string& name : planNames) {
        bool isExpanded = true;
        try {
            const EngineLab lab(name);
        } catch (const std::exception& error) {
            std::printf("       %s\n", error.what());
            isExpanded = false;
        }
        test::check(isExpanded, std::format("plan {} expands", name).c_str());
    }
    {
        const LabPlanParse parse = parseLabPlan("typo", "cases cafe.tables\nsets di.spatialSample=2\n");
        test::check(!parse.plan && parse.error.contains("line 2"), "a plan typo is refused with its line");
    }
    return test::finish();
}
