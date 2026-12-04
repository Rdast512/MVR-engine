#pragma once

#include <array>
#include <span>
#include <string_view>

// the settings window's tree (spec/features/planned/nvidia_settings_layout.md §2, §5): the lab switches each section
// and node edits, so a closed section can count its highlighted rows. Every row that edits a setting names its switch
// here (asserted while drawing). No ImGui: lab_registry_test checks the tables against the registry
struct SettingsRow
{
    const char* switchName;
    // drawn only with Show Advanced Settings, as NVIDIA's
    bool isAdvanced = false;
};
using SettingsRows = std::span<const SettingsRow>;

namespace settingsRows
{
    // Pipeline toggles (spec/m8/m8_3_pipeline_toggles.md §6.2)
    inline constexpr std::array<SettingsRow, 3> kPipeline{
        {{"frame.directMode"}, {"frame.indirectBounce"}, {"frame.radianceCache"}}};
    // M9 Game Mode quality & stability controls (spec/m9/README.md §4 M9.6, spec/m9/m9_followup.md)
    inline constexpr std::array<SettingsRow, 26> kGameMode{{{"game.stbn"},
                                                            {"game.diDecorrelation"},
                                                            {"game.diDecorrelationFactor"},
                                                            {"game.preExposure"},
                                                            {"game.psr"},
                                                            {"game.psrRoughnessThreshold"},
                                                            {"game.dominantLights"},
                                                            {"game.secondaryDominant"},
                                                            {"game.regirBiasFix"},
                                                            {"game.lightSampling"},
                                                            {"game.indirectSplit"},
                                                            {"game.indirectBounces"},
                                                            {"game.pathRoughnessReg"},
                                                            {"game.pathRoughnessFloor"},
                                                            {"game.sharcGlossyBounce2"},
                                                            {"game.sharcAntiLeak"},
                                                            {"game.nrcSteadyQuiet"},
                                                            {"game.secondaryDiffuseOnly"},
                                                            {"game.emissiveTailMode"},
                                                            {"game.maxSpecTraceRoughness"},
                                                            {"game.earlyCacheDiffuse"},
                                                            {"game.fastSecondaryHit"},
                                                            {"game.glassMode"},
                                                            {"game.preDenoiserSoftClamp"},
                                                            {"game.indirectResolution"},
                                                            {"game.staticTriangleBlas"}}};
    // Scene
    inline constexpr std::array<SettingsRow, 1> kScene{{{"glass.pass"}}};
    inline constexpr std::array<SettingsRow, 6> kSceneEngine{{{"glass.maxLayers"},
                                                              {"glass.reflection"},
                                                              {"glass.diffuseShare"},
                                                              {"glass.emission"},
                                                              {"glass.shadowTransmittance"},
                                                              {"glass.blendGuides"}}};
    // General Rendering
    inline constexpr std::array<SettingsRow, 1> kGeneral{{{"frame.jitter"}}};
    inline constexpr std::array<SettingsRow, 1> kGeneralEngine{{{"rt.prevTlas"}}};
    // Direct Lighting: Resampling Mode edits frame.directResampling
    inline constexpr std::array<SettingsRow, 1> kDirect{{{"frame.directResampling"}}};
    inline constexpr std::array<SettingsRow, 2> kDirectLocalLights{{{"di.sampling"}, {"di.localSamples"}}};
    inline constexpr std::array<SettingsRow, 3> kDirectInitial{
        {{"di.brdfSamples"}, {"di.infiniteSamples"}, {"di.initialVisibility"}}};
    inline constexpr std::array<SettingsRow, 8> kDirectTemporal{{{"di.fallback"},
                                                                 {"di.permutation"},
                                                                 {"di.temporalCorrection"},
                                                                 {"di.depthThreshold", true},
                                                                 {"di.normalThreshold", true},
                                                                 {"di.history"},
                                                                 {"di.boilingFilter"},
                                                                 {"di.boilingStrength"}}};
    inline constexpr std::array<SettingsRow, 7> kDirectSpatial{{{"di.spatialSampling"},
                                                                {"di.spatialCorrection"},
                                                                {"di.spatialSamples"},
                                                                {"di.boostSamples"},
                                                                {"di.radius"},
                                                                {"di.depthThreshold", true},
                                                                {"di.normalThreshold", true}}};
    inline constexpr std::array<SettingsRow, 2> kDirectFinal{{{"di.visibilityShortcut"}, {"di.finalVisibilityReuse"}}};
    inline constexpr std::array<SettingsRow, 4> kDirectEngine{
        {{"di.exactInfinite"}, {"di.boostHistory"}, {"di.materialTest"}, {"di.perPixelLightTiles"}}};
    // Indirect Lighting
    inline constexpr std::array<SettingsRow, 4> kIndirect{
        {{"gi.roughnessFloor"}, {"gi.finalVisibility"}, {"gi.finalMis"}, {"gi.pathLocalLightSamples"}}};
    inline constexpr std::array<SettingsRow, 1> kIndirectReuse{{{"gi.secondaryResampling"}}};
    inline constexpr std::array<SettingsRow, 6> kIndirectNrc{{{"nrc.training"},
                                                              {"nrc.trainingBounces"},
                                                              {"nrc.skipDeltaVertices"},
                                                              {"nrc.heuristicThreshold"},
                                                              {"nrc.maxAverageRadiance"},
                                                              {"nrc.resolveMode"}}};
    inline constexpr std::array<SettingsRow, 15> kIndirectSharc{{{"sharc.update"},
                                                                 {"sharc.resolve"},
                                                                 {"sharc.updateCamera"},
                                                                 {"sharc.downscale"},
                                                                 {"sharc.capacityShift"},
                                                                 {"sharc.sceneScale"},
                                                                 {"sharc.accumulationFrames"},
                                                                 {"sharc.staleFrames"},
                                                                 {"sharc.updateBounces"},
                                                                 {"sharc.queryBounces"},
                                                                 {"sharc.updateLightSamples"},
                                                                 {"sharc.minRoughness"},
                                                                 {"sharc.fireflyClamp"},
                                                                 {"sharc.materialDemodulation"},
                                                                 {"sharc.debugMode"}}};
    inline constexpr std::array<SettingsRow, 9> kIndirectTemporal{{{"gi.depthThreshold"},
                                                                   {"gi.normalThreshold"},
                                                                   {"gi.age"},
                                                                   {"gi.history"},
                                                                   {"gi.permutation"},
                                                                   {"gi.fallback"},
                                                                   {"gi.temporalCorrection"},
                                                                   {"gi.boilingFilter"},
                                                                   {"gi.boilingStrength"}}};
    inline constexpr std::array<SettingsRow, 5> kIndirectSpatial{{{"gi.spatialSamples"},
                                                                  {"gi.radius"},
                                                                  {"gi.depthThreshold"},
                                                                  {"gi.normalThreshold"},
                                                                  {"gi.spatialCorrection"}}};
    inline constexpr std::array<SettingsRow, 4> kIndirectEngine{
        {{"gi.fireflyClamp"}, {"gi.exactInfinite"}, {"nrc.idleTrainingFrames"}, {"nrc.iterations"}}};
    inline constexpr std::array<SettingsRow, 11> kIndirectPtProfile{{{"gi.decorrelation"},
                                                                     {"gi.decorrelationFactor"},
                                                                     {"gi.decorrelationExponent"},
                                                                     {"gi.decorrelationEma"},
                                                                     {"gi.fireflyReplacement"},
                                                                     {"gi.fireflyStrength"},
                                                                     {"gi.fullTileBoiling"},
                                                                     {"gi.fireflyBound"},
                                                                     {"gi.fireflyMultiplyBound"},
                                                                     {"gi.duplicationReduction"},
                                                                     {"gi.historyReductionStrength"}}};
    // Denoising
    inline constexpr std::array<SettingsRow, 1> kDenoising{{{"frame.denoiser"}}};
    inline constexpr std::array<SettingsRow, 6> kDenoisingDlss{{{"frame.dlssQuality"},
                                                                {"frame.dlssPreset"},
                                                                {"frame.dlssSpecularHitDistance"},
                                                                {"frame.dlssDiffuseHitDistance"},
                                                                {"frame.dlssReflectionMVs"},
                                                                {"frame.dlssDisocclusionMask"}}};
    inline constexpr std::array<SettingsRow, 12> kDenoisingNrd{{{"nrd.maxFrames"},
                                                                {"nrd.maxFastFrames"},
                                                                {"nrd.diffuseBlur"},
                                                                {"nrd.specularBlur"},
                                                                {"nrd.minHitDistWeight"},
                                                                {"nrd.diffusePhi"},
                                                                {"nrd.specularPhi"},
                                                                {"nrd.atrousIterations"},
                                                                {"nrd.depthThreshold"},
                                                                {"nrd.lobeAngle"},
                                                                {"nrd.roughnessFraction"},
                                                                {"nrd.antiFirefly"}}};
    // Post-Processing
    inline constexpr std::array<SettingsRow, 2> kPost{{{"frame.aa"}, {"frame.accumulationFrames"}}};

    inline constexpr std::array<SettingsRows, 25> kAll{
        kPipeline,       kGameMode,          kScene,         kSceneEngine,      kGeneral,       kGeneralEngine,
        kDirect,
        kDirectLocalLights, kDirectInitial,  kDirectTemporal, kDirectSpatial,   kDirectFinal,   kDirectEngine,
        kIndirect,       kIndirectReuse,     kIndirectNrc,   kIndirectSharc,    kIndirectTemporal, kIndirectSpatial,
        kIndirectEngine, kIndirectPtProfile, kDenoising,     kDenoisingDlss,    kDenoisingNrd,  kPost};

    // the switch has a row in the window
    [[nodiscard]] inline bool hasRow(std::string_view switchName)
    {
        for (const SettingsRows rows : kAll) {
            for (const SettingsRow& row : rows) {
                if (switchName == row.switchName) {
                    return true;
                }
            }
        }
        return false;
    }
} // namespace settingsRows
