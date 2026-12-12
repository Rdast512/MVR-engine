#pragma once

#include <array>
#include <string_view>

#include <glm/vec3.hpp>

struct PbrAssetCase
{
    std::string_view id;
    std::string_view group;
    // path relative to repository root (parent of ENGINE_MODELS_DIR)
    std::string_view relativePath;
    // camera offset direction from bounding-sphere center (auto-framed unless useExplicitPose is true)
    glm::vec3 viewDir{0.0f, 0.08f, 1.0f};
    float distanceScale = 1.15f;
    bool useExplicitPose = false;
    glm::vec3 explicitPos{0.0f};
    glm::vec3 explicitTarget{0.0f};
};

// Curated glTF 2.0 PBR test suite + Sponza (spec/v1/M0_testing_and_validation.md M0.4).
inline constexpr std::array kPbrAssetCases = {
    // Core Metallic-Roughness & BRDF
    PbrAssetCase{
        .id = "MetalRoughSpheres",
        .group = "core_brdf",
        .relativePath = "gltf/2.0/MetalRoughSpheres/glTF/MetalRoughSpheres.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },
    PbrAssetCase{
        .id = "MetalRoughSpheresNoTextures",
        .group = "core_brdf",
        .relativePath = "gltf/2.0/MetalRoughSpheresNoTextures/glTF/MetalRoughSpheresNoTextures.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },
    PbrAssetCase{
        .id = "DamagedHelmet",
        .group = "core_brdf",
        .relativePath = "gltf/2.0/DamagedHelmet/glTF/DamagedHelmet.gltf",
        .viewDir = {0.35f, 0.15f, 0.92f},
        .distanceScale = 1.25f,
    },

    // Normals, Tangents & Winding
    PbrAssetCase{
        .id = "NormalTangentTest",
        .group = "normals_winding",
        .relativePath = "gltf/2.0/NormalTangentTest/glTF-Binary/NormalTangentTest.glb",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },
    PbrAssetCase{
        .id = "NormalTangentMirrorTest",
        .group = "normals_winding",
        .relativePath = "gltf/2.0/NormalTangentMirrorTest/glTF-Binary/NormalTangentMirrorTest.glb",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },
    PbrAssetCase{
        .id = "NegativeScaleTest",
        .group = "normals_winding",
        .relativePath = "gltf/2.0/NegativeScaleTest/glTF/NegativeScaleTest.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.20f,
    },
    PbrAssetCase{
        .id = "TwoSidedPlane",
        .group = "normals_winding",
        .relativePath = "gltf/2.0/TwoSidedPlane/glTF/TwoSidedPlane.gltf",
        .viewDir = {0.25f, 0.35f, 0.90f},
        .distanceScale = 1.25f,
    },

    // UVs, Transforms & Encoding
    PbrAssetCase{
        .id = "MultiUVTest",
        .group = "uvs_encoding",
        .relativePath = "gltf/2.0/MultiUVTest/glTF/MultiUVTest.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.20f,
    },
    PbrAssetCase{
        .id = "TextureTransformTest",
        .group = "uvs_encoding",
        .relativePath = "gltf/2.0/TextureTransformTest/glTF/TextureTransformTest.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },
    PbrAssetCase{
        .id = "TextureTransformMultiTest",
        .group = "uvs_encoding",
        .relativePath = "gltf/2.0/TextureTransformMultiTest/glTF/TextureTransformMultiTest.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },
    PbrAssetCase{
        .id = "TextureEncodingTest",
        .group = "uvs_encoding",
        .relativePath = "gltf/2.0/TextureEncodingTest/glTF/TextureEncodingTest.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },
    PbrAssetCase{
        .id = "TextureSettingsTest",
        .group = "uvs_encoding",
        .relativePath = "gltf/2.0/TextureSettingsTest/glTF/TextureSettingsTest.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },
    PbrAssetCase{
        .id = "VertexColorTest",
        .group = "uvs_encoding",
        .relativePath = "gltf/2.0/VertexColorTest/glTF/VertexColorTest.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },

    // Alpha & OMM
    PbrAssetCase{
        .id = "AlphaBlendModeTest",
        .group = "alpha_omm",
        .relativePath = "gltf/2.0/AlphaBlendModeTest/glTF/AlphaBlendModeTest.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },

    // PBR-Next KHR Extensions
    PbrAssetCase{
        .id = "UnlitTest",
        .group = "pbr_next",
        .relativePath = "gltf/2.0/UnlitTest/glTF/UnlitTest.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },
    PbrAssetCase{
        .id = "EmissiveStrengthTest",
        .group = "pbr_next",
        .relativePath = "gltf/2.0/EmissiveStrengthTest/glTF/EmissiveStrengthTest.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },
    PbrAssetCase{
        .id = "SpecGlossVsMetalRough",
        .group = "pbr_next",
        .relativePath = "gltf/2.0/SpecGlossVsMetalRough/glTF/SpecGlossVsMetalRough.gltf",
        .viewDir = {0.0f, 0.15f, 0.99f},
        .distanceScale = 1.15f,
    },
    PbrAssetCase{
        .id = "SpecularTest",
        .group = "pbr_next",
        .relativePath = "gltf/2.0/SpecularTest/glTF/SpecularTest.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },
    PbrAssetCase{
        .id = "ClearCoatTest",
        .group = "pbr_next",
        .relativePath = "gltf/2.0/ClearCoatTest/glTF/ClearCoatTest.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },
    PbrAssetCase{
        .id = "ClearcoatSphere",
        .group = "pbr_next",
        .relativePath = "gltf/2.0/ClearcoatSphere/glTF/ClearcoatSphere.gltf",
        .viewDir = {0.25f, 0.15f, 0.95f},
        .distanceScale = 1.25f,
    },
    PbrAssetCase{
        .id = "SheenChair",
        .group = "pbr_next",
        .relativePath = "gltf/2.0/SheenChair/glTF/SheenChair.gltf",
        .viewDir = {0.45f, 0.25f, 0.85f},
        .distanceScale = 1.25f,
    },
    PbrAssetCase{
        .id = "SheenCloth",
        .group = "pbr_next",
        .relativePath = "gltf/2.0/SheenCloth/glTF/SheenCloth.gltf",
        .viewDir = {0.0f, 0.35f, 0.94f},
        .distanceScale = 1.20f,
    },
    PbrAssetCase{
        .id = "IridescenceDielectricSpheres",
        .group = "pbr_next",
        .relativePath = "gltf/2.0/IridescenceDielectricSpheres/glTF/IridescenceDielectricSpheres.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },
    PbrAssetCase{
        .id = "IridescenceMetallicSpheres",
        .group = "pbr_next",
        .relativePath = "gltf/2.0/IridescenceMetallicSpheres/glTF/IridescenceMetallicSpheres.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },

    // Lights & Instancing
    PbrAssetCase{
        .id = "LightsPunctualLamp",
        .group = "lights_instancing",
        .relativePath = "gltf/2.0/LightsPunctualLamp/glTF/LightsPunctualLamp.gltf",
        .viewDir = {0.45f, 0.25f, 0.85f},
        .distanceScale = 1.25f,
    },
    PbrAssetCase{
        .id = "SimpleInstancing",
        .group = "lights_instancing",
        .relativePath = "gltf/2.0/SimpleInstancing/glTF/SimpleInstancing.gltf",
        .viewDir = {0.35f, 0.25f, 0.90f},
        .distanceScale = 1.20f,
    },

    // Transmission (1.0 fallback / future path-traced transmission)
    PbrAssetCase{
        .id = "TransmissionTest",
        .group = "transmission",
        .relativePath = "gltf/2.0/TransmissionTest/glTF/TransmissionTest.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },
    PbrAssetCase{
        .id = "AttenuationTest",
        .group = "transmission",
        .relativePath = "gltf/2.0/AttenuationTest/glTF/AttenuationTest.gltf",
        .viewDir = {0.0f, 0.0f, 1.0f},
        .distanceScale = 1.15f,
    },

    // Full Scenes
    PbrAssetCase{
        .id = "Sponza",
        .group = "full_scenes",
        .relativePath = "models/Sponza/Sponza.gltf",
        .useExplicitPose = true,
        .explicitPos = {3.3f, 2.4f, 5.1f},
        .explicitTarget = {0.0f, 0.0f, 0.0f},
    },
};
