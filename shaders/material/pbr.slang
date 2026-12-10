#ifndef ENGINE_MATERIAL_PBR_SLANG
#define ENGINE_MATERIAL_PBR_SLANG

#include "types.slang"
#include "core/binding.slang"
#include "core/frame.slang"

float2 applyUvMatrix(GpuUvMatrix m, float2 uv)
{
    float3 p = float3(uv, 1.0);
    return float2(dot(m.row0, p), dot(m.row1, p));
}

// glTF base color: factor * texture * vertex color
float4 sampleBaseColor(GpuFrameRoot root, GpuMaterial material, float2 uv, float3 vertexColor)
{
    float4 color = material.baseColorFactor * float4(vertexColor, 1.0);
    if (material.baseColorTex != kNoneIndex && material.baseColorSamp != kNoneIndex)
    {
        float2 sampleUv = uv;
        if (material.extensionIndex != kNoneIndex)
        {
            GpuMaterialExtension* ext = materialExtensionPtr(root, material.extensionIndex);
            if ((ext.flags & kMaterialExtFlagUvTransformBaseColor) != 0)
            {
                sampleUv = applyUvMatrix(ext.uvMatrices[0], uv);
            }
        }
        color *= tex2D(material.baseColorTex).Sample(samplerOf(material.baseColorSamp), sampleUv);
    }
    return color;
}

#endif
