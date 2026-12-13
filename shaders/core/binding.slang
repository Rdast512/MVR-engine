#ifndef ENGINE_CORE_BINDING_SLANG
#define ENGINE_CORE_BINDING_SLANG

#include "types.slang"

// kNoneIndex is not a heap index: callers check it first (see sampleBaseColor)
Texture2D tex2D(uint heapIndex)
{
    return getDescriptorFromHandle(DescriptorHandle<Texture2D>(uint2(heapIndex, 0)));
}

Texture2D<float> tex2DFloat(uint heapIndex)
{
    return getDescriptorFromHandle(DescriptorHandle<Texture2D<float>>(uint2(heapIndex, 0)));
}

Texture2D<uint> tex2DUint(uint heapIndex)
{
    return getDescriptorFromHandle(DescriptorHandle<Texture2D<uint>>(uint2(heapIndex, 0)));
}

Texture2D<uint4> tex2DUint4(uint heapIndex)
{
    return getDescriptorFromHandle(DescriptorHandle<Texture2D<uint4>>(uint2(heapIndex, 0)));
}

Texture2D<int2> tex2DInt2(uint heapIndex)
{
    return getDescriptorFromHandle(DescriptorHandle<Texture2D<int2>>(uint2(heapIndex, 0)));
}

Texture2DMS<float> tex2DMSFloat(uint heapIndex)
{
    return getDescriptorFromHandle(DescriptorHandle<Texture2DMS<float>>(uint2(heapIndex, 0)));
}

RWTexture2D<float> rwTex2DFloat(uint heapIndex)
{
    return getDescriptorFromHandle(DescriptorHandle<RWTexture2D<float>>(uint2(heapIndex, 0)));
}

RWTexture2D<float2> rwTex2DFloat2(uint heapIndex)
{
    return getDescriptorFromHandle(DescriptorHandle<RWTexture2D<float2>>(uint2(heapIndex, 0)));
}

RWTexture2D<float4> rwTex2DFloat4(uint heapIndex)
{
    return getDescriptorFromHandle(DescriptorHandle<RWTexture2D<float4>>(uint2(heapIndex, 0)));
}

RWTexture2D<int2> rwTex2DInt2(uint heapIndex)
{
    return getDescriptorFromHandle(DescriptorHandle<RWTexture2D<int2>>(uint2(heapIndex, 0)));
}

RWTexture2D<uint> rwTex2DUint(uint heapIndex)
{
    return getDescriptorFromHandle(DescriptorHandle<RWTexture2D<uint>>(uint2(heapIndex, 0)));
}

RWTexture2D<uint4> rwTex2DUint4(uint heapIndex)
{
    return getDescriptorFromHandle(DescriptorHandle<RWTexture2D<uint4>>(uint2(heapIndex, 0)));
}

SamplerState samplerOf(uint heapIndex)
{
    return getDescriptorFromHandle(DescriptorHandle<SamplerState>(uint2(heapIndex, 0)));
}

T* bdaPtr<T>(uint64_t address)
{
    return reinterpret<T*>(address);
}

#endif
