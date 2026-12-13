#ifndef ENGINE_LIGHTING_REGIR_VIEW_SLANG
#define ENGINE_LIGHTING_REGIR_VIEW_SLANG

// Shared BDA views for RTXDI 3.2 presampling & ReGIR Onion:
// - RtxdiRisBufferView : bounds-checked uint2* BDA view backing RTXDI_RIS_BUFFER
// - RegirParametersView: 8-byte BDA view around ReGIR_Parameters preventing Slang 2026.22.1 from copying the 1.3 KB
//   52-ring struct into thread-local OpVariable Function memory on every by-value call (M6 §4 workaround).
// Include <Rtxdi/RtxdiParameters.h> BEFORE this header, then `#define ReGIR_Parameters RegirParametersView`
// immediately before including ReGIRSampling.hlsli / InitialSampling.hlsli / PresamplingFunctions.hlsli.

struct RtxdiRisBufferView
{
    uint2* ptr;
    uint capacity;

    __subscript(uint index) -> uint2
    {
        get
        {
            if (ptr == (uint2*)0 || index >= capacity)
            {
                return uint2(0u, 0u);
            }
            return ptr[index];
        }
        set
        {
            if (ptr != (uint2*)0 && index < capacity)
            {
                ptr[index] = newValue;
            }
        }
    }
};

struct RegirOnionLayersView
{
    ReGIR_OnionParameters* ptr;

    __subscript(int i) -> ReGIR_OnionLayerGroup
    {
        get { return ptr->layers[i]; }
    }
    __subscript(uint i) -> ReGIR_OnionLayerGroup
    {
        get { return ptr->layers[i]; }
    }
};

struct RegirOnionRingsView
{
    ReGIR_OnionParameters* ptr;

    __subscript(int i) -> ReGIR_OnionRing
    {
        get { return ptr->rings[i]; }
    }
    __subscript(uint i) -> ReGIR_OnionRing
    {
        get { return ptr->rings[i]; }
    }
};

struct RegirOnionParametersView
{
    ReGIR_OnionParameters* ptr;

    property uint numLayerGroups
    {
        get { return ptr->numLayerGroups; }
    }
    property float cubicRootFactor
    {
        get { return ptr->cubicRootFactor; }
    }
    property float linearFactor
    {
        get { return ptr->linearFactor; }
    }
    property RegirOnionLayersView layers
    {
        get
        {
            RegirOnionLayersView v;
            v.ptr = ptr;
            return v;
        }
    }
    property RegirOnionRingsView rings
    {
        get
        {
            RegirOnionRingsView v;
            v.ptr = ptr;
            return v;
        }
    }
};

struct RegirParametersView
{
    ReGIR_Parameters* ptr;

    property ReGIR_CommonParameters commonParams
    {
        get { return ptr->commonParams; }
    }
    property ReGIR_GridParameters gridParams
    {
        get { return ptr->gridParams; }
    }
    property RegirOnionParametersView onionParams
    {
        get
        {
            RegirOnionParametersView v;
            v.ptr = &ptr->onionParams;
            return v;
        }
    }
};

RegirParametersView makeRegirParametersView(uint64_t addr)
{
    RegirParametersView view;
    view.ptr = bdaPtr<ReGIR_Parameters>(addr);
    return view;
}

#endif
