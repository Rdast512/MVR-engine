module counters;

// one atomic per wave for the stats of the self-test passes (motion_check, rt_check)

public void waveCount(inout uint counter, bool predicate)
{
    const uint count = WaveActiveCountBits(predicate);
    if (WaveIsFirstLane() && count > 0)
    {
        InterlockedAdd(counter, count);
    }
}

// non-negative floats order like their bits; non-finite values map to +inf so NaN/Inf always fails host limits
public void waveMax(inout uint counterBits, float value)
{
    const float safe = isfinite(value) ? value : asfloat(0x7F800000u);
    const float wave = WaveActiveMax(safe);
    if (WaveIsFirstLane() && wave > 0.0)
    {
        InterlockedMax(counterBits, asuint(wave));
    }
}
