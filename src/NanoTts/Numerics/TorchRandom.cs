namespace NanoTts.Numerics;

/// <summary>
/// PyTorch's CPU generator: MT19937 seeded as torch.manual_seed does, and torch.randn's float32 normal_fill (uniforms of
/// 24 bits, Box-Muller over blocks of 16, the last block recomputed from fresh uniforms when the length is not a multiple
/// of 16). Matches torch.randn(n) for n ≥ 16 to within an ulp (PyTorch's own vectorised log/sin/cos differ by that much).
/// </summary>
internal sealed class TorchRandom
{
    private const int N = 624, M = 397;
    private readonly uint[] _mt = new uint[N];
    private int _index;

    public TorchRandom(ulong seed) => Seed(seed);

    public void Seed(ulong seed)
    {
        _mt[0] = (uint)(seed & 0xffffffff);
        for (int i = 1; i < N; i++)
            _mt[i] = 1812433253u * (_mt[i - 1] ^ (_mt[i - 1] >> 30)) + (uint)i;
        _index = N;
    }

    public uint NextUInt32()
    {
        if (_index >= N) Twist();
        uint y = _mt[_index++];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= y >> 18;
        return y;
    }

    private void Twist()
    {
        for (int i = 0; i < N; i++)
        {
            uint y = (_mt[i] & 0x80000000u) | (_mt[(i + 1) % N] & 0x7fffffffu);
            uint v = _mt[(i + M) % N] ^ (y >> 1);
            if ((y & 1) != 0) v ^= 0x9908b0dfu;
            _mt[i] = v;
        }
        _index = 0;
    }

    private float NextUniform() => (NextUInt32() & ((1u << 24) - 1)) * (1.0f / (1 << 24));

    /// <summary>torch.randn(destination.Length) from this generator's current state.</summary>
    public void Normal(Span<float> destination)
    {
        int n = destination.Length;
        if (n < 16) throw new ArgumentException("torch draws fewer than 16 normals by another path; not needed here.");
        for (int i = 0; i < n; i++) destination[i] = NextUniform();
        for (int i = 0; i + 16 <= n; i += 16) Fill16(destination.Slice(i, 16));
        if (n % 16 != 0)
        {
            var tail = destination[(n - 16)..];
            for (int i = 0; i < 16; i++) tail[i] = NextUniform();
            Fill16(tail);
        }
    }

    private static void Fill16(Span<float> d)
    {
        for (int j = 0; j < 8; j++)
        {
            float u1 = 1 - d[j];
            float u2 = d[j + 8];
            float radius = MathF.Sqrt(-2 * MathF.Log(u1));
            float theta = (float)(2.0f * Math.PI * u2);
            d[j] = radius * MathF.Cos(theta);
            d[j + 8] = radius * MathF.Sin(theta);
        }
    }
}
