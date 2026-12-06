using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace NanoTts.Numerics;

/// <summary>
/// PyTorch's CPU generator: MT19937 seeded as torch.manual_seed does, and torch.randn's float32 normal_fill (uniforms of
/// 24 bits, Box-Muller over blocks of 16, the last block recomputed from fresh uniforms when the length is not a multiple
/// of 16). Matches torch.randn(n) for n ≥ 16 to within an ulp (PyTorch's own vectorised log/sin/cos differ by that much).
/// </summary>
/// <remarks>A struct holding its 2.5 kB state inline, so a generator lives on the stack and costs no allocation.</remarks>
internal struct TorchRandom
{
    private const int N = 624, M = 397;

    [InlineArray(N)]
    private struct State { private uint _e; }

    private State _mt;
    private int _index;

    public TorchRandom(ulong seed) => Seed(seed);

    public void Seed(ulong seed)
    {
        Span<uint> mt = _mt;
        mt[0] = (uint)(seed & 0xffffffff);
        for (int i = 1; i < N; i++)
            mt[i] = 1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + (uint)i;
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
        Span<uint> mt = _mt;
        int i = 0;
        for (; i < N - M; i++) mt[i] = Next(mt[i], mt[i + 1], mt[i + M]);
        for (; i < N - 1; i++) mt[i] = Next(mt[i], mt[i + 1], mt[i + M - N]);
        mt[N - 1] = Next(mt[N - 1], mt[0], mt[M - 1]);
        _index = 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint Next(uint a, uint b, uint c)
    {
        uint y = (a & 0x80000000u) | (b & 0x7fffffffu);
        return c ^ (y >> 1) ^ ((y & 1) * 0x9908b0dfu);
    }

    private float NextUniform() => (NextUInt32() & ((1u << 24) - 1)) * (1.0f / (1 << 24));

    /// <summary>destination.Length uniforms of 24 bits in [0, 1), as torch's uniform_real for float, tempered 8 at a time.</summary>
    public void Uniform(Span<float> destination)
    {
        int done = 0, n = destination.Length;
        var scale = Vector256.Create(1.0f / (1 << 24));
        var mask = Vector256.Create((1u << 24) - 1);
        while (done < n)
        {
            if (_index >= N) Twist();
            int count = Math.Min(N - _index, n - done);
            ReadOnlySpan<uint> src = ((ReadOnlySpan<uint>)_mt).Slice(_index, count);
            var dst = destination.Slice(done, count);
            int i = 0;
            for (; i + 8 <= count; i += 8)
            {
                var y = Vector256.Create<uint>(src.Slice(i, 8));
                y ^= y >>> 11;
                y ^= (y << 7) & Vector256.Create(0x9d2c5680u);
                y ^= (y << 15) & Vector256.Create(0xefc60000u);
                y ^= y >>> 18;
                (Vector256.ConvertToSingle((y & mask).AsInt32()) * scale).CopyTo(dst.Slice(i, 8));
            }
            _index += i;
            for (; i < count; i++) dst[i] = NextUniform();
            done += count;
        }
    }

    /// <summary>torch.randn(destination.Length) from this generator's current state.</summary>
    public void Normal(Span<float> destination)
    {
        int n = destination.Length;
        if (n < 16) throw new ArgumentException("torch draws fewer than 16 normals by another path; not needed here.");
        Uniform(destination);
        for (int i = 0; i + 16 <= n; i += 16) Fill16(destination.Slice(i, 16));
        if (n % 16 != 0)
        {
            var tail = destination[(n - 16)..];
            Uniform(tail);
            Fill16(tail);
        }
    }

    /// <summary>Box-Muller on a block of 16 uniforms: the first 8 give the radii, the last 8 the angles.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Fill16(Span<float> d)
    {
        var u1 = Vector256<float>.One - Vector256.Create<float>(d[..8]);
        var u2 = Vector256.Create<float>(d.Slice(8, 8));
        var radius = Vector256.Sqrt(Vector256.Create(-2f) * Vector256.Log(u1));
        var (sin, cos) = Vector256.SinCos(u2 * (float)(2.0 * Math.PI));
        (radius * cos).CopyTo(d);
        (radius * sin).CopyTo(d[8..]);
    }
}
