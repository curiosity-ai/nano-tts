using System.Buffers;
using System.Buffers.Binary;
using System.Text;

namespace NanoTts.English;

/// <summary>spaCy's string hashes (MurmurHash64A, the StringStore key) and thinc's 4 x 32-bit bucket hash.</summary>
internal static class Hashing
{
    public static ulong Murmur64A(ReadOnlySpan<byte> data, ulong seed = 1)
    {
        const ulong m = 0xc6a4a7935bd1e995;
        const int r = 47;
        ulong h = seed ^ ((ulong)data.Length * m);
        int n = data.Length - data.Length % 8;
        for (int i = 0; i < n; i += 8)
        {
            ulong k = BinaryPrimitives.ReadUInt64LittleEndian(data[i..]) * m;
            k ^= k >> r;
            h ^= k * m;
            h *= m;
        }
        if (n < data.Length)
        {
            Span<byte> tail = stackalloc byte[8];
            tail.Clear();
            data[n..].CopyTo(tail);
            h ^= BinaryPrimitives.ReadUInt64LittleEndian(tail);
            h *= m;
        }
        h ^= h >> r;
        h *= m;
        return h ^ (h >> r);
    }

    public static ulong Murmur64A(string s)
    {
        int max = Encoding.UTF8.GetMaxByteCount(s.Length);
        byte[]? rented = null;
        Span<byte> buf = max <= 512 ? stackalloc byte[512] : (rented = ArrayPool<byte>.Shared.Rent(max));
        int len = Encoding.UTF8.GetBytes(s, buf);
        var h = Murmur64A(buf[..len]);
        if (rented is not null) ArrayPool<byte>.Shared.Return(rented);
        return h;
    }

    private static ulong FMix64(ulong h)
    {
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccd;
        h ^= h >> 33;
        h *= 0xc4ceb9fe1a85ec53;
        return h ^ (h >> 33);
    }

    /// <summary>thinc's ops.hash of one 64-bit key: four 32-bit values.</summary>
    public static void ThincHash(ulong key, uint seed, Span<uint> dest)
    {
        const ulong c1 = 0x87c37b91114253d5, c2 = 0x4cf5ad432745937f;
        ulong h1 = key * c1;
        h1 = (h1 << 31) | (h1 >> 33);
        h1 = (h1 * c2) ^ seed ^ 8;
        ulong h2 = seed ^ 8UL;
        h1 += h2;
        h2 += h1;
        h1 = FMix64(h1);
        h2 = FMix64(h2);
        h1 += h2;
        h2 += h1;
        dest[0] = (uint)h1; dest[1] = (uint)(h1 >> 32); dest[2] = (uint)h2; dest[3] = (uint)(h2 >> 32);
    }
}
