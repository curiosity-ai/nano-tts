using System.IO.Compression;
using System.Text;

namespace NanoTts.English;

/// <summary>
/// espeak-ng's pronunciations precomputed for ~800k words (espeak-{us,gb}.tsv.gz: "word\tphonemes" lines in byte order).
/// Kept as one UTF-8 blob plus line offsets and searched by binary search, so the table costs ~20 MB instead of a
/// dictionary's ~100 MB. Loaded on first use: only words outside misaki's lexicons reach it.
/// </summary>
internal sealed class EspeakTable
{
    private readonly Lazy<(byte[] Data, int[] Lines)> _table;

    public EspeakTable(Func<Stream>? open)
    {
        _table = new(() => open is null ? ([], []) : Load(open()), LazyThreadSafetyMode.ExecutionAndPublication);
    }

    private static (byte[], int[]) Load(Stream gz)
    {
        using var ms = new MemoryStream();
        using (var z = new GZipStream(gz, CompressionMode.Decompress)) z.CopyTo(ms);
        gz.Dispose();
        var data = ms.ToArray();
        var lines = new List<int>(1 << 20);
        int start = 0;
        for (int i = 0; i < data.Length; i++)
        {
            if (data[i] != (byte)'\n') continue;
            if (i > start) lines.Add(start);
            start = i + 1;
        }
        if (start < data.Length) lines.Add(start);
        return (data, lines.ToArray());
    }

    public bool TryGet(string key, out string phonemes)
    {
        phonemes = "";
        var (data, lines) = _table.Value;
        if (lines.Length == 0) return false;
        int max = Encoding.UTF8.GetMaxByteCount(key.Length);
        Span<byte> k = max <= 256 ? stackalloc byte[256] : new byte[max];
        k = k[..Encoding.UTF8.GetBytes(key, k)];
        int lo = 0, hi = lines.Length - 1;
        while (lo <= hi)
        {
            int mid = (lo + hi) >>> 1;
            int a = lines[mid];
            int tab = data.AsSpan(a).IndexOf((byte)'\t');
            if (tab < 0) return false;
            int c = data.AsSpan(a, tab).SequenceCompareTo(k);
            if (c == 0)
            {
                int b = a + tab + 1;
                int end = data.AsSpan(b).IndexOfAny((byte)'\n', (byte)'\r');
                phonemes = Encoding.UTF8.GetString(data, b, end < 0 ? data.Length - b : end);
                return true;
            }
            if (c < 0) lo = mid + 1; else hi = mid - 1;
        }
        return false;
    }

    public bool Contains(string key) => TryGet(key, out _);
}
