using System.Buffers.Binary;
using System.IO.Compression;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;

namespace NanoTts.English;

/// <summary>
/// The word tables (misaki's lexicons, espeak-ng's pronunciations) in any of their forms: the packages' front-coded
/// ".ntw" format (see tools/data/build_data.py), or a TSV of "key\tvalue" / "tag\tkey\tvalue" lines, gzipped or plain.
/// Each yields the same TSV, so either can be passed to <see cref="EnglishLanguage"/>.
/// </summary>
internal static class WordTable
{
    private static ReadOnlySpan<byte> Magic => "NTW1"u8;

    /// <summary>The table as TSV bytes: one line per entry, "key\tvalue" or "tag\tkey\tvalue", in the file's order.</summary>
    /// <param name="lineStarts">If given, receives the offset of every non-empty line.</param>
    public static byte[] ReadTsv(Stream stream, List<int>? lineStarts = null)
    {
        var data = ReadAll(stream);
        if (data.AsSpan().StartsWith(Magic)) return Decode(data, lineStarts);
        if (data.Length >= 2 && data[0] == 0x1f && data[1] == 0x8b)
        {
            using var z = new GZipStream(new MemoryStream(data), CompressionMode.Decompress);
            data = ReadAll(z);
        }
        if (lineStarts is not null)
        {
            int start = 0;
            while (start < data.Length)
            {
                int nl = data.AsSpan(start).IndexOf((byte)'\n');
                int end = nl < 0 ? data.Length : start + nl;
                if (end > start) lineStarts.Add(start);
                start = end + 1;
            }
        }
        return data;
    }

    private static byte[] ReadAll(Stream s)
    {
        if (s is MemoryStream m && m.Position == 0 && m.TryGetBuffer(out var seg) && seg.Offset == 0 && seg.Count == seg.Array!.Length)
            return seg.Array;
        using var ms = s.CanSeek ? new MemoryStream(checked((int)Math.Max(0, s.Length - s.Position))) : new MemoryStream(1 << 20);
        s.CopyTo(ms);
        return ms.Length == ms.Capacity ? ms.GetBuffer() : ms.ToArray();
    }

    /// <summary>An .ntw table → its TSV, written straight into one array (sized from the metadata, grown if need be); a
    /// symbol is one 4-byte store of its UTF-8 bytes, then the position moves by its length.</summary>
    private static byte[] Decode(ReadOnlySpan<byte> b, List<int>? lineStarts)
    {
        int i = Magic.Length;
        int eol = b[i..].IndexOf((byte)'\n');
        var (size, lines) = Sizes(b.Slice(i, eol));                 // metadata JSON
        i += eol + 1;
        eol = b[i..].IndexOf((byte)'\n');
        var runes = Encoding.UTF8.GetString(b.Slice(i, eol)).EnumerateRunes().ToArray();
        var symBytes = new uint[256];
        var symLength = new byte[256];
        Span<byte> utf8 = stackalloc byte[4];
        for (int s = 0; s < runes.Length; s++)
        {
            utf8.Clear();
            symLength[32 + s] = (byte)runes[s].EncodeToUtf8(utf8);
            symBytes[32 + s] = BinaryPrimitives.ReadUInt32LittleEndian(utf8);
        }
        i += eol + 1;
        int groups = b[i++];
        var o = GC.AllocateUninitializedArray<byte>(size > 0 ? size + 3 : b.Length * 2);
        if (lines > 0) lineStarts?.EnsureCapacity(lineStarts.Count + lines);
        int at = 0;
        var key = new byte[256];
        var value = new byte[256];                                  // the previous value's symbol codes
        for (int g = 0; g < groups; g++)
        {
            eol = b[i..].IndexOf((byte)'\n');
            var tag = b.Slice(i, eol);
            i += eol + 1;
            int count = BinaryPrimitives.ReadInt32LittleEndian(b[i..]);
            i += 4;
            for (int n = 0; n < count; n++)
            {
                // <p> value suffix \t <q> key suffix \n
                int tab = i + 1 + b[(i + 1)..].IndexOf((byte)'\t');
                int valueLength = Append(ref value, b[i], b[(i + 1)..tab]);
                int end = tab + 2 + b[(tab + 2)..].IndexOf((byte)'\n');
                int keyLength = Append(ref key, b[tab + 1], b[(tab + 2)..end]);
                i = end + 1;
                int valueBytes = 0;
                for (int k = 0; k < valueLength; k++) valueBytes += symLength[value[k]];
                // the line, plus 3 bytes the last symbol's 4-byte store may touch past it
                int need = tag.Length + 1 + keyLength + 1 + valueBytes + 1 + 3;
                if (at + need > o.Length) Array.Resize(ref o, Math.Max(o.Length * 2, at + need));
                lineStarts?.Add(at);
                if (tag.Length > 0) { tag.CopyTo(o.AsSpan(at)); at += tag.Length; o[at++] = (byte)'\t'; }
                key.AsSpan(0, keyLength).CopyTo(o.AsSpan(at));
                at += keyLength;
                o[at++] = (byte)'\t';
                ref byte dst = ref MemoryMarshal.GetArrayDataReference(o);
                for (int k = 0; k < valueLength; k++)
                {
                    int c = value[k];
                    Unsafe.WriteUnaligned(ref Unsafe.Add(ref dst, at), symBytes[c]); // room checked above
                    at += symLength[c];
                }
                o[at++] = (byte)'\n';
            }
        }
        if (i != b.Length) throw new InvalidDataException("Trailing bytes after the word table.");
        if (at != o.Length) Array.Resize(ref o, at);
        return o;

        // tsv_bytes and lines from the metadata, if there (sizes the output exactly)
        static (int Size, int Lines) Sizes(ReadOnlySpan<byte> json)
        {
            var r = new Utf8JsonReader(json);
            int size = 0, lines = 0;
            while (r.Read())
                if (r.TokenType == JsonTokenType.PropertyName)
                {
                    bool isSize = r.ValueTextEquals("tsv_bytes"u8), isLines = r.ValueTextEquals("lines"u8);
                    r.Read();
                    if (isSize) size = r.GetInt32();
                    else if (isLines) lines = r.GetInt32();
                }
            return (size, lines);
        }

        static int Append(ref byte[] buffer, int keep, ReadOnlySpan<byte> suffix)
        {
            if (keep + suffix.Length > buffer.Length) Array.Resize(ref buffer, (keep + suffix.Length) * 2);
            suffix.CopyTo(buffer.AsSpan(keep));
            return keep + suffix.Length;
        }
    }
}
