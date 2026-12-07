using System.Buffers.Binary;
using System.Numerics.Tensors;
using System.Runtime.Intrinsics;
using System.Runtime.InteropServices;
using System.Text.Json;

namespace NanoTts.Numerics;

/// <summary>A float32 tensor read from a safetensors file: its shape and its values in row-major order.</summary>
public sealed class TensorData
{
    public TensorData(int[] shape, float[] data)
    {
        Shape = shape;
        Data = data;
    }

    public int[] Shape { get; }
    public float[] Data { get; }
    public int Length => Data.Length;
    public ReadOnlySpan<float> Span => Data;
    public int Dim(int i) => Shape[i < 0 ? Shape.Length + i : i];
    public ReadOnlySpan<float> Row(int i)
    {
        int w = Data.Length / Shape[0];
        return Data.AsSpan(i * w, w);
    }
}

/// <summary>Reads the safetensors format (https://huggingface.co/docs/safetensors): an 8-byte header length, a JSON header,
/// then the raw little-endian tensor bytes. F32 tensors are read as they are; F16 (how the packages store their weights)
/// and BF16 are widened to float32 on load.</summary>
/// <remarks>The packages' files also say in their metadata ("nanotts.layout") how their F16 tensors are laid out to
/// compress better: "planar" (all high bytes, then all low bytes) and "rowdelta" (each row after the first holds its
/// difference from the previous row, as 16-bit integers mod 2^16). Both are undone on load.</remarks>
public static class SafeTensors
{
    public static Dictionary<string, TensorData> Load(Stream stream)
    {
        Span<byte> len = stackalloc byte[8];
        stream.ReadExactly(len);
        long n = BinaryPrimitives.ReadInt64LittleEndian(len);
        if (n <= 0 || n > 100_000_000) throw new InvalidDataException("Not a safetensors file.");
        var header = new byte[n];
        stream.ReadExactly(header);
        using var doc = JsonDocument.Parse(header);
        var entries = new List<(string Name, string Dtype, int[] Shape, long Begin, long End)>();
        bool planar = false, rowDelta = false;
        foreach (var p in doc.RootElement.EnumerateObject())
        {
            if (p.Name == "__metadata__")
            {
                if (p.Value.TryGetProperty(LayoutKey, out var layout))
                    foreach (var part in (layout.GetString() ?? "").Split(','))
                    {
                        if (part == "planar") planar = true;
                        else if (part == "rowdelta") rowDelta = true;
                        else if (part.Length > 0) throw new NotSupportedException($"Tensor layout '{part}'.");
                    }
                continue;
            }
            var shape = p.Value.GetProperty("shape").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            var off = p.Value.GetProperty("data_offsets");
            entries.Add((p.Name, p.Value.GetProperty("dtype").GetString()!, shape, off[0].GetInt64(), off[1].GetInt64()));
        }
        entries.Sort((a, b) => a.Begin.CompareTo(b.Begin));
        var result = new Dictionary<string, TensorData>(entries.Count, StringComparer.Ordinal);
        long pos = 0;
        byte[]? scratch = null;
        foreach (var e in entries)
        {
            if (e.Begin < pos) throw new InvalidDataException("Overlapping tensors.");
            Skip(stream, e.Begin - pos);
            int count = 1;
            foreach (var d in e.Shape) count = checked(count * d);
            var data = new float[count];
            int bytes = checked((int)(e.End - e.Begin));
            switch (e.Dtype)
            {
                case "F32":
                    if (bytes != count * 4) throw new InvalidDataException($"Bad size for {e.Name}.");
                    stream.ReadExactly(MemoryMarshal.AsBytes(data.AsSpan()));
                    if (!BitConverter.IsLittleEndian)
                    {
                        var ints = MemoryMarshal.Cast<float, int>(data.AsSpan());
                        BinaryPrimitives.ReverseEndianness(ints, ints);
                    }
                    break;
                case "F16":
                case "BF16":
                    if (bytes != count * 2) throw new InvalidDataException($"Bad size for {e.Name}.");
                    if (scratch is null || scratch.Length < bytes) scratch = new byte[bytes];
                    stream.ReadExactly(scratch.AsSpan(0, bytes));
                    var bits = MemoryMarshal.Cast<byte, ushort>(scratch.AsSpan(0, bytes));
                    if (e.Dtype == "F16" && planar)
                    {
                        // high bytes then low bytes → 16-bit values, through the float array's memory
                        var joined = MemoryMarshal.Cast<float, ushort>(data.AsSpan())[..count];
                        Interleave(scratch.AsSpan(0, count), scratch.AsSpan(count, count), joined);
                        joined.CopyTo(bits);
                    }
                    else if (!BitConverter.IsLittleEndian) BinaryPrimitives.ReverseEndianness(bits, bits);
                    if (e.Dtype == "F16" && rowDelta && e.Shape.Length >= 2)
                    {
                        int row = count / e.Shape[0];
                        for (int r = 1; r < e.Shape[0]; r++)
                            TensorPrimitives.Add(bits.Slice((r - 1) * row, row), bits.Slice(r * row, row), bits.Slice(r * row, row));
                    }
                    if (e.Dtype == "F16")
                        TensorPrimitives.ConvertToSingle(MemoryMarshal.Cast<ushort, Half>(bits), data); // SIMD widening
                    else
                        for (int i = 0; i < count; i++) data[i] = BitConverter.Int32BitsToSingle(bits[i] << 16);
                    break;
                default:
                    throw new NotSupportedException($"dtype {e.Dtype} of {e.Name}");
            }
            result[e.Name] = new TensorData(e.Shape, data);
            pos = e.End;
        }
        return result;
    }

    /// <summary>The metadata key naming the F16 layout (see the remarks).</summary>
    public const string LayoutKey = "nanotts.layout";

    /// <summary>dest[i] = hi[i] &lt;&lt; 8 | lo[i], 16 at a time.</summary>
    private static void Interleave(ReadOnlySpan<byte> hi, ReadOnlySpan<byte> lo, Span<ushort> dest)
    {
        int i = 0;
        if (Vector128.IsHardwareAccelerated)
            for (; i + 16 <= dest.Length; i += 16)
            {
                // little-endian ushort = (low byte, high byte): unpack lo/hi pairs
                var h = Vector128.Create(hi.Slice(i, 16));
                var l = Vector128.Create(lo.Slice(i, 16));
                var (h0, h1) = Vector128.Widen(h);
                var (l0, l1) = Vector128.Widen(l);
                ((h0 << 8) | l0).CopyTo(dest.Slice(i, 8));
                ((h1 << 8) | l1).CopyTo(dest.Slice(i + 8, 8));
            }
        for (; i < dest.Length; i++) dest[i] = (ushort)(hi[i] << 8 | lo[i]);
    }

    public static Dictionary<string, TensorData> Load(string path)
    {
        using var f = File.OpenRead(path);
        return Load(f);
    }

    private static void Skip(Stream s, long count)
    {
        if (count == 0) return;
        if (s.CanSeek) { s.Seek(count, SeekOrigin.Current); return; }
        Span<byte> buf = stackalloc byte[4096];
        while (count > 0)
        {
            int k = (int)Math.Min(count, buf.Length);
            s.ReadExactly(buf[..k]);
            count -= k;
        }
    }
}
