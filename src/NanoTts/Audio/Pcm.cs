using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace NanoTts.Audio;

/// <summary>Float samples in [-1, 1] → 16-bit PCM (scaled by 32767, rounded to nearest even, clipped), 16 at a time.</summary>
public static class Pcm
{
    /// <summary>samples → destination (at least samples.Length values).</summary>
    public static void ToInt16(ReadOnlySpan<float> samples, Span<short> destination)
    {
        if (destination.Length < samples.Length) throw new ArgumentException("destination is too short", nameof(destination));
        int i = 0, n = samples.Length;
        if (Vector256.IsHardwareAccelerated)
        {
            var scale = Vector256.Create(32767f);
            var lo = Vector256.Create(-32768f);
            var hi = Vector256.Create(32767f);
            for (; i + 16 <= n; i += 16)
            {
                var a = Vector256.Create<float>(samples.Slice(i, 8));
                var b = Vector256.Create<float>(samples.Slice(i + 8, 8));
                a = Vector256.Min(Vector256.Max(Vector256.Round(a * scale), lo), hi);
                b = Vector256.Min(Vector256.Max(Vector256.Round(b * scale), lo), hi);
                // Narrow keeps the order: a's 8 values, then b's
                Vector256.Narrow(Vector256.ConvertToInt32(a), Vector256.ConvertToInt32(b)).CopyTo(destination.Slice(i, 16));
            }
        }
        for (; i < n; i++) destination[i] = ToInt16(samples[i]);
    }

    public static short ToInt16(float sample) => (short)Math.Clamp(MathF.Round(sample * 32767f), -32768f, 32767f);

    /// <summary>samples → little-endian 16-bit PCM bytes (at least 2 · samples.Length).</summary>
    public static void ToInt16LittleEndian(ReadOnlySpan<float> samples, Span<byte> destination)
    {
        if (destination.Length < 2 * samples.Length) throw new ArgumentException("destination is too short", nameof(destination));
        if (BitConverter.IsLittleEndian)
        {
            ToInt16(samples, MemoryMarshal.Cast<byte, short>(destination[..(2 * samples.Length)]));
            return;
        }
        for (int i = 0; i < samples.Length; i++) BinaryPrimitives.WriteInt16LittleEndian(destination[(2 * i)..], ToInt16(samples[i]));
    }
}
