using System.Buffers.Binary;

namespace NanoTts;

/// <summary>Writes mono 16-bit PCM WAV files.</summary>
public static class Wav
{
    public static void Write(Stream stream, ReadOnlySpan<float> samples, int sampleRate = 24000)
    {
        Span<byte> h = stackalloc byte[44];
        int data = samples.Length * 2;
        "RIFF"u8.CopyTo(h);
        BinaryPrimitives.WriteInt32LittleEndian(h[4..], 36 + data);
        "WAVEfmt "u8.CopyTo(h[8..]);
        BinaryPrimitives.WriteInt32LittleEndian(h[16..], 16);
        BinaryPrimitives.WriteInt16LittleEndian(h[20..], 1);
        BinaryPrimitives.WriteInt16LittleEndian(h[22..], 1);
        BinaryPrimitives.WriteInt32LittleEndian(h[24..], sampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(h[28..], sampleRate * 2);
        BinaryPrimitives.WriteInt16LittleEndian(h[32..], 2);
        BinaryPrimitives.WriteInt16LittleEndian(h[34..], 16);
        "data"u8.CopyTo(h[36..]);
        BinaryPrimitives.WriteInt32LittleEndian(h[40..], data);
        stream.Write(h);
        Span<byte> buf = stackalloc byte[4096];
        int n = 0;
        foreach (var s in samples)
        {
            BinaryPrimitives.WriteInt16LittleEndian(buf[n..], (short)Math.Clamp(MathF.Round(s * 32767f), -32768f, 32767f));
            n += 2;
            if (n == buf.Length) { stream.Write(buf); n = 0; }
        }
        stream.Write(buf[..n]);
    }

    public static void Write(string path, ReadOnlySpan<float> samples, int sampleRate = 24000)
    {
        using var f = File.Create(path);
        Write(f, samples, sampleRate);
    }
}
