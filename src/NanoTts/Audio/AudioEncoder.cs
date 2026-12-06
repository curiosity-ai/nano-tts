using System.Buffers;
using System.Buffers.Binary;

namespace NanoTts.Audio;

/// <summary>
/// Encodes audio incrementally into bytes for a file, an HTTP response or a socket: <see cref="WriteHeader"/> once,
/// <see cref="Encode"/> for each block as it is rendered (every call ends on a boundary the receiver can play, so a
/// flush after it sends playable audio), <see cref="Complete"/> at the end. Output goes to any
/// <see cref="IBufferWriter{T}"/>, such as ASP.NET Core's <c>Response.BodyWriter</c> or an <see cref="ArrayBufferWriter{T}"/>,
/// so encoding does no I/O and allocates nothing per block. An encoder holds one stream's state: not thread-safe.
/// </summary>
public abstract class AudioEncoder : IDisposable
{
    protected AudioEncoder(int sampleRate) => SampleRate = sampleRate;

    public int SampleRate { get; }
    /// <summary>The MIME type for a Content-Type header.</summary>
    public abstract string ContentType { get; }
    public abstract string FileExtension { get; }
    /// <summary>Samples encoded so far.</summary>
    public long SamplesWritten { get; protected set; }

    public abstract void WriteHeader(IBufferWriter<byte> output);
    public abstract void Encode(ReadOnlySpan<float> samples, IBufferWriter<byte> output);
    public abstract void Complete(IBufferWriter<byte> output);

    /// <summary>The encoder for a format name: "wav", "pcm" (raw 16-bit little-endian) or "opus"/"ogg" (Ogg Opus).</summary>
    public static AudioEncoder Create(string format, int sampleRate = 24000) => format.ToLowerInvariant() switch
    {
        "wav" => new WavEncoder(sampleRate),
        "pcm" or "s16le" or "raw" => new Pcm16Encoder(sampleRate),
        "opus" or "ogg" => new OggOpusEncoder(sampleRate),
        _ => throw new ArgumentException($"Unknown audio format '{format}' (wav, pcm, opus).", nameof(format)),
    };

    /// <summary>All of <paramref name="samples"/>, header to end, written to a stream.</summary>
    public void EncodeAll(ReadOnlySpan<float> samples, Stream stream)
    {
        var w = new ArrayBufferWriter<byte>(4096);
        WriteHeader(w);
        Encode(samples, w);
        Complete(w);
        stream.Write(w.WrittenSpan);
    }

    public virtual void Dispose() => GC.SuppressFinalize(this);
}

/// <summary>Raw 16-bit little-endian mono PCM, no header: the simplest stream for a Web Audio player.</summary>
public sealed class Pcm16Encoder(int sampleRate = 24000) : AudioEncoder(sampleRate)
{
    public override string ContentType => "application/octet-stream";
    public override string FileExtension => ".pcm";

    public override void WriteHeader(IBufferWriter<byte> output) { }

    public override void Encode(ReadOnlySpan<float> samples, IBufferWriter<byte> output)
    {
        while (samples.Length > 0)
        {
            int n = Math.Min(samples.Length, 1 << 14);
            Pcm.ToInt16LittleEndian(samples[..n], output.GetSpan(2 * n));
            output.Advance(2 * n);
            samples = samples[n..];
            SamplesWritten += n;
        }
    }

    public override void Complete(IBufferWriter<byte> output) { }
}

/// <summary>
/// 16-bit mono WAV. Streamed, the length is unknown when the header goes out, so the RIFF and data sizes are set to
/// 0xFFFFFFFF, which browsers and most players read as "until the end of the stream". Give <c>totalSamples</c> when it
/// is known for an exact header.
/// </summary>
public sealed class WavEncoder(int sampleRate = 24000, long? totalSamples = null) : AudioEncoder(sampleRate)
{
    private readonly Pcm16Encoder _pcm = new(sampleRate);

    public override string ContentType => "audio/wav";
    public override string FileExtension => ".wav";

    public override void WriteHeader(IBufferWriter<byte> output)
    {
        var h = output.GetSpan(44)[..44];
        uint data = totalSamples is long n ? (uint)(2 * n) : uint.MaxValue;
        "RIFF"u8.CopyTo(h);
        BinaryPrimitives.WriteUInt32LittleEndian(h[4..], totalSamples is null ? uint.MaxValue : 36 + data);
        "WAVEfmt "u8.CopyTo(h[8..]);
        BinaryPrimitives.WriteInt32LittleEndian(h[16..], 16);
        BinaryPrimitives.WriteInt16LittleEndian(h[20..], 1);
        BinaryPrimitives.WriteInt16LittleEndian(h[22..], 1);
        BinaryPrimitives.WriteInt32LittleEndian(h[24..], SampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(h[28..], SampleRate * 2);
        BinaryPrimitives.WriteInt16LittleEndian(h[32..], 2);
        BinaryPrimitives.WriteInt16LittleEndian(h[34..], 16);
        "data"u8.CopyTo(h[36..]);
        BinaryPrimitives.WriteUInt32LittleEndian(h[40..], data);
        output.Advance(44);
    }

    public override void Encode(ReadOnlySpan<float> samples, IBufferWriter<byte> output)
    {
        _pcm.Encode(samples, output);
        SamplesWritten = _pcm.SamplesWritten;
    }

    public override void Complete(IBufferWriter<byte> output) { }
}
