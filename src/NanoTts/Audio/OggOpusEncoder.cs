using System.Buffers;
using System.Buffers.Binary;
using Concentus.Enums;
using OpusEncoderState = Concentus.Structs.OpusEncoder;

namespace NanoTts.Audio;

/// <summary>
/// Ogg Opus (RFC 7845), the speech codec browsers play natively (<c>audio/ogg</c> in an &lt;audio&gt; element, or
/// decoded with WebCodecs). 24 kHz mono at 32 kbit/s by default, about a twelfth of 16-bit PCM. Encoding is Concentus's
/// pure C# port of libopus (it costs about as much CPU as synthesis: use <see cref="Pcm16Encoder"/> where bandwidth
/// is free, such as on a LAN); the Ogg pages are written here, and every <see cref="Encode"/> call ends a page, so a flush
/// after it hands the receiver everything encoded so far (up to 20 ms waits for the next call: Opus frames are 20 ms).
/// </summary>
public sealed class OggOpusEncoder : AudioEncoder
{
    private const int FrameMs = 20;
    private const int MaxPacket = 1275 * 3;
    private const int MaxSegments = 255;

    private readonly OpusEncoderState _opus;
    private readonly int _frame;              // samples per Opus frame at SampleRate
    private readonly int _granuleStep;        // the same frame at 48 kHz (granule positions are always 48 kHz)
    private readonly int _preSkip;            // encoder lookahead at 48 kHz
    private readonly uint _serial;
    private readonly float[] _pending;        // a partial frame waiting for more samples
    private int _pendingCount;
    private readonly byte[] _packets = new byte[MaxSegments * 255 + MaxPacket];
    private readonly int[] _lengths = new int[MaxSegments];
    private int _packetCount, _packetBytes, _segments;
    private uint _sequence;
    private long _granule;                    // decoded samples (48 kHz) of all packets written
    private bool _headerWritten, _completed;

    /// <param name="sampleRate">8, 12, 16, 24 or 48 kHz (the model's is 24 kHz).</param>
    /// <param name="bitrate">Bits per second (6000-510000); 24-32 kbit/s is near transparent for this voice.</param>
    /// <param name="complexity">0-10. Encoding 16 s of speech takes ~110 ms at 2-3 (about the cost of synthesizing it),
    /// ~165 ms at 5, ~265 ms at 10 with no audible gain; 0 is 5× faster than 3 but clearly worse (CELT only).</param>
    public OggOpusEncoder(int sampleRate = 24000, int bitrate = 32000, int complexity = 3) : base(sampleRate)
    {
        if (sampleRate is not (8000 or 12000 or 16000 or 24000 or 48000))
            throw new ArgumentOutOfRangeException(nameof(sampleRate), "Opus encodes 8, 12, 16, 24 or 48 kHz.");
#pragma warning disable CS0618 // the managed encoder itself, never a native libopus the factory might pick up
        _opus = new OpusEncoderState(sampleRate, 1, OpusApplication.OPUS_APPLICATION_AUDIO)
#pragma warning restore CS0618
        {
            Bitrate = bitrate,
            Complexity = complexity,
            SignalType = OpusSignal.OPUS_SIGNAL_VOICE,
            UseVBR = true,
        };
        _frame = sampleRate * FrameMs / 1000;
        _granuleStep = 48 * FrameMs;
        _preSkip = _opus.Lookahead * (48000 / sampleRate);
        _pending = new float[_frame];
        _serial = (uint)Random.Shared.Next();
    }

    public override string ContentType => "audio/ogg; codecs=opus";
    public override string FileExtension => ".opus";

    public override void WriteHeader(IBufferWriter<byte> output)
    {
        if (_headerWritten) throw new InvalidOperationException("The header was written already.");
        _headerWritten = true;
        Span<byte> head = stackalloc byte[19];
        "OpusHead"u8.CopyTo(head);
        head[8] = 1;                                            // version
        head[9] = 1;                                            // channels
        BinaryPrimitives.WriteUInt16LittleEndian(head[10..], (ushort)_preSkip);
        BinaryPrimitives.WriteUInt32LittleEndian(head[12..], (uint)SampleRate);
        BinaryPrimitives.WriteInt16LittleEndian(head[16..], 0);  // output gain
        head[18] = 0;                                           // mapping family: mono/stereo
        WritePage(output, head, [head.Length], 0, 0x02);

        ReadOnlySpan<byte> vendor = "NanoTts (Concentus)"u8;
        Span<byte> tags = stackalloc byte[8 + 4 + vendor.Length + 4];
        "OpusTags"u8.CopyTo(tags);
        BinaryPrimitives.WriteUInt32LittleEndian(tags[8..], (uint)vendor.Length);
        vendor.CopyTo(tags[12..]);
        BinaryPrimitives.WriteUInt32LittleEndian(tags[(12 + vendor.Length)..], 0); // no comments
        WritePage(output, tags, [tags.Length], 0, 0);
    }

    public override void Encode(ReadOnlySpan<float> samples, IBufferWriter<byte> output)
    {
        if (!_headerWritten) WriteHeader(output);
        if (_completed) throw new InvalidOperationException("The stream is complete.");
        SamplesWritten += samples.Length;
        if (_pendingCount > 0)
        {
            int n = Math.Min(samples.Length, _frame - _pendingCount);
            samples[..n].CopyTo(_pending.AsSpan(_pendingCount));
            _pendingCount += n;
            samples = samples[n..];
            if (_pendingCount == _frame) { EncodeFrame(_pending, output); _pendingCount = 0; }
        }
        while (samples.Length >= _frame)
        {
            EncodeFrame(samples[.._frame], output);
            samples = samples[_frame..];
        }
        samples.CopyTo(_pending.AsSpan(_pendingCount));
        _pendingCount += samples.Length;
        FlushPage(output, 0);
    }

    /// <summary>Encodes what is left (padded with silence past the encoder's delay) and ends the stream; the last
    /// page's granule position trims the padding, so decoders output exactly the samples given.</summary>
    public override void Complete(IBufferWriter<byte> output)
    {
        if (!_headerWritten) WriteHeader(output);
        if (_completed) return;
        _completed = true;
        long end = _preSkip + SamplesWritten * (48000 / SampleRate); // decoded samples the receiver keeps, plus pre-skip
        while (_granule < end)
        {
            _pending.AsSpan(_pendingCount).Clear();
            EncodeFrame(_pending, output);
            _pendingCount = 0;
        }
        FlushPage(output, 0x04, end);
    }

    private void EncodeFrame(ReadOnlySpan<float> frame, IBufferWriter<byte> output)
    {
        // room on this page for a worst-case packet (data and lacing values)? else end the page first
        if (_segments + MaxPacket / 255 + 1 > MaxSegments || _packetCount == _lengths.Length) FlushPage(output, 0);
        int len = _opus.Encode(frame, _frame, _packets.AsSpan(_packetBytes, MaxPacket), MaxPacket);
        if (len < 0) throw new InvalidOperationException($"Opus encoding failed ({len}).");
        _lengths[_packetCount++] = len;
        _packetBytes += len;
        _segments += len / 255 + 1;
        _granule += _granuleStep;
    }

    private void FlushPage(IBufferWriter<byte> output, byte flags, long? granule = null)
    {
        if (_packetCount == 0 && flags == 0) return;
        WritePage(output, _packets.AsSpan(0, _packetBytes), _lengths.AsSpan(0, _packetCount), granule ?? _granule, flags);
        _packetCount = 0; _packetBytes = 0; _segments = 0;
    }

    /// <summary>One Ogg page holding whole packets (lacing: 255-byte values then the remainder; a multiple of 255 ends
    /// with a 0).</summary>
    private void WritePage(IBufferWriter<byte> output, ReadOnlySpan<byte> data, ReadOnlySpan<int> packets, long granule, byte flags)
    {
        int segments = 0;
        foreach (int len in packets) segments += len / 255 + 1;
        if (segments > MaxSegments) throw new InvalidOperationException("Ogg page overflow.");
        int size = 27 + segments + data.Length;
        var page = output.GetSpan(size)[..size];
        "OggS"u8.CopyTo(page);
        page[4] = 0;
        page[5] = flags;
        BinaryPrimitives.WriteInt64LittleEndian(page[6..], granule);
        BinaryPrimitives.WriteUInt32LittleEndian(page[14..], _serial);
        BinaryPrimitives.WriteUInt32LittleEndian(page[18..], _sequence++);
        BinaryPrimitives.WriteUInt32LittleEndian(page[22..], 0);
        page[26] = (byte)segments;
        int s = 27;
        foreach (int len in packets)
        {
            for (int r = len; r >= 255; r -= 255) page[s++] = 255;
            page[s++] = (byte)(len % 255);
        }
        data.CopyTo(page[s..]);
        BinaryPrimitives.WriteUInt32LittleEndian(page[22..], OggCrc.Compute(page));
        output.Advance(size);
    }
}

/// <summary>Ogg's CRC-32: polynomial 0x04C11DB7, not reflected, initial value 0, no final xor.</summary>
internal static class OggCrc
{
    private static readonly uint[] Table = Build();

    private static uint[] Build()
    {
        var t = new uint[256];
        for (uint i = 0; i < 256; i++)
        {
            uint r = i << 24;
            for (int k = 0; k < 8; k++) r = (r & 0x80000000u) != 0 ? (r << 1) ^ 0x04C11DB7u : r << 1;
            t[i] = r;
        }
        return t;
    }

    public static uint Compute(ReadOnlySpan<byte> data)
    {
        uint crc = 0;
        foreach (byte b in data) crc = (crc << 8) ^ Table[(byte)(crc >> 24) ^ b];
        return crc;
    }
}
