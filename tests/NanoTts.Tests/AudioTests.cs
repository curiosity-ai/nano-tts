using System.Buffers;
using System.Buffers.Binary;
using NanoTts.Audio;
using NanoTts.English;

namespace NanoTts.Tests;

[TestClass]
public sealed class AudioTests
{
    private static readonly Lazy<float[]> Speech = new(() =>
        new TextToSpeech(AmericanEnglish.Language).Speak("Opus keeps speech clear at a twelfth of the size.", "af_heart"));

    [TestMethod]
    public void Pcm_VectorMatchesScalar()
    {
        var rng = new Random(1);
        var x = Enumerable.Range(0, 1003).Select(_ => (float)(rng.NextDouble() * 2.4 - 1.2)).ToArray();
        x[0] = 1f; x[1] = -1f; x[2] = 0.5f / 32767; x[3] = 1.5f / 32767; x[4] = float.MaxValue; x[5] = -2f;
        var v = new short[x.Length];
        Pcm.ToInt16(x, v);
        for (int i = 0; i < x.Length; i++) Assert.AreEqual(Pcm.ToInt16(x[i]), v[i], $"x[{i}] = {x[i]}");
        Assert.AreEqual(32767, v[0]); Assert.AreEqual(-32767, v[1]); Assert.AreEqual(0, v[2]); Assert.AreEqual(2, v[3]);
        Assert.AreEqual(32767, v[4]); Assert.AreEqual(-32768, v[5]);
        var bytes = new byte[2 * x.Length];
        Pcm.ToInt16LittleEndian(x, bytes);
        for (int i = 0; i < x.Length; i++) Assert.AreEqual(v[i], BinaryPrimitives.ReadInt16LittleEndian(bytes.AsSpan(2 * i)));
    }

    [TestMethod]
    public void Wav_StreamedHeaderHasOpenLength_KnownLengthIsExact()
    {
        var x = Speech.Value;
        var w = new ArrayBufferWriter<byte>();
        var streamed = new WavEncoder();
        streamed.WriteHeader(w);
        for (int i = 0; i < x.Length; i += 4800) streamed.Encode(x.AsSpan(i, Math.Min(4800, x.Length - i)), w);
        streamed.Complete(w);
        Assert.AreEqual(44 + 2 * x.Length, w.WrittenCount);
        Assert.AreEqual(uint.MaxValue, BinaryPrimitives.ReadUInt32LittleEndian(w.WrittenSpan[4..]));
        Assert.AreEqual(uint.MaxValue, BinaryPrimitives.ReadUInt32LittleEndian(w.WrittenSpan[40..]));

        using var ms = new MemoryStream();
        Wav.Write(ms, x);
        var file = ms.ToArray();
        Assert.AreEqual(36 + 2 * x.Length, BinaryPrimitives.ReadInt32LittleEndian(file.AsSpan(4)));
        Assert.AreEqual(2 * x.Length, BinaryPrimitives.ReadInt32LittleEndian(file.AsSpan(40)));
        CollectionAssert.AreEqual(w.WrittenSpan[44..].ToArray(), file[44..]);
    }

    private sealed record Page(byte Flags, long Granule, uint Sequence, List<byte[]> Packets);

    /// <summary>Parses Ogg pages, checking capture patterns and CRCs.</summary>
    private static List<Page> ParseOgg(ReadOnlySpan<byte> data)
    {
        var pages = new List<Page>();
        int p = 0;
        var partial = new List<byte>();
        while (p < data.Length)
        {
            Assert.IsTrue(data.Slice(p, 4).SequenceEqual("OggS"u8), $"capture pattern at {p}");
            int segs = data[p + 26], size = 27 + segs;
            var lacing = data.Slice(p + 27, segs);
            foreach (var l in lacing) size += l;
            var page = data.Slice(p, size).ToArray();
            uint crc = BinaryPrimitives.ReadUInt32LittleEndian(page.AsSpan(22));
            BinaryPrimitives.WriteUInt32LittleEndian(page.AsSpan(22), 0);
            Assert.AreEqual(OggCrc.Compute(page), crc, $"CRC of page {pages.Count}");
            var packets = new List<byte[]>();
            int o = 27 + segs;
            foreach (var l in lacing)
            {
                partial.AddRange(page.AsSpan(o, l).ToArray());
                o += l;
                if (l < 255) { packets.Add(partial.ToArray()); partial.Clear(); }
            }
            pages.Add(new Page(page[5], BinaryPrimitives.ReadInt64LittleEndian(page.AsSpan(6)), BinaryPrimitives.ReadUInt32LittleEndian(page.AsSpan(18)), packets));
            p += size;
        }
        Assert.IsEmpty(partial, "a packet continues past the last page");
        return pages;
    }

    [TestMethod]
    [DataRow(4800)]   // the stream's 0.2 s first block
    [DataRow(28800)]  // 1.2 s blocks
    [DataRow(333)]    // blocks that are not whole Opus frames
    public void OggOpus_IsValidAndDecodesToTheInput(int block)
    {
        var x = Speech.Value;
        var w = new ArrayBufferWriter<byte>();
        using var enc = new OggOpusEncoder();
        enc.WriteHeader(w);
        for (int i = 0; i < x.Length; i += block)
        {
            enc.Encode(x.AsSpan(i, Math.Min(block, x.Length - i)), w);
            ParseOgg(w.WrittenSpan); // every Encode ends on a page boundary: the bytes so far are whole pages
        }
        enc.Complete(w);
        var pages = ParseOgg(w.WrittenSpan);

        Assert.AreEqual(0x02, pages[0].Flags);
        Assert.AreEqual(0x04, pages[^1].Flags);
        for (int i = 0; i < pages.Count; i++) Assert.AreEqual((uint)i, pages[i].Sequence);
        var head = pages[0].Packets.Single();
        Assert.IsTrue(head.AsSpan(0, 8).SequenceEqual("OpusHead"u8));
        Assert.AreEqual(1, head[9]);
        int preSkip = BinaryPrimitives.ReadUInt16LittleEndian(head.AsSpan(10));
        Assert.AreEqual(24000u, BinaryPrimitives.ReadUInt32LittleEndian(head.AsSpan(12)));
        Assert.IsTrue(pages[1].Packets.Single().AsSpan(0, 8).SequenceEqual("OpusTags"u8));
        Assert.AreEqual(preSkip + 2L * x.Length, pages[^1].Granule, "the last granule trims the padding");
        for (int i = 3; i < pages.Count; i++) Assert.IsGreaterThanOrEqualTo(pages[i - 1].Granule, pages[i].Granule);

        // decode (managed decoder), drop the pre-skip, compare
#pragma warning disable CS0618
        var dec = new Concentus.Structs.OpusDecoder(24000, 1);
#pragma warning restore CS0618
        var y = new List<float>();
        var frame = new float[5760];
        foreach (var packet in pages.Skip(2).SelectMany(p => p.Packets))
        {
            int n = dec.Decode(packet, frame, 5760, false);
            y.AddRange(frame.AsSpan(0, n).ToArray());
        }
        var decoded = y.Skip(preSkip / 2).Take(x.Length).ToArray();
        Assert.HasCount(x.Length, decoded);
        double dot = 0, xx = 0, yy = 0;
        for (int i = 0; i < x.Length; i++) { dot += x[i] * decoded[i]; xx += x[i] * x[i]; yy += decoded[i] * decoded[i]; }
        double corr = dot / Math.Sqrt(xx * yy);
        Assert.IsGreaterThan(0.95, corr, $"correlation {corr}");
        Assert.IsLessThan(2 * x.Length / 8, w.WrittenCount, "smaller than an eighth of 16-bit PCM");
    }

    [TestMethod]
    public void Create_KnowsTheFormats()
    {
        Assert.AreEqual("audio/wav", AudioEncoder.Create("wav").ContentType);
        Assert.AreEqual("audio/ogg; codecs=opus", AudioEncoder.Create("opus").ContentType);
        Assert.AreEqual("application/octet-stream", AudioEncoder.Create("pcm").ContentType);
        Assert.ThrowsExactly<ArgumentException>(() => AudioEncoder.Create("mp3"));
    }
}
