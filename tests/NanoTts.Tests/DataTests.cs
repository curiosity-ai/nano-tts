using System.Buffers.Binary;
using System.IO.Compression;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using NanoTts.English;
using NanoTts.Numerics;

namespace NanoTts.Tests;

/// <summary>The packages' compressed data: word tables and safetensors layouts decode to exactly what was encoded.</summary>
[TestClass]
public sealed class DataTests
{
    [TestMethod]
    [DataRow("US", "lexicon", 183_562)]
    [DataRow("US", "espeak", 739_896)]
    [DataRow("GB", "lexicon", -1)]
    [DataRow("GB", "espeak", 867_493)]
    public void WordTable_DecodesToTheUpstreamTsv(string accent, string table, int lines)
    {
        var asm = accent == "US" ? typeof(AmericanEnglish).Assembly : typeof(BritishEnglish).Assembly;
        string name = $"NanoTts.English.{accent}.{table}.ntw.br";

        // the header records the SHA-256 of the TSV the table was made from
        byte[] raw;
        using (var s = NanoTtsModel.Open(asm, name))
        using (var ms = new MemoryStream()) { s.CopyTo(ms); raw = ms.ToArray(); }
        Assert.IsTrue(raw.AsSpan().StartsWith("NTW1"u8));
        int eol = raw.AsSpan(4).IndexOf((byte)'\n');
        using var meta = JsonDocument.Parse(raw.AsMemory(4, eol));
        string expected = meta.RootElement.GetProperty("tsv_sha256").GetString()!;

        byte[] tsv;
        using (var s = NanoTtsModel.Open(asm, name)) tsv = WordTable.ReadTsv(s);
        Assert.AreEqual(expected, Convert.ToHexStringLower(SHA256.HashData(tsv)));
        if (lines > 0) Assert.AreEqual(lines, tsv.Count(b => b == (byte)'\n'));
    }

    [TestMethod]
    public void WordTable_ReadsPlainAndGzippedTsv()
    {
        var tsv = "g\tcat\tkˈæt\ng\tcats\tkˈæts\ns\tdog\tdˈɔɡ\n"u8.ToArray();
        CollectionAssert.AreEqual(tsv, WordTable.ReadTsv(new MemoryStream(tsv)));
        var gz = new MemoryStream();
        using (var z = new GZipStream(gz, CompressionLevel.Optimal, leaveOpen: true)) z.Write(tsv);
        gz.Position = 0;
        CollectionAssert.AreEqual(tsv, WordTable.ReadTsv(gz));
    }

    [TestMethod]
    [DataRow("")]
    [DataRow("planar")]
    [DataRow("rowdelta,planar")]
    public void SafeTensors_UndoesTheLayout(string layout)
    {
        // a [3, 20] float16 tensor (rows longer than a vector, and a tail) and a [5] one, which rowdelta leaves alone
        var a = Enumerable.Range(0, 60).Select(i => (Half)(MathF.Sin(i * 0.37f) * (i % 7 - 3))).ToArray();
        var b = new[] { (Half)1.5f, (Half)(-2f), Half.Epsilon, (Half)65504f, (Half)(-0.001f) };
        bool planar = layout.Contains("planar"), rowDelta = layout.Contains("rowdelta");

        byte[] Encode(Half[] values, int rows)
        {
            var bits = values.Select(BitConverter.HalfToUInt16Bits).ToArray();
            if (rowDelta && rows > 1)
            {
                int w = bits.Length / rows;
                for (int r = rows - 1; r >= 1; r--)
                    for (int c = 0; c < w; c++) bits[r * w + c] = (ushort)(bits[r * w + c] - bits[(r - 1) * w + c]);
            }
            var bytes = new byte[2 * bits.Length];
            for (int i = 0; i < bits.Length; i++)
            {
                if (planar) { bytes[i] = (byte)(bits[i] >> 8); bytes[bits.Length + i] = (byte)bits[i]; }
                else BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(2 * i), bits[i]);
            }
            return bytes;
        }

        var da = Encode(a, 3);
        var db = Encode(b, 1);
        string meta = layout.Length > 0 ? $"\"__metadata__\":{{\"{SafeTensors.LayoutKey}\":\"{layout}\"}}," : "";
        string header = $"{{{meta}\"a\":{{\"dtype\":\"F16\",\"shape\":[3,20],\"data_offsets\":[0,{da.Length}]}}," +
                        $"\"b\":{{\"dtype\":\"F16\",\"shape\":[5],\"data_offsets\":[{da.Length},{da.Length + db.Length}]}}}}";
        var h = Encoding.UTF8.GetBytes(header);
        var file = new MemoryStream();
        file.Write(BitConverter.GetBytes((long)h.Length));
        file.Write(h);
        file.Write(da);
        file.Write(db);
        file.Position = 0;

        var t = SafeTensors.Load(file);
        CollectionAssert.AreEqual(a.Select(x => (float)x).ToArray(), t["a"].Data);
        CollectionAssert.AreEqual(b.Select(x => (float)x).ToArray(), t["b"].Data);
        CollectionAssert.AreEqual(new[] { 3, 20 }, t["a"].Shape);
    }
}
