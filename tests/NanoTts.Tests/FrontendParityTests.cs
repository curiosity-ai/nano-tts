using System.Numerics;
using System.Text.Json;
using NanoTts.English;
using NanoTts.Text;

namespace NanoTts.Tests;

/// <summary>The English front end against nano_frontend.py's output (tools/reference/dump_frontend.py).</summary>
[TestClass]
public sealed class FrontendParityTests
{
    private static readonly Lazy<JsonElement> Reference = new(() =>
        JsonDocument.Parse(File.ReadAllBytes(Fixtures.Dir("frontend", "reference.json"))).RootElement);

    private static IEnumerable<JsonElement> Corpus => Reference.Value.GetProperty("corpus").EnumerateArray();

    private static EnglishLanguage Lang(char code) => code == 'a' ? AmericanEnglish.Language : BritishEnglish.Language;

    [TestMethod]
    public void Tokenizer()
    {
        var tok = SharedEnglishData.Value.Tokenizer;
        var fails = new List<string>();
        foreach (var c in Corpus)
        {
            var lines = c.GetProperty("tokens").EnumerateArray().ToList();
            var texts = SplitLines(c.GetProperty("text").GetString()!);
            for (int l = 0; l < lines.Count; l++)
            {
                var want = lines[l].EnumerateArray().Select(t => (t[0].GetString()!, t[1].GetString()!)).ToList();
                var got = tok.Tokenize(MisakiG2P.Preprocess(texts[l]).Text).Select(t => (t.Text, t.Whitespace)).ToList();
                if (!want.SequenceEqual(got))
                    fails.Add($"{texts[l]}\n  want {string.Join("|", want)}\n  got  {string.Join("|", got)}");
            }
        }
        Assert.IsEmpty(fails, string.Join("\n", fails));
    }

    [TestMethod]
    public void Tagger()
    {
        var g2p = AmericanEnglish.Language.Frontend.G2P;
        var fails = new List<string>();
        foreach (var c in Corpus)
        {
            var lines = c.GetProperty("pos").EnumerateArray().ToList();
            var texts = SplitLines(c.GetProperty("text").GetString()!);
            for (int l = 0; l < lines.Count; l++)
            {
                var want = lines[l].EnumerateArray().Select(t => t.GetString()!).ToArray();
                var (_, got) = g2p.TokenizeAndTag(MisakiG2P.Preprocess(texts[l]).Text);
                if (!want.SequenceEqual(got)) fails.Add($"{texts[l]}\n  want {string.Join(" ", want)}\n  got  {string.Join(" ", got)}");
            }
        }
        Assert.IsEmpty(fails, string.Join("\n", fails));
    }

    // The lines the reference tagged: Kokoro splits the text on \n+ after stripping it, and skips blank lines.
    private static List<string> SplitLines(string text) =>
        System.Text.RegularExpressions.Regex.Split(text.Trim(), @"\n+").Where(x => x.Trim().Length > 0).ToList();

    [TestMethod]
    public void Guesser()
    {
        var g = SharedEnglishData.Value.Guesser;
        var fails = new List<string>();
        foreach (var p in Reference.Value.GetProperty("guesser").EnumerateObject())
        {
            var arpa = p.Value[0].EnumerateArray().Select(x => x.GetString()!).ToList();
            var got = g.ArpabetOf(p.Name);
            if (!arpa.SequenceEqual(got)) fails.Add($"{p.Name}: arpabet want {string.Join(" ", arpa)} got {string.Join(" ", got)}");
            var ps = g.Guess(p.Name);
            if (ps != p.Value[1].GetString()) fails.Add($"{p.Name}: want {p.Value[1].GetString()} got {ps}");
        }
        Assert.IsEmpty(fails, string.Join("\n", fails));
    }

    [TestMethod]
    public void Numbers()
    {
        var fails = new List<string>();
        foreach (var p in Reference.Value.GetProperty("numbers").EnumerateObject())
        {
            var n = BigInteger.Parse(p.Name);
            void Check(string kind, string got)
            {
                var want = p.Value.GetProperty(kind).GetString();
                if (want != got) fails.Add($"{p.Name} {kind}: want '{want}' got '{got}'");
            }
            Check("cardinal", NumberWords.Cardinal(n));
            if (n.Sign >= 0) Check("ordinal", NumberWords.Ordinal(n));
            else Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => NumberWords.Ordinal(n));
            Check("year", NumberWords.Year(n));
        }
        Assert.IsEmpty(fails, string.Join("\n", fails));
    }

    [TestMethod]
    [DataRow('a')]
    [DataRow('b')]
    public void Chunks(char accent)
    {
        var lang = Lang(accent);
        var tts = new TextToSpeech(lang);
        var fails = new List<string>();
        int total = 0;
        foreach (var c in Corpus)
        {
            string text = c.GetProperty("text").GetString()!;
            var want = c.GetProperty(accent.ToString()).EnumerateArray().ToList();
            List<(PhonemeChunk Chunk, ModelInput Input)> got;
            try { got = tts.Prepare(text).ToList(); }
            catch (Exception e) { fails.Add($"{text}: {e.GetType().Name} {e.Message}\n{e.StackTrace}"); continue; }
            total++;
            if (want.Count != got.Count)
            {
                fails.Add($"{text}: {want.Count} chunks, got {got.Count}: {string.Join(" / ", got.Select(g => g.Chunk.Phonemes))}");
                continue;
            }
            for (int i = 0; i < want.Count; i++)
            {
                var w = want[i];
                var (chunk, input) = got[i];
                if (w.GetProperty("graphemes").GetString() != chunk.Graphemes)
                    fails.Add($"{text}: graphemes\n  want {w.GetProperty("graphemes").GetString()}\n  got  {chunk.Graphemes}");
                if (w.GetProperty("phonemes").GetString() != chunk.Phonemes)
                    fails.Add($"{text}: phonemes\n  want {w.GetProperty("phonemes").GetString()}\n  got  {chunk.Phonemes}");
                else if (!w.GetProperty("ids").EnumerateArray().Select(x => x.GetInt32()).SequenceEqual(input.Ids))
                    fails.Add($"{text}: ids differ");
                if (!w.GetProperty("tags").EnumerateArray().Select(x => x.GetInt32()).SequenceEqual(input.Tags))
                    fails.Add($"{text}: tags\n  want {string.Join(",", w.GetProperty("tags").EnumerateArray())}\n  got  {string.Join(",", input.Tags)}");
            }
        }
        Assert.IsEmpty(fails, $"{fails.Count} failures:\n" + string.Join("\n", fails));
    }
}

/// <summary>A paragraph over 510 phonemes, split where KPipeline's waterfall splits it (reference: nano_frontend.py).</summary>
[TestClass]
public sealed class ChunkingTests
{
    [TestMethod]
    [DataRow('a')]
    [DataRow('b')]
    public void LongParagraph_SplitsAsReference(char accent)
    {
        var r = JsonDocument.Parse(File.ReadAllBytes(Fixtures.Dir("frontend", "long.json"))).RootElement;
        var want = r.GetProperty(accent.ToString()).EnumerateArray().Select(x => x.GetString()).ToList();
        var lang = accent == 'a' ? AmericanEnglish.Language : BritishEnglish.Language;
        var got = lang.Phonemize(r.GetProperty("text").GetString()!).Select(c => c.Phonemes).ToList();
        CollectionAssert.AreEqual(want, got);
        Assert.IsTrue(got.All(p => p.Length <= 510));
    }

    [TestMethod]
    public void ConcurrentCalls_GiveTheSameAudio()
    {
        var tts = new TextToSpeech(AmericanEnglish.Language);
        string[] texts = ["One, two, three.", "The weather is lovely today!", "Is it nine?", "Hello from a very small model."];
        var expected = texts.Select(t => tts.Speak(t)).ToArray();
        var got = new float[texts.Length * 4][];
        Parallel.For(0, got.Length, i => got[i] = tts.Speak(texts[i % texts.Length]));
        for (int i = 0; i < got.Length; i++) CollectionAssert.AreEqual(expected[i % texts.Length], got[i]);
    }
}
