using NanoTts.English;

namespace NanoTts.Tests;

/// <summary>Text all the way to audio, against the reference's audio for the same text, voice, speed and seed.</summary>
[TestClass]
public sealed class TextToSpeechTests
{
    [TestMethod]
    [DataRow("hello_af_heart", "Hello there!", "af_heart", 1.0f, 0UL)]
    [DataRow("question_bm_george", "Is it nine?", "bm_george", 1.2f, 7UL)]
    public void Speak_MatchesReference(string name, string text, string voice, float speed, ulong seed)
    {
        var r = Fixtures.Model(name);
        var tts = new TextToSpeech(voice[0] == 'a' ? AmericanEnglish.Language : BritishEnglish.Language);
        var (_, input) = tts.Prepare(text).Single();
        CollectionAssert.AreEqual(r["ids"].Data.Select(x => (int)x).ToArray(), input.Ids);
        CollectionAssert.AreEqual(r["tags"].Data.Select(x => (int)x).ToArray(), input.Tags);
        CollectionAssert.AreEqual(r["style"].Data, tts.GetVoice(voice).StyleFor(input.Ids.Length).ToArray());
        var audio = tts.Speak(text, voice, speed, seed);
        Compare.Close("audio", audio, r["audio"].Span, 0.01, minSnrDb: 40);
    }

    /// <summary>Streamed blocks joined equal the whole render (the reference's stream() contract), for chunks
    /// shorter than one block, of several blocks, and over two chunks.</summary>
    [TestMethod]
    [DataRow("Hi.", 16, 96)]
    [DataRow("The quick brown fox jumps over the lazy dog, and then it runs away into the forest.", 16, 96)]
    [DataRow("First line.\nSecond line, a little longer than the first one.", 8, 24)]
    public void Stream_EqualsSpeak(string text, int first, int block)
    {
        var tts = new TextToSpeech(AmericanEnglish.Language);
        var whole = tts.Speak(text, "af_bella", 1f, 3);
        var blocks = tts.Stream(text, "af_bella", 1f, 3, first, block).ToList();
        var joined = blocks.SelectMany(b => b).ToArray();
        Assert.HasCount(whole.Length, joined);
        Assert.AreEqual(first * 300, blocks[0].Length);
        Compare.Close("stream", joined, whole, 2e-3, minSnrDb: 60);
    }

    [TestMethod]
    public void SynthesisStream_ReadsBlocksInOrder()
    {
        var tts = new TextToSpeech(BritishEnglish.Language);
        var (_, input) = tts.Prepare("Is it nine? I think it is nine o'clock already.").Single();
        using var s = tts.StartStream(input, tts.GetVoice("bm_george"), 1.2f, 7);
        var w = new System.Buffers.ArrayBufferWriter<float>();
        int reads = 0;
        while (!s.IsCompleted) { Assert.AreEqual(s.NextBlockLength, s.Read(w)); reads++; }
        Assert.AreEqual(0, s.Read(w));
        Assert.AreEqual(s.TotalSamples, w.WrittenCount);
        Assert.AreEqual(1 + (s.Frames - 16 + 95) / 96, reads);
        var whole = new System.Buffers.ArrayBufferWriter<float>();
        tts.Synthesize(input, tts.GetVoice("bm_george"), whole, 1.2f, 7);
        Compare.Close("stream", w.WrittenSpan, whole.WrittenSpan, 2e-3, minSnrDb: 60);
    }

    [TestMethod]
    public void Voices_AreSplitByAccent()
    {
        Assert.HasCount(20, AmericanEnglish.Language.Voices);
        Assert.HasCount(8, BritishEnglish.Language.Voices);
        Assert.IsTrue(AmericanEnglish.Language.Voices.Keys.All(k => k[0] == 'a'));
        Assert.IsTrue(BritishEnglish.Language.Voices.Keys.All(k => k[0] == 'b'));
        Assert.AreEqual(510, AmericanEnglish.Language.Voices["af_heart"].Rows);
    }

    [TestMethod]
    public void EmptyText_GivesNoAudio()
    {
        var tts = new TextToSpeech(BritishEnglish.Language);
        Assert.IsEmpty(tts.Speak(""));
        Assert.IsEmpty(tts.Speak("   \n\n "));
    }
}
