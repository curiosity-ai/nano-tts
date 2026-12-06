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

    [TestMethod]
    public void Stream_EqualsSpeak()
    {
        var tts = new TextToSpeech(AmericanEnglish.Language);
        const string text = "First line.\nSecond line, a little longer.";
        var whole = tts.Speak(text);
        var parts = tts.Stream(text).ToList();
        Assert.HasCount(2, parts);
        CollectionAssert.AreEqual(whole, parts.SelectMany(p => p).ToArray());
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
