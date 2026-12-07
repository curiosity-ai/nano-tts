using NanoTts;
using NanoTts.English;

namespace NanoTts.Server;

/// <summary>The two accents' TextToSpeech (thread-safe, shared) and a gate that keeps synthesis to one stream per core:
/// synthesis is CPU-bound, so more would only slow every stream down.</summary>
public sealed class Speech
{
    private readonly TextToSpeech _us = new(AmericanEnglish.Language);
    private readonly TextToSpeech _gb;

    public Speech()
    {
        _gb = new TextToSpeech(BritishEnglish.Language, _us.Model);
    }

    public SemaphoreSlim Gate { get; } = new(Environment.ProcessorCount);

    public IEnumerable<string> Voices => AmericanEnglish.Language.Voices.Keys.Concat(BritishEnglish.Language.Voices.Keys);

    /// <summary>The TextToSpeech for a voice (its first letter is the accent), or null for an unknown voice.</summary>
    public TextToSpeech? For(string voice)
    {
        var tts = voice.StartsWith('b') ? _gb : _us;
        return tts.Language.Voices.ContainsKey(voice) ? tts : null;
    }

    /// <summary>Loads the model, the lexicons and the voices before the first request needs them.</summary>
    public void WarmUp()
    {
        foreach (var tts in new[] { _us, _gb })
            foreach (var block in tts.StreamBlocks("Warming up: the model, the lexicon and 42 voices are ready to speak.")) { }
    }
}
