using System.Buffers;
using NanoTts.Text;

namespace NanoTts;

/// <summary>
/// Text → speech: a language's phonemizer, its voices and the model. Thread-safe; one instance can serve many callers.
/// </summary>
/// <example>
/// <code>
/// var tts = new TextToSpeech(AmericanEnglish.Language);
/// float[] audio = tts.Speak("Hello from a very small model.", "af_heart");
/// Wav.Write("hello.wav", audio, tts.SampleRate);
/// </code>
/// </example>
public sealed class TextToSpeech
{
    public TextToSpeech(ILanguage language, NanoTtsModel? model = null)
    {
        Language = language ?? throw new ArgumentNullException(nameof(language));
        Model = model ?? NanoTtsModel.Load();
    }

    public ILanguage Language { get; }
    public NanoTtsModel Model { get; }
    public int SampleRate => Model.SampleRate;

    /// <summary>A voice of the language by name (null: its default voice).</summary>
    public Voice GetVoice(string? name = null)
    {
        name ??= Language.DefaultVoice;
        return Language.Voices.TryGetValue(name, out var v) ? v
            : throw new KeyNotFoundException($"No voice '{name}'. Voices: {string.Join(", ", Language.Voices.Keys)}.");
    }

    /// <summary>The model's input for each chunk of the text, lazily.</summary>
    public IEnumerable<(PhonemeChunk Chunk, ModelInput Input)> Prepare(string text)
    {
        foreach (var chunk in Language.Phonemize(text))
            if (ModelInput.From(chunk, Model.Config) is { } input) yield return (chunk, input);
    }

    /// <summary>Text → float32 audio at <see cref="SampleRate"/>.</summary>
    /// <param name="speed">1 is the voice's natural pace; 1.2 is 20 % faster.</param>
    /// <param name="seed">Seed of the breath noise: the same seed gives the same audio, and the reference's.</param>
    public float[] Speak(string text, string? voice = null, float speed = 1f, ulong seed = 0)
    {
        var w = new ArrayBufferWriter<float>();
        Speak(text, w, voice, speed, seed);
        return w.WrittenSpan.ToArray();
    }

    /// <summary>Text → audio appended to <paramref name="output"/>. Returns the number of samples written.</summary>
    public int Speak(string text, IBufferWriter<float> output, string? voice = null, float speed = 1f, ulong seed = 0)
        => Speak(text, output, GetVoice(voice), speed, seed);

    /// <inheritdoc cref="Speak(string, IBufferWriter{float}, string?, float, ulong)"/>
    public int Speak(string text, IBufferWriter<float> output, Voice voice, float speed = 1f, ulong seed = 0)
    {
        int n = 0;
        foreach (var (_, input) in Prepare(text)) n += Synthesize(input, voice, output, speed, seed);
        return n;
    }

    /// <summary>Text → one block of audio per chunk (a sentence or a line, at most 510 phonemes), each produced only
    /// when the enumeration asks for it, so playback can start after the first.</summary>
    public IEnumerable<float[]> Stream(string text, string? voice = null, float speed = 1f, ulong seed = 0)
    {
        var v = GetVoice(voice);
        var w = new ArrayBufferWriter<float>();
        foreach (var (_, input) in Prepare(text))
        {
            w.ResetWrittenCount();
            Synthesize(input, v, w, speed, seed);
            yield return w.WrittenSpan.ToArray();
        }
    }

    /// <summary>One chunk's model input → audio appended to <paramref name="output"/>.</summary>
    public int Synthesize(ModelInput input, Voice voice, IBufferWriter<float> output, float speed = 1f, ulong seed = 0)
        => Model.Synthesize(input.Ids, input.Tags, voice.StyleFor(input.Ids.Length), output, speed, seed);
}
