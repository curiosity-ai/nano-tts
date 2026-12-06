namespace NanoTts.Text;

/// <summary>One word (or punctuation mark) of a chunk: its phonemes, its part-of-speech tag and whether a space follows.</summary>
public readonly record struct PhonemeToken(string Phonemes, string? Tag, bool Whitespace);

/// <summary>A piece of text the model reads in one go (at most 510 phonemes), as Kokoro's pipeline yields it.</summary>
public sealed record PhonemeChunk(string Graphemes, string Phonemes, IReadOnlyList<PhonemeToken> Tokens);

/// <summary>Text → phoneme chunks. Implementations are thread-safe and lazy: chunks are produced as they are enumerated.</summary>
public interface IPhonemizer
{
    IEnumerable<PhonemeChunk> Phonemize(string text);
}

/// <summary>A language (or accent) the model speaks: a phonemizer and the voices made for it.</summary>
public interface ILanguage : IPhonemizer
{
    /// <summary>Kokoro's language code, the first letter of its voices' names ('a' American English, 'b' British English).</summary>
    char Code { get; }

    /// <summary>The voices of this language, by name (such as af_heart).</summary>
    IReadOnlyDictionary<string, Voice> Voices { get; }

    /// <summary>The voice used when none is named.</summary>
    string DefaultVoice { get; }
}
