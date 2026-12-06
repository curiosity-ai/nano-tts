namespace NanoTts.English;

/// <summary>British English: the language object to pass to <see cref="TextToSpeech"/>.</summary>
public static class BritishEnglish
{
    private static readonly Lazy<EnglishLanguage> Instance = new(() =>
    {
        var asm = typeof(BritishEnglish).Assembly;
        return new EnglishLanguage(true,
            () => SharedEnglishData.Open(asm, "NanoTts.English.GB.lexicon.tsv.gz"),
            () => SharedEnglishData.Open(asm, "NanoTts.English.GB.espeak.tsv.gz"),
            () => SharedEnglishData.Open(asm, "NanoTts.English.GB.voices.safetensors"),
            "bf_emma");
    });

    /// <summary>The shared instance (its data loads on first use).</summary>
    public static EnglishLanguage Language => Instance.Value;
}
