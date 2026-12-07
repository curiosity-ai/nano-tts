namespace NanoTts.English;

/// <summary>American English: the language object to pass to <see cref="TextToSpeech"/>.</summary>
public static class AmericanEnglish
{
    private static readonly Lazy<EnglishLanguage> Instance = new(() =>
    {
        var asm = typeof(AmericanEnglish).Assembly;
        return new EnglishLanguage(false,
            () => SharedEnglishData.Open(asm, "NanoTts.English.US.lexicon.ntw.br"),
            () => SharedEnglishData.Open(asm, "NanoTts.English.US.espeak.ntw.br"),
            () => SharedEnglishData.Open(asm, "NanoTts.English.US.voices.safetensors.br"),
            "af_heart");
    });

    /// <summary>The shared instance (its data loads on first use).</summary>
    public static EnglishLanguage Language => Instance.Value;
}
