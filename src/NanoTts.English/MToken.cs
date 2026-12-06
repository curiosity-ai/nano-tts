namespace NanoTts.English;

/// <summary>misaki's MToken with its `_` extension fields.</summary>
internal sealed class MToken
{
    public string Text = "";
    public string Tag = "";
    public string Whitespace = "";
    public string? Phonemes;

    // misaki's token._ (an addict.Dict: missing fields read as None)
    public bool IsHead = true;
    public string? Alias;
    public double? Stress;
    public string? Currency;
    public string NumFlags = "";
    public bool Prespace;

    public MToken Clone() => (MToken)MemberwiseClone();
}

/// <summary>misaki's TokenContext: whether the next word starts with a vowel (null: unknown or punctuation), and
/// whether it is "to".</summary>
internal readonly record struct TokenContext(bool? FutureVowel = null, bool FutureTo = false);
