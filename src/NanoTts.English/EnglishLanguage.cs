using System.Reflection;
using NanoTts.Text;

namespace NanoTts.English;

/// <summary>The parts of the English front end both accents share: spaCy's tokenizer and tagger and the g2p_en guesser.</summary>
internal sealed class SharedEnglishData
{
    public SpacyTokenizer Tokenizer { get; }
    public SpacyTagger Tagger { get; }
    public Guesser Guesser { get; }

    private SharedEnglishData()
    {
        var asm = typeof(SharedEnglishData).Assembly;
        using (var tok = Open(asm, "NanoTts.English.tokenizer.json.br")) Tokenizer = new SpacyTokenizer(tok);
        using (var meta = Open(asm, "NanoTts.English.tagger.json"))
        using (var w = Open(asm, "NanoTts.English.tagger.safetensors.br"))
            Tagger = new SpacyTagger(meta, w, Tokenizer);
        using (var g = Open(asm, "NanoTts.English.g2p.safetensors.br")) Guesser = new Guesser(g);
    }

    private static readonly Lazy<SharedEnglishData> Instance = new(() => new SharedEnglishData());
    public static SharedEnglishData Value => Instance.Value;

    internal static Stream Open(Assembly asm, string name) => NanoTtsModel.Open(asm, name);
}

/// <summary>
/// English as Kokoro-82M speaks it, in one accent: American ('a') or British ('b'). Thread-safe. The accent packages
/// expose ready instances (NanoTts.English.US: <c>AmericanEnglish.Language</c>, NanoTts.English.GB:
/// <c>BritishEnglish.Language</c>).
/// </summary>
public sealed class EnglishLanguage : ILanguage
{
    private readonly Lazy<EnglishFrontend> _frontend;
    private readonly Lazy<IReadOnlyDictionary<string, Voice>> _voices;

    /// <param name="british">British rather than American English.</param>
    /// <param name="lexicon">Opens misaki's lexicon for the accent: upstream's lexicon-{us,gb}.tsv.gz (gzipped or not) or
    /// the packages' front-coded word table.</param>
    /// <param name="espeak">Opens espeak-ng's precomputed pronunciations (espeak-{us,gb}.tsv.gz, or a word table), or null
    /// to go without.</param>
    /// <param name="voices">Opens a safetensors file of the accent's voices (decompressed, if the file is compressed).</param>
    public EnglishLanguage(bool british, Func<Stream> lexicon, Func<Stream>? espeak, Func<Stream> voices, string defaultVoice)
    {
        ArgumentNullException.ThrowIfNull(lexicon);
        ArgumentNullException.ThrowIfNull(voices);
        British = british;
        DefaultVoice = defaultVoice;
        _frontend = new(() =>
        {
            Lexicon lex;
            using (var s = lexicon()) lex = new Lexicon(british, s);
            return new EnglishFrontend(SharedEnglishData.Value, british, lex, new EspeakTable(espeak));
        });
        _voices = new(() => { using var s = voices(); return Voice.LoadAll(s); });
    }

    public bool British { get; }
    public char Code => British ? 'b' : 'a';
    public string DefaultVoice { get; }
    public IReadOnlyDictionary<string, Voice> Voices => _voices.Value;

    internal EnglishFrontend Frontend => _frontend.Value;

    /// <summary>Text → chunks of at most 510 phonemes, as Kokoro's KPipeline yields them. Lazy: each line of the text
    /// is phonemized when enumeration reaches it.</summary>
    public IEnumerable<PhonemeChunk> Phonemize(string text) => Frontend.Phonemize(text);

    /// <summary>Text → phonemes in one string (the chunks' phonemes joined by spaces).</summary>
    public string ToPhonemes(string text) => string.Join(" ", Phonemize(text).Select(c => c.Phonemes));
}
