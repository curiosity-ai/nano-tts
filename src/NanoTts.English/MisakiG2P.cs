using System.Text;
using System.Text.RegularExpressions;

namespace NanoTts.English;

/// <summary>
/// misaki 0.9.4's English G2P (en.py, Apache-2.0, (c) hexgrad) as nano_frontend.py vendors it, with spaCy's tokenizer
/// and tagger replaced by their data-driven ports: text → tokens with phonemes and part-of-speech tags.
/// </summary>
internal sealed partial class MisakiG2P
{
    private const string SubtokenJunks = "',-._‘’/";
    private const string Puncts = ";:,.!?—…\"“”";
    private const string NonQuotePuncts = ";:,.!?—…";
    private const string Vowels = "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ";
    private const string Consonants = "bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ";
    private static readonly HashSet<string> PunctTags = [".", ",", "-LRB-", "-RRB-", "``", "\"\"", "''", ":", "$", "#", "NFP"];
    private static readonly Dictionary<string, string> PunctTagPhonemes = new()
    {
        ["-LRB-"] = "(", ["-RRB-"] = ")", ["``"] = "“", ["\"\""] = "”", ["''"] = "”",
    };
    private static readonly HashSet<string> CurrencySymbols = ["$", "£", "€"];

    private readonly SpacyTokenizer _tokenizer;
    private readonly SpacyTagger _tagger;
    private readonly Lexicon _lexicon;
    private readonly Func<MToken, string?>? _fallback;
    private readonly string? _unk;

    public MisakiG2P(SpacyTokenizer tokenizer, SpacyTagger tagger, Lexicon lexicon, Func<MToken, string?>? fallback, string? unk)
    {
        _tokenizer = tokenizer;
        _tagger = tagger;
        _lexicon = lexicon;
        _fallback = fallback;
        _unk = unk;
    }

    [GeneratedRegex(@"\[([^\]]+)\]\(([^\)]*)\)", RegexOptions.CultureInvariant)]
    private static partial Regex LinkRegex();

    [GeneratedRegex(@"^['‘’]+|\p{Lu}(?=\p{Lu}\p{Ll})|(?:^-)?(?:\d?[,.]?\d)+|[\-_]+|['‘’]{2,}|\p{L}*?(?:['‘’]\p{L})*?\p{Ll}(?=\p{Lu})|\p{L}+(?:['‘’]\p{L})*|[\uD800-\uDBFF][\uDC00-\uDFFF]|[^\-_\p{L}'‘’\d]|['‘’]+$", RegexOptions.CultureInvariant)]
    private static partial Regex SubtokenRegex();

    [GeneratedRegex(@"^[0-9]+$", RegexOptions.CultureInvariant)]
    private static partial Regex DigitsRegex();

    private static bool IsDigitStr(string s) => DigitsRegex().IsMatch(s);

    /// <summary>misaki's markdown-like features: [word](/phonemes/), [word](stress number), [word](#flags).</summary>
    public static (string Text, List<string> Tokens, Dictionary<int, object> Features) Preprocess(string text)
    {
        var result = new StringBuilder();
        var tokens = new List<string>();
        var features = new Dictionary<int, object>();
        int lastEnd = 0;
        text = Py.LStrip(text);
        foreach (Match m in LinkRegex().Matches(text))
        {
            string between = text[lastEnd..m.Index];
            result.Append(between);
            tokens.AddRange(Py.SplitWhitespace(between));
            string f = m.Groups[2].Value;
            object? feature = null;
            string digits = f.Length > 0 && f[0] is '-' or '+' ? f[1..] : f;
            if (IsDigitStr(digits)) feature = (double)int.Parse(f, System.Globalization.CultureInfo.InvariantCulture);
            else if (f is "0.5" or "+0.5") feature = 0.5;
            else if (f == "-0.5") feature = -0.5;
            else if (f.Length > 1 && f[0] == '/' && f[^1] == '/') feature = f[0] + Py.RStrip(f[1..], "/");
            else if (f.Length > 1 && f[0] == '#' && f[^1] == '#') feature = f[0] + Py.RStrip(f[1..], "#");
            if (feature is not null) features[tokens.Count] = feature;
            result.Append(m.Groups[1].Value);
            tokens.Add(m.Groups[1].Value);
            lastEnd = m.Index + m.Length;
        }
        if (lastEnd < text.Length)
        {
            result.Append(text[lastEnd..]);
            tokens.AddRange(Py.SplitWhitespace(text[lastEnd..]));
        }
        return (result.ToString(), tokens, features);
    }

    public (List<SpacyToken> Tokens, string[] Tags) TokenizeAndTag(string text)
    {
        var doc = _tokenizer.Tokenize(text);
        return (doc, _tagger.Tag(doc));
    }

    private List<MToken> Tokenize(string text, List<string> tokens, Dictionary<int, object> features)
    {
        var (doc, tags) = TokenizeAndTag(text);
        var mts = new List<MToken>(doc.Count);
        for (int i = 0; i < doc.Count; i++)
            mts.Add(new MToken { Text = doc[i].Text, Tag = tags[i], Whitespace = doc[i].Whitespace, IsHead = true, NumFlags = "", Prespace = false });
        if (features.Count == 0) return mts;
        // _align: for each token, the index of the whitespace-split piece holding its first character
        var owner = new List<int>();
        for (int k = 0; k < tokens.Count; k++)
            for (int c = 0; c < tokens[k].Length; c++) owner.Add(k);
        var y2x = new int[mts.Count];
        for (int j = 0, pos = 0; j < mts.Count; j++)
        {
            y2x[j] = pos < owner.Count ? owner[pos] : -1;
            pos += mts[j].Text.Length;
        }
        foreach (var (k, v) in features)
        {
            int i = 0;
            for (int j = 0; j < y2x.Length; j++)
            {
                if (y2x[j] != k) continue;
                var t = mts[j];
                if (v is double d) t.Stress = d;
                else if (v is string s && s.StartsWith('/'))
                {
                    t.IsHead = i == 0;
                    t.Phonemes = i == 0 ? Py.LStrip(s, "/") : "";
                }
                else if (v is string s2 && s2.StartsWith('#')) t.NumFlags = Py.LStrip(s2, "#");
                i++;
            }
        }
        return mts;
    }

    private static int CaseWeight(string text)
    {
        int w = 0;
        foreach (var r in text.EnumerateRunes())
        {
            string c = r.ToString();
            w += c == Py.Lower(c) ? 1 : 2;
        }
        return w;
    }

    public static MToken MergeTokens(IReadOnlyList<MToken> tokens, string? unk = null)
    {
        var stress = tokens.Where(t => t.Stress is not null).Select(t => t.Stress!.Value).Distinct().ToList();
        var currency = tokens.Where(t => t.Currency is not null).Select(t => t.Currency!).ToList();
        string? phonemes = null;
        if (unk is not null)
        {
            var sb = new StringBuilder();
            foreach (var tk in tokens)
            {
                if (tk.Prespace && sb.Length > 0 && !Py.IsSpace(sb[^1]) && !string.IsNullOrEmpty(tk.Phonemes)) sb.Append(' ');
                sb.Append(tk.Phonemes ?? unk);
            }
            phonemes = sb.ToString();
        }
        var text = new StringBuilder();
        for (int i = 0; i < tokens.Count - 1; i++) text.Append(tokens[i].Text).Append(tokens[i].Whitespace);
        text.Append(tokens[^1].Text);
        MToken best = tokens[0];
        int bw = CaseWeight(best.Text);
        for (int i = 1; i < tokens.Count; i++)
        {
            int w = CaseWeight(tokens[i].Text);
            if (w > bw) { best = tokens[i]; bw = w; }
        }
        var flags = new SortedSet<char>(tokens.SelectMany(t => t.NumFlags), Comparer<char>.Create((a, b) => a.CompareTo(b)));
        return new MToken
        {
            Text = text.ToString(),
            Tag = best.Tag,
            Whitespace = tokens[^1].Whitespace,
            Phonemes = phonemes,
            IsHead = tokens[0].IsHead,
            Alias = null,
            Stress = stress.Count == 1 ? stress[0] : null,
            Currency = currency.Count > 0 ? currency.Max(StringComparer.Ordinal) : null,
            NumFlags = new string(flags.ToArray()),
            Prespace = tokens[0].Prespace,
        };
    }

    private List<MToken> FoldLeft(List<MToken> tokens)
    {
        var result = new List<MToken>();
        foreach (var t in tokens)
        {
            var tk = t;
            if (result.Count > 0 && !tk.IsHead)
            {
                var prev = result[^1];
                result.RemoveAt(result.Count - 1);
                tk = MergeTokens([prev, tk], _unk);
            }
            result.Add(tk);
        }
        return result;
    }

    private static bool AllLatinLower(string text)
    {
        foreach (var r in text.EnumerateRunes())
        {
            string l = Py.Lower(r.ToString());
            if (l.Length != 1 || l[0] < 97 || l[0] > 122) return false;
        }
        return true;
    }

    /// <summary>Tokens split into subtokens; a word is either one token or a list of subtokens with no space between.</summary>
    private static List<object> Retokenize(List<MToken> tokens)
    {
        var words = new List<object>();
        string? currency = null;
        for (int i = 0; i < tokens.Count; i++)
        {
            var token = tokens[i];
            List<MToken> tks;
            if (token.Alias is null && token.Phonemes is null)
            {
                tks = SubtokenRegex().Matches(token.Text).Select(m => new MToken
                {
                    Text = m.Value, Tag = token.Tag, Whitespace = "", Phonemes = null,
                    IsHead = true, NumFlags = token.NumFlags, Stress = token.Stress, Prespace = false,
                }).ToList();
                if (tks.Count == 0) continue; // misaki would fail on a token with no subtokens
            }
            else tks = [token];
            tks[^1].Whitespace = token.Whitespace;
            for (int j = 0; j < tks.Count; j++)
            {
                var tk = tks[j];
                if (tk.Alias is not null || tk.Phonemes is not null) { }
                else if (tk.Tag == "$" && CurrencySymbols.Contains(tk.Text))
                {
                    currency = tk.Text;
                    tk.Phonemes = "";
                }
                else if (tk.Tag == ":" && tk.Text is "-" or "–")
                {
                    tk.Phonemes = "—";
                }
                else if (PunctTags.Contains(tk.Tag) && !AllLatinLower(tk.Text))
                {
                    tk.Phonemes = PunctTagPhonemes.TryGetValue(tk.Tag, out var p) ? p : new string(tk.Text.Where(c => Puncts.Contains(c)).ToArray());
                }
                else if (currency is not null)
                {
                    if (tk.Tag != "CD") currency = null;
                    else if (j + 1 == tks.Count && (i + 1 == tokens.Count || tokens[i + 1].Tag != "CD")) tk.Currency = currency;
                }
                else if (0 < j && j < tks.Count - 1 && tk.Text == "2"
                         && Py.IsAlpha(Py.Tail(tks[j - 1].Text, 1) + Py.Head(tks[j + 1].Text, 1)))
                {
                    tk.Alias = "to";
                }

                if (tk.Alias is not null || tk.Phonemes is not null) words.Add(tk);
                else if (words.Count > 0 && words[^1] is List<MToken> last && last[^1].Whitespace.Length == 0)
                {
                    tk.IsHead = false;
                    last.Add(tk);
                }
                else words.Add(tk.Whitespace.Length > 0 ? tk : new List<MToken> { tk });
            }
        }
        for (int i = 0; i < words.Count; i++)
            if (words[i] is List<MToken> { Count: 1 } one) words[i] = one[0];
        return words;
    }

    private static TokenContext Context(TokenContext ctx, string? ps, MToken token)
    {
        bool? vowel = ctx.FutureVowel;
        if (!string.IsNullOrEmpty(ps))
        {
            foreach (var c in ps)
            {
                if (Vowels.Contains(c) || Consonants.Contains(c) || NonQuotePuncts.Contains(c))
                {
                    vowel = NonQuotePuncts.Contains(c) ? null : Vowels.Contains(c);
                    break;
                }
            }
        }
        bool futureTo = token.Text is "to" or "To" || (token.Text == "TO" && token.Tag is "TO" or "IN");
        return new TokenContext(vowel, futureTo);
    }

    private static void ResolveTokens(List<MToken> tokens)
    {
        var tb = new StringBuilder();
        for (int i = 0; i < tokens.Count - 1; i++) tb.Append(tokens[i].Text).Append(tokens[i].Whitespace);
        tb.Append(tokens[^1].Text);
        string text = tb.ToString();
        var kinds = new HashSet<int>();
        foreach (var r in text.EnumerateRunes())
        {
            if (r.Value < 0x10000 && SubtokenJunks.Contains((char)r.Value)) continue;
            kinds.Add(Py.IsAlpha(r) ? 0 : IsDigitStr(r.ToString()) ? 1 : 2);
        }
        bool prespace = text.Contains(' ') || text.Contains('/') || kinds.Count > 1;
        for (int i = 0; i < tokens.Count; i++)
        {
            var tk = tokens[i];
            if (tk.Phonemes is null)
            {
                if (i == tokens.Count - 1 && tk.Text.Length == 1 && NonQuotePuncts.Contains(tk.Text[0])) tk.Phonemes = tk.Text;
                else if (tk.Text.All(c => SubtokenJunks.Contains(c))) tk.Phonemes = "";
            }
            else if (i > 0) tk.Prespace = prespace;
        }
        if (prespace) return;
        var indices = new List<(bool Primary, int Weight, int Index)>();
        for (int i = 0; i < tokens.Count; i++)
            if (!string.IsNullOrEmpty(tokens[i].Phonemes))
                indices.Add((tokens[i].Phonemes!.Contains(Lexicon.Primary), Lexicon.StressWeight(tokens[i].Phonemes), i));
        if (indices.Count == 2 && tokens[indices[0].Index].Text.Length == 1)
        {
            int i = indices[1].Index;
            tokens[i].Phonemes = Lexicon.ApplyStress(tokens[i].Phonemes, -0.5);
            return;
        }
        if (indices.Count < 2 || indices.Count(x => x.Primary) <= (indices.Count + 1) / 2) return;
        indices.Sort((a, b) => a.Primary != b.Primary ? a.Primary.CompareTo(b.Primary) : a.Weight != b.Weight ? a.Weight.CompareTo(b.Weight) : a.Index.CompareTo(b.Index));
        foreach (var (_, _, i) in indices.Take(indices.Count / 2))
            tokens[i].Phonemes = Lexicon.ApplyStress(tokens[i].Phonemes, -0.5);
    }

    /// <summary>Text → (phonemes, tokens), as misaki's G2P.__call__.</summary>
    public (string Phonemes, List<MToken> Tokens) Run(string text)
    {
        var (pre, toks, features) = Preprocess(text);
        var tokens = Tokenize(pre, toks, features);
        tokens = FoldLeft(tokens);
        var words = Retokenize(tokens);
        var ctx = new TokenContext();
        for (int wi = words.Count - 1; wi >= 0; wi--)
        {
            if (words[wi] is MToken w)
            {
                if (w.Phonemes is null) w.Phonemes = _lexicon.Phonemize(w, ctx);
                if (w.Phonemes is null && _fallback is not null) w.Phonemes = _fallback(w);
                ctx = Context(ctx, w.Phonemes, w);
                continue;
            }
            var list = (List<MToken>)words[wi];
            int left = 0, right = list.Count;
            bool shouldFallback = false;
            while (left < right)
            {
                MToken? tk = null;
                bool blocked = false;
                for (int k = left; k < right; k++)
                    if (list[k].Alias is not null || list[k].Phonemes is not null) { blocked = true; break; }
                if (!blocked) tk = MergeTokens(list.GetRange(left, right - left));
                string? ps = tk is null ? null : _lexicon.Phonemize(tk, ctx);
                if (ps is not null)
                {
                    list[left].Phonemes = ps;
                    for (int k = left + 1; k < right; k++) list[k].Phonemes = "";
                    ctx = Context(ctx, ps, tk!);
                    right = left;
                    left = 0;
                }
                else if (left + 1 < right) left++;
                else
                {
                    right--;
                    var t = list[right];
                    if (t.Phonemes is null)
                    {
                        if (t.Text.All(c => SubtokenJunks.Contains(c))) t.Phonemes = "";
                        else if (_fallback is not null) { shouldFallback = true; break; }
                    }
                    left = 0;
                }
            }
            if (shouldFallback)
            {
                var tk = MergeTokens(list);
                list[0].Phonemes = _fallback!(tk);
                for (int k = 1; k < list.Count; k++) list[k].Phonemes = "";
            }
            else ResolveTokens(list);
        }
        var result = new List<MToken>(words.Count);
        foreach (var w in words) result.Add(w is List<MToken> l ? MergeTokens(l, _unk) : (MToken)w);
        var sb = new StringBuilder();
        foreach (var tk in result)
        {
            if (!string.IsNullOrEmpty(tk.Phonemes)) tk.Phonemes = tk.Phonemes.Replace('ɾ', 'T').Replace('ʔ', 't');
            sb.Append(tk.Phonemes ?? _unk).Append(tk.Whitespace);
        }
        return (sb.ToString(), result);
    }
}
