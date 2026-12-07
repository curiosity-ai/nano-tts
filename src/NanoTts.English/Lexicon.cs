using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace NanoTts.English;

/// <summary>
/// misaki 0.9.4's English lexicon logic (en.py, Apache-2.0, (c) hexgrad): gold and silver dictionaries, special cases,
/// stems (-s, -ed, -ing), stress rules and number reading. Ported line by line from the reference's vendored copy.
/// </summary>
internal sealed partial class Lexicon
{
    public const char Primary = 'ˈ', Secondary = 'ˌ';
    private const string Stresses = "ˌˈ";
    private const string Vowels = "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ";
    private const string UsTaus = "AIOWYiuæɑəɛɪɹʊʌ";
    private static readonly (double, double) CapStresses = (0.5, 2);
    private static readonly Dictionary<string, (string Unit, string Sub)> Currencies = new()
    {
        ["$"] = ("dollar", "cent"), ["£"] = ("pound", "pence"), ["€"] = ("euro", "cent"),
    };
    private static readonly HashSet<string> Ordinals = ["st", "nd", "rd", "th"];
    private static readonly Dictionary<string, string> AddSymbols = new() { ["."] = "dot", ["/"] = "slash" };
    internal static readonly Dictionary<string, string> Symbols = new() { ["%"] = "percent", ["&"] = "and", ["+"] = "plus", ["@"] = "at" };

    private readonly bool _british;
    // a value is a string, or a Dictionary<string, string?> of phonemes by tag (with "DEFAULT")
    private readonly Dictionary<string, object> _golds, _silvers;

    /// <param name="lexicon">misaki's lexicon as a word table ("tier\tword\tphonemes" lines; see <see cref="WordTable"/>).</param>
    public Lexicon(bool british, Stream lexicon)
    {
        _british = british;
        var g = new Dictionary<string, object>(200_000, StringComparer.Ordinal);
        var s = new Dictionary<string, object>(200_000, StringComparer.Ordinal);
        using var r = new StreamReader(new MemoryStream(WordTable.ReadTsv(lexicon)), Encoding.UTF8);
        string? line;
        while ((line = r.ReadLine()) is not null)
        {
            int a = line.IndexOf('\t'), b = line.IndexOf('\t', a + 1);
            if (a < 0 || b < 0) continue;
            string tier = line[..a], word = line[(a + 1)..b], v = line[(b + 1)..];
            object value = v.StartsWith('{') ? ParseByTag(v) : v;
            (tier == "g" ? g : s)[word] = value;
        }
        _golds = Grow(g);
        _silvers = Grow(s);
    }

    private static Dictionary<string, string?> ParseByTag(string json)
    {
        using var doc = JsonDocument.Parse(json);
        return doc.RootElement.EnumerateObject().ToDictionary(p => p.Name, p => p.Value.ValueKind == JsonValueKind.Null ? null : p.Value.GetString(), StringComparer.Ordinal);
    }

    /// <summary>grow_dictionary: lower-case words also as Capitalised, Capitalised words also lower-case; the original
    /// entries win.</summary>
    private static Dictionary<string, object> Grow(Dictionary<string, object> d)
    {
        var e = new Dictionary<string, object>(d.Count, StringComparer.Ordinal);
        foreach (var (k, v) in d)
        {
            if (k.Length < 2) continue;
            string lower = Py.Lower(k);
            if (k == lower)
            {
                string cap = Py.Capitalize(k);
                if (k != cap) e[cap] = v;
            }
            else if (k == Py.Capitalize(lower)) e[lower] = v;
        }
        foreach (var (k, v) in d) e[k] = v;
        return e;
    }

    public bool HasGold(string w) => _golds.ContainsKey(w);

    // ------------------------------------------------------------- stress

    public static string? ApplyStress(string? ps, double? stress)
    {
        if (stress is null || ps is null) return ps;
        double s = stress.Value;
        static bool HasAny(string x, string set) => x.AsSpan().IndexOfAny(set) >= 0;
        if (s < -1) return ps.Replace(Primary.ToString(), "").Replace(Secondary.ToString(), "");
        if (s == -1 || ((s == 0 || s == -0.5) && ps.Contains(Primary)))
            return ps.Replace(Secondary.ToString(), "").Replace(Primary, Secondary);
        if ((s == 0 || s == 0.5 || s == 1) && !HasAny(ps, Stresses))
        {
            if (!HasAny(ps, Vowels)) return ps;
            return Restress(Secondary, ps);
        }
        if (s >= 1 && !ps.Contains(Primary) && ps.Contains(Secondary)) return ps.Replace(Secondary, Primary);
        if (s > 1 && !HasAny(ps, Stresses))
        {
            if (!HasAny(ps, Vowels)) return ps;
            return Restress(Primary, ps);
        }
        return ps;
    }

    /// <summary>The stress mark placed right before the first vowel (misaki's restress of a mark prepended to ps).</summary>
    private static string Restress(char mark, string ps)
    {
        int j = ps.AsSpan().IndexOfAny(Vowels);
        return ps[..j] + mark + ps[j..];
    }

    public static int StressWeight(string? ps)
    {
        if (string.IsNullOrEmpty(ps)) return 0;
        int w = 0;
        foreach (var c in ps) w += "AIOQWYʤʧ".Contains(c) ? 2 : 1;
        return w;
    }

    private static bool IsAsciiDigits(string s) => s.Length > 0 && s.All(char.IsAsciiDigit);

    // ------------------------------------------------------------- lookup

    private (string? Ps, bool Ok) GetNnp(string word)
    {
        var sb = new StringBuilder();
        foreach (var r in word.EnumerateRunes())
        {
            if (!Py.IsAlpha(r)) continue;
            var v = _golds.GetValueOrDefault(Py.Upper(r.ToString()));
            string? p = v as string ?? (v as Dictionary<string, string?>)?.GetValueOrDefault("DEFAULT");
            if (p is null) return (null, false);
            sb.Append(p);
        }
        var ps = ApplyStress(sb.ToString(), 0)!;
        int k = ps.LastIndexOf(Secondary);
        return (k >= 0 ? ps[..k] + Primary + ps[(k + 1)..] : ps, true);
    }

    public static string? ParentTag(string? tag)
    {
        if (tag is null) return null;
        if (tag.StartsWith("VB", StringComparison.Ordinal)) return "VERB";
        if (tag.StartsWith("NN", StringComparison.Ordinal)) return "NOUN";
        if (tag.StartsWith("ADV", StringComparison.Ordinal) || tag.StartsWith("RB", StringComparison.Ordinal)) return "ADV";
        if (tag.StartsWith("ADJ", StringComparison.Ordinal) || tag.StartsWith("JJ", StringComparison.Ordinal)) return "ADJ";
        return tag;
    }

    private string GoldString(string w, string? tag = null)
    {
        var v = _golds[w];
        if (v is string s) return s;
        var d = (Dictionary<string, string?>)v;
        return (tag is not null ? d.GetValueOrDefault(tag) : null) ?? d["DEFAULT"]!;
    }

    [GeneratedRegex(@"^(?i:vs)\.?$", RegexOptions.CultureInvariant)]
    private static partial Regex VsRegex();

    private string? GetSpecialCase(string word, string tag, double? stress, TokenContext ctx)
    {
        if (tag == "ADD" && AddSymbols.TryGetValue(word, out var add)) return Lookup(add, null, -0.5, ctx);
        if (Symbols.TryGetValue(word, out var sym)) return Lookup(sym, null, null, ctx);
        string stripped = Py.Strip(word, ".");
        if (stripped.Contains('.') && Py.IsAlpha(word.Replace(".", "")) && word.Split('.').Max(x => x.Length) < 3)
            return GetNnp(word).Ps;
        if (word is "a" or "A") return tag == "DT" ? "ɐ" : "ˈA";
        if (word is "am" or "Am" or "AM")
        {
            if (tag.StartsWith("NN", StringComparison.Ordinal)) return GetNnp(word).Ps;
            if (ctx.FutureVowel is null || word != "am" || (stress is not null && stress != 0 && stress > 0)) return GoldString("am");
            return "ɐm";
        }
        if (word is "an" or "An" or "AN")
        {
            if (word == "AN" && tag.StartsWith("NN", StringComparison.Ordinal)) return GetNnp(word).Ps;
            return "ɐn";
        }
        if (word == "I" && tag == "PRP") return Secondary + "I";
        if (word is "by" or "By" or "BY" && ParentTag(tag) == "ADV") return "bˈI";
        if (word is "to" or "To" || (word == "TO" && tag is "TO" or "IN"))
            return ctx.FutureVowel switch { null => GoldString("to"), false => "tə", true => "tʊ" };
        if (word is "in" or "In" || (word == "IN" && tag != "NNP"))
            return (ctx.FutureVowel is null || tag != "IN" ? Primary.ToString() : "") + "ɪn";
        if (word is "the" or "The" || (word == "THE" && tag == "DT")) return ctx.FutureVowel == true ? "ði" : "ðə";
        if (tag == "IN" && VsRegex().IsMatch(word)) return Lookup("versus", null, null, ctx);
        if (word is "used" or "Used" or "USED")
            return tag is "VBD" or "JJ" && ctx.FutureTo ? GoldString("used", "VBD") : GoldString("used", "DEFAULT");
        return null;
    }

    private bool IsKnown(string word, string? tag)
    {
        if (_golds.ContainsKey(word) || Symbols.ContainsKey(word) || _silvers.ContainsKey(word)) return true;
        if (!Py.IsAlpha(word) || !word.All(IsLexiconOrd)) return false;
        if (word.Length == 1) return true;
        if (word == Py.Upper(word) && _golds.ContainsKey(Py.Lower(word))) return true;
        return word[1..] == Py.Upper(word[1..]);
    }

    public static bool IsLexiconOrd(char c) => c == '\'' || c == '-' || c is >= 'A' and <= 'Z' or >= 'a' and <= 'z';

    public string? Lookup(string word, string? tag, double? stress, TokenContext? ctx)
    {
        bool? isNnp = null;
        if (word == Py.Upper(word) && !_golds.ContainsKey(word))
        {
            word = Py.Lower(word);
            isNnp = tag == "NNP";
        }
        object? v = _golds.GetValueOrDefault(word);
        if (v is null && isNnp != true) v = _silvers.GetValueOrDefault(word);
        string? ps;
        if (v is Dictionary<string, string?> d)
        {
            string? t = tag;
            if (ctx is { FutureVowel: null } && d.ContainsKey("None")) t = "None";
            else if (t is null || !d.ContainsKey(t)) t = ParentTag(t);
            ps = t is not null && d.TryGetValue(t, out var x) ? x : d["DEFAULT"];
        }
        else ps = v as string;
        if (ps is null || (isNnp == true && !ps.Contains(Primary)))
        {
            // misaki: ps, rating = get_NNP(word); a failed guess leaves ps None
            var (nnp, ok) = GetNnp(word);
            return ok ? nnp : null;
        }
        return ApplyStress(ps, stress);
    }

    private string? S(string? stem)
    {
        if (string.IsNullOrEmpty(stem)) return null;
        char c = stem[^1];
        if ("ptkfθ".Contains(c)) return stem + "s";
        if ("szʃʒʧʤ".Contains(c)) return stem + (_british ? "ɪ" : "ᵻ") + "z";
        return stem + "z";
    }

    private (string? Ps, bool Matched) StemS(string word, string? tag, double? stress, TokenContext? ctx)
    {
        if (word.Length < 3 || !word.EndsWith('s')) return (null, false);
        string stem;
        if (!word.EndsWith("ss", StringComparison.Ordinal) && IsKnown(word[..^1], tag)) stem = word[..^1];
        else if ((word.EndsWith("'s", StringComparison.Ordinal) || (word.Length > 4 && word.EndsWith("es", StringComparison.Ordinal) && !word.EndsWith("ies", StringComparison.Ordinal)))
                 && IsKnown(word[..^2], tag)) stem = word[..^2];
        else if (word.Length > 4 && word.EndsWith("ies", StringComparison.Ordinal) && IsKnown(word[..^3] + "y", tag)) stem = word[..^3] + "y";
        else return (null, false);
        return (S(Lookup(stem, tag, stress, ctx)), true);
    }

    private string? Ed(string? stem)
    {
        if (string.IsNullOrEmpty(stem)) return null;
        char c = stem[^1];
        if ("pkfθʃsʧ".Contains(c)) return stem + "t";
        if (c == 'd') return stem + (_british ? "ɪ" : "ᵻ") + "d";
        if (c != 't') return stem + "d";
        if (_british || stem.Length < 2) return stem + "ɪd";
        if (UsTaus.Contains(stem[^2])) return stem[..^1] + "ɾᵻd";
        return stem + "ᵻd";
    }

    private (string? Ps, bool Matched) StemEd(string word, string? tag, double? stress, TokenContext? ctx)
    {
        if (word.Length < 4 || !word.EndsWith('d')) return (null, false);
        string stem;
        if (!word.EndsWith("dd", StringComparison.Ordinal) && IsKnown(word[..^1], tag)) stem = word[..^1];
        else if (word.Length > 4 && word.EndsWith("ed", StringComparison.Ordinal) && !word.EndsWith("eed", StringComparison.Ordinal) && IsKnown(word[..^2], tag)) stem = word[..^2];
        else return (null, false);
        return (Ed(Lookup(stem, tag, stress, ctx)), true);
    }

    private string? Ing(string? stem)
    {
        if (string.IsNullOrEmpty(stem)) return null;
        if (_british)
        {
            if ("əː".Contains(stem[^1])) return null;
        }
        else if (stem.Length > 1 && stem[^1] == 't' && UsTaus.Contains(stem[^2])) return stem[..^1] + "ɾɪŋ";
        return stem + "ɪŋ";
    }

    [GeneratedRegex(@"([bcdgklmnprstvxz])\1ing$|cking$", RegexOptions.CultureInvariant)]
    private static partial Regex DoubledIng();

    private (string? Ps, bool Matched) StemIng(string word, string? tag, double? stress, TokenContext? ctx)
    {
        if (word.Length < 5 || !word.EndsWith("ing", StringComparison.Ordinal)) return (null, false);
        string stem;
        if (word.Length > 5 && IsKnown(word[..^3], tag)) stem = word[..^3];
        else if (IsKnown(word[..^3] + "e", tag)) stem = word[..^3] + "e";
        else if (word.Length > 5 && DoubledIng().IsMatch(word) && IsKnown(word[..^4], tag)) stem = word[..^4];
        else return (null, false);
        return (Ing(Lookup(stem, tag, stress, ctx)), true);
    }

    private string? GetWord(string word, string tag, double? stress, TokenContext ctx)
    {
        var sc = GetSpecialCase(word, tag, stress, ctx);
        if (sc is not null) return sc;
        string wl = Py.Lower(word);
        if (word.Length > 1 && Py.IsAlpha(word.Replace("'", "")) && word != wl && (tag != "NNP" || word.Length > 7)
            && !_golds.ContainsKey(word) && !_silvers.ContainsKey(word)
            && (word == Py.Upper(word) || word[1..] == Py.Lower(word[1..]))
            && (_golds.ContainsKey(wl) || _silvers.ContainsKey(wl)
                || StemS(wl, tag, stress, ctx).Ps is { Length: > 0 } || StemEd(wl, tag, stress, ctx).Ps is { Length: > 0 }
                || StemIng(wl, tag, stress, ctx).Ps is { Length: > 0 }))
            word = wl;
        if (IsKnown(word, tag)) return Lookup(word, tag, stress, ctx);
        if (word.EndsWith("s'", StringComparison.Ordinal) && IsKnown(word[..^2] + "'s", tag)) return Lookup(word[..^2] + "'s", tag, stress, ctx);
        if (word.EndsWith('\'') && IsKnown(word[..^1], tag)) return Lookup(word[..^1], tag, stress, ctx);
        var s = StemS(word, tag, stress, ctx).Ps;
        if (s is not null) return s;
        var ed = StemEd(word, tag, stress, ctx).Ps;
        if (ed is not null) return ed;
        return StemIng(word, tag, stress ?? 0.5, ctx).Ps;
    }

    // ------------------------------------------------------------- numbers

    private static bool IsCurrency(string word)
    {
        if (!word.Contains('.')) return true;
        if (word.Count(c => c == '.') > 1) return false;
        string cents = word.Split('.')[1];
        return cents.Length < 3; // misaki also tests set(cents) == {0}, which never holds for a string
    }

    [GeneratedRegex(@"[a-z']+$", RegexOptions.CultureInvariant)]
    private static partial Regex NumSuffix();

    [GeneratedRegex(@"[^a-z]+", RegexOptions.CultureInvariant)]
    private static partial Regex NonLetters();

    private string? GetNumber(string word, string? currency, bool isHead, string numFlags)
    {
        var sm = NumSuffix().Match(word);
        string? suffix = sm.Success ? sm.Value : null;
        if (suffix is not null) word = word[..^suffix.Length];
        var result = new List<string?>();
        if (word.StartsWith('-'))
        {
            result.Add(Lookup("minus", null, null, null));
            word = word[1..];
        }
        void ExtendNum(string num, bool first = true, bool escape = false)
        {
            var splits = NonLetters().Split(escape ? num : NumberWords.Cardinal(System.Numerics.BigInteger.Parse(num)));
            for (int i = 0; i < splits.Length; i++)
            {
                string w = splits[i];
                if (w != "and" || numFlags.Contains('&'))
                {
                    if (first && i == 0 && splits.Length > 1 && w == "one" && numFlags.Contains('a')) result.Add("ə");
                    else result.Add(Lookup(w, null, w == "point" ? -2 : null, null));
                }
                else if (w == "and" && numFlags.Contains('n') && result.Count > 0)
                    result[^1] = result[^1] + "ən";
            }
        }
        bool currencyKnown = currency is not null && Currencies.ContainsKey(currency);
        if (IsAsciiDigits(word) && suffix is not null && Ordinals.Contains(suffix))
            ExtendNum(NumberWords.Ordinal(System.Numerics.BigInteger.Parse(word)), escape: true);
        else if (result.Count == 0 && word.Length == 4 && !currencyKnown && IsAsciiDigits(word))
            ExtendNum(NumberWords.Year(System.Numerics.BigInteger.Parse(word)), escape: true);
        else if (!isHead && !word.Contains('.'))
        {
            string num = word.Replace(",", "");
            if (num.Length > 0 && (num[0] == '0' || num.Length > 3))
                foreach (var n in num) ExtendNum(n.ToString(), first: false);
            else if (num.Length == 3 && !num.EndsWith("00", StringComparison.Ordinal))
            {
                ExtendNum(num[0].ToString());
                if (num[1] == '0')
                {
                    result.Add(Lookup("O", null, -2, null));
                    ExtendNum(num[2].ToString(), first: false);
                }
                else ExtendNum(num[1..], first: false);
            }
            else ExtendNum(num);
        }
        else if (word.Count(c => c == '.') > 1 || !isHead)
        {
            bool first = true;
            foreach (var num in word.Replace(",", "").Split('.'))
            {
                if (num.Length == 0) { }
                else if (num[0] == '0' || (num.Length != 2 && num[1..].Any(n => n != '0')))
                    foreach (var n in num) ExtendNum(n.ToString(), first: false);
                else ExtendNum(num, first: first);
                first = false;
            }
        }
        else if (currencyKnown && IsCurrency(word))
        {
            var units = Currencies[currency!];
            var parts = word.Replace(",", "").Split('.');
            var pairs = new List<(System.Numerics.BigInteger Num, string Unit)>();
            for (int i = 0; i < Math.Min(parts.Length, 2); i++)
                pairs.Add((parts[i].Length > 0 ? System.Numerics.BigInteger.Parse(parts[i]) : 0, i == 0 ? units.Unit : units.Sub));
            if (pairs.Count > 1)
            {
                if (pairs[1].Num == 0) pairs = pairs.Take(1).ToList();
                else if (pairs[0].Num == 0) pairs = pairs.Skip(1).ToList();
            }
            for (int i = 0; i < pairs.Count; i++)
            {
                var (num, unit) = pairs[i];
                if (i > 0) result.Add(Lookup("and", null, null, null));
                ExtendNum(num.ToString(), first: i == 0);
                result.Add(System.Numerics.BigInteger.Abs(num) != 1 && unit != "pence" ? StemS(unit + "s", null, null, null).Ps : Lookup(unit, null, null, null));
            }
        }
        else
        {
            if (IsAsciiDigits(word)) word = NumberWords.Cardinal(System.Numerics.BigInteger.Parse(word));
            else if (!word.Contains('.'))
            {
                var v = System.Numerics.BigInteger.Parse(word.Replace(",", ""));
                word = suffix is not null && Ordinals.Contains(suffix) ? NumberWords.Ordinal(v) : NumberWords.Cardinal(v);
            }
            else
            {
                word = word.Replace(",", "");
                if (word[0] == '.') word = "point " + string.Join(" ", word[1..].Select(n => NumberWords.Cardinal(n - '0')));
                else word = NumberWords.FromFloat(word);
            }
            ExtendNum(word, escape: true);
        }
        if (result.Count == 0 || result.Any(x => x is null)) return null;
        string res = string.Join(" ", result);
        if (suffix is "s" or "'s") return S(res);
        if (suffix is "ed" or "'d") return Ed(res);
        if (suffix == "ing") return Ing(res);
        return res;
    }

    private string AppendCurrency(string ps, string? currency)
    {
        if (string.IsNullOrEmpty(currency)) return ps;
        string? c = Currencies.TryGetValue(currency, out var u) ? StemS(u.Unit + "s", null, null, null).Ps : null;
        return c is not null ? ps + " " + c : ps;
    }

    private static string NumericIfNeeded(Rune c)
    {
        if (!Py.IsDigit(c)) return c.ToString();
        double n = Rune.GetNumericValue(c);
        return n == Math.Floor(n) && n >= 0 ? ((long)n).ToString(System.Globalization.CultureInfo.InvariantCulture) : c.ToString();
    }

    private static bool IsNumber(string word, bool isHead)
    {
        if (!word.Any(char.IsAsciiDigit)) return false;
        foreach (var s in new[] { "ing", "'d", "ed", "'s", "st", "nd", "rd", "th", "s" })
            if (word.EndsWith(s, StringComparison.Ordinal)) { word = word[..^s.Length]; break; }
        for (int i = 0; i < word.Length; i++)
        {
            char c = word[i];
            if (!(char.IsAsciiDigit(c) || c == ',' || c == '.' || (isHead && i == 0 && c == '-'))) return false;
        }
        return true;
    }

    /// <summary>misaki Lexicon.__call__: phonemes for a token, or null.</summary>
    public string? Phonemize(MToken tk, TokenContext ctx)
    {
        string word = (tk.Alias ?? tk.Text).Replace('‘', '\'').Replace('’', '\'');
        word = Py.NormalizeNfkc(word);
        if (word.Any(c => c > 0x7F))
        {
            var sb = new StringBuilder(word.Length);
            foreach (var r in word.EnumerateRunes()) sb.Append(NumericIfNeeded(r));
            word = sb.ToString();
        }
        double? stress = word == Py.Lower(word) ? null : (word == Py.Upper(word) ? CapStresses.Item2 : CapStresses.Item1);
        var ps = GetWord(word, tk.Tag, stress, ctx);
        if (ps is not null) return ApplyStress(AppendCurrency(ps, tk.Currency), tk.Stress);
        if (IsNumber(word, tk.IsHead))
        {
            try { ps = GetNumber(word, tk.Currency, tk.IsHead, tk.NumFlags); }
            catch (FormatException) { ps = null; } // misaki raises on malformed numbers; read nothing instead
            return ApplyStress(ps, tk.Stress);
        }
        return null;
    }
}
