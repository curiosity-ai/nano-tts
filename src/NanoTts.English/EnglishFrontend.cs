using System.Text;
using NanoTts.Text;
using System.Text.RegularExpressions;

namespace NanoTts.English;

/// <summary>
/// Kokoro-82M's English front end as nano_frontend.py packages it: misaki's G2P over spaCy's tokenizer and tagger; for
/// words no lexicon covers, espeak-ng's precomputed answers, else the g2p_en network; and KPipeline's chunking into
/// pieces of at most 510 phonemes.
/// </summary>
internal sealed partial class EnglishFrontend : NanoTts.Text.IPhonemizer
{
    private static readonly Dictionary<string, string> ContractionEnds = new()
    {
        ["s"] = "", ["ll"] = "l", ["d"] = "d", ["ve"] = "v", ["re"] = "ɹ", ["t"] = "t", ["m"] = "m",
    };
    private static readonly Dictionary<string, string> SymbolWords = new()
    {
        ["+"] = "plus", ["°"] = "degrees", ["%"] = "percent", ["&"] = "and", ["="] = "equals", ["@"] = "at", ["/"] = "slash",
    };
    private static readonly Dictionary<string, string> ApostrophePrefix = new() { ["o"] = "O", ["d"] = "d", ["l"] = "l" };
    private const string Puncts = ";:,.!?—…\"“”";

    private readonly EspeakTable _table;
    private readonly Guesser _guesser;

    public MisakiG2P G2P { get; }

    public EnglishFrontend(SharedEnglishData shared, bool british, Lexicon lexicon, EspeakTable table)
    {
        _table = table;
        _guesser = shared.Guesser;
        G2P = new MisakiG2P(shared.Tokenizer, shared.Tagger, lexicon, Fallback, "");
    }

    [GeneratedRegex(@"[\p{L}\p{Nl}\p{No}]+(?:['’][\p{L}\p{Nl}\p{No}]+)*|\p{Nd}+|\s+|[\uD800-\uDBFF][\uDC00-\uDFFF]|.", RegexOptions.Singleline | RegexOptions.CultureInvariant)]
    private static partial Regex Runs();

    [GeneratedRegex(@"(?<=[a-z])(?=[A-Z])", RegexOptions.CultureInvariant)]
    private static partial Regex Camel();

    [GeneratedRegex(@"(s|x|z|sh|ch)$", RegexOptions.CultureInvariant)]
    private static partial Regex Sibilant();

    [GeneratedRegex(@"\n+", RegexOptions.CultureInvariant)]
    private static partial Regex Lines();

    [GeneratedRegex(" +", RegexOptions.CultureInvariant)]
    private static partial Regex Spaces();

    private static string? Possessive(string? ps, string spelling)
    {
        if (string.IsNullOrEmpty(ps)) return ps;
        return ps + (Sibilant().IsMatch(Py.Lower(spelling)) ? "ᵻz" : "z");
    }

    /// <summary>A run of letters (apostrophes inside) as espeak-ng reads it: the table (lower case, then accents
    /// folded); a contraction ending on the base; camelCase parts apart; else the guesser.</summary>
    private (string? Ps, bool Exact) Word(string w)
    {
        w = Py.Strip(w.Replace('’', '\''), "'");
        var parts = Camel().Split(w).Where(x => x.Length > 0).ToArray();
        if (parts.Length > 1)
        {
            var got = parts.Select(Word).ToArray();
            if (parts[0] == "Mc")
            {
                string next = got[1].Ps ?? "";
                got[0] = (next.Length > 0 && next[0] is 'k' or 'ɡ' ? "mə" : "mək", true);
            }
            return (string.Join(" ", got.Where(g => !string.IsNullOrEmpty(g.Ps)).Select(g => g.Ps)), got.All(g => g.Exact));
        }
        string lower = Py.Lower(w);
        if (_table.TryGet(lower, out var p)) return (p, true);
        string folded = Py.FoldAccents(lower);
        if (folded != lower && _table.TryGet(folded, out p)) return (p, true);
        int ap = w.LastIndexOf('\'');
        if (ap > 0)
        {
            string head = w[..ap], tail = Py.Lower(w[(ap + 1)..]);
            if (ContractionEnds.TryGetValue(tail, out var end))
            {
                var (ps, ok) = Word(head);
                return (tail == "s" ? Possessive(ps, head) : ps + end, ok);
            }
        }
        if (w.Contains('\''))
        {
            int i = w.IndexOf('\'');
            string first = w[..i], rest = w[(i + 1)..];
            var got = Word(rest);
            if (!ApostrophePrefix.TryGetValue(Py.Lower(first), out var lead))
            {
                var got0 = Word(first);
                return (got0.Ps + got.Ps, got0.Exact && got.Exact);
            }
            return (lead + got.Ps, got.Exact);
        }
        return (_guesser.Guess(w.Replace("æ", "ae").Replace("œ", "oe").Replace("Æ", "Ae").Replace("Œ", "Oe")), false);
    }

    private (string? Ps, bool Exact) Number(string d)
    {
        if (_table.TryGet(d, out var p)) return (p, true);
        return (G2P.Run(NumberWords.Cardinal(System.Numerics.BigInteger.Parse(d))).Phonemes, false);
    }

    private static char Kind(string r)
    {
        var first = System.Text.Rune.GetRuneAt(r, 0);
        if (Py.IsAlpha(first)) return 'L';
        if (Py.IsDigit(first)) return 'D';
        if (Py.IsSpace(r)) return ' ';
        return '\0';
    }

    /// <summary>What Kokoro's fallback (espeak-ng on the whole token) returns: the table for a listed word, exactly;
    /// otherwise the token read in runs (letters, digits, symbols) joined as espeak-ng joins them.</summary>
    private string? Fallback(MToken tk)
    {
        if (_table.TryGet(Py.Lower(tk.Text), out var whole) && !Camel().IsMatch(tk.Text)) return whole;
        var runs = Runs().Matches(tk.Text).Select(m => m.Value).ToList();
        string KindOf(int i) => i < 0 || i >= runs.Count ? "" : Kind(runs[i]) switch { '\0' => runs[i], var c => c.ToString() };
        var outp = new StringBuilder();
        for (int i = 0; i < runs.Count; i++)
        {
            string k = KindOf(i), prev = KindOf(i - 1), nxt = KindOf(i + 1);
            if (k is "L" or "D")
            {
                string? ps;
                try { ps = k == "L" ? Word(runs[i]).Ps : Number(runs[i]).Ps; }
                catch (FormatException) { ps = null; }
                if (!string.IsNullOrEmpty(ps))
                    outp.Append(outp.Length > 0 && prev is "L" or "D" && prev != k ? " " : "").Append(ps);
            }
            else if (k == "-") outp.Append(prev == "D" && nxt == "D" ? " " + Word("dash").Ps + " " : prev == "L" && nxt == "L" ? "" : " ");
            else if (k == "–") outp.Append(' ');
            else if (k.Length == 1 && Puncts.Contains(k[0])) outp.Append(k);
            else if (SymbolWords.TryGetValue(k, out var sw)) outp.Append(' ').Append(Word(sw).Ps).Append(' ');
            else if (k == " ") outp.Append(' ');
        }
        string s = Spaces().Replace(outp.ToString(), " ").Trim(' ');
        return s.Length > 0 ? s : null;
    }

    // ------------------------------------------------------------- KPipeline's English chunking

    private static string TokensToPs(List<MToken> tokens, int count)
    {
        var sb = new StringBuilder();
        for (int i = 0; i < count; i++) sb.Append(tokens[i].Phonemes).Append(tokens[i].Whitespace.Length > 0 ? " " : "");
        return Py.Strip(sb.ToString());
    }

    private static readonly string[] Waterfall = ["!.?…", ":;", ",—"];

    private static int WaterfallLast(List<MToken> tokens, int nextCount)
    {
        foreach (var w in Waterfall)
        {
            int z = -1;
            for (int i = tokens.Count - 1; i >= 0; i--)
                if (tokens[i].Phonemes is { Length: 1 } p && w.Contains(p[0])) { z = i; break; }
            if (z < 0) continue;
            z++;
            if (z < tokens.Count && tokens[z].Phonemes is ")" or "”") z++;
            if (nextCount - TokensToPs(tokens, z).Length <= 510) return z;
        }
        return tokens.Count;
    }

    private static IEnumerable<(string Graphemes, string Phonemes, List<MToken> Tokens)> EnTokenize(List<MToken> tokens)
    {
        var tks = new List<MToken>();
        int pcount = 0;
        static string Graphemes(List<MToken> t, int n)
        {
            var sb = new StringBuilder();
            for (int i = 0; i < n; i++) sb.Append(t[i].Text).Append(t[i].Whitespace);
            return Py.Strip(sb.ToString());
        }
        foreach (var t in tokens)
        {
            t.Phonemes ??= "";
            string nextPs = t.Phonemes + (t.Whitespace.Length > 0 ? " " : "");
            int nextPcount = pcount + Py.RStrip(nextPs).Length;
            if (nextPcount > 510)
            {
                int z = WaterfallLast(tks, nextPcount);
                yield return (Graphemes(tks, z), TokensToPs(tks, z), tks.GetRange(0, z));
                tks = tks.GetRange(z, tks.Count - z);
                pcount = TokensToPs(tks, tks.Count).Length;
                if (tks.Count == 0) nextPs = Py.LStrip(nextPs);
            }
            tks.Add(t);
            pcount += nextPs.Length;
        }
        if (tks.Count > 0) yield return (Graphemes(tks, tks.Count), TokensToPs(tks, tks.Count), tks);
    }

    /// <summary>Text → chunks of at most 510 phonemes, as Kokoro's KPipeline(lang_code, model=False) yields them.
    /// Lazy: each line of the text is phonemized when the chunks before it have been consumed.</summary>
    public IEnumerable<PhonemeChunk> Phonemize(string text)
    {
        foreach (var graphemes in Lines().Split(Py.Strip(text)))
        {
            if (Py.Strip(graphemes).Length == 0) continue;
            var (_, tokens) = G2P.Run(graphemes);
            foreach (var (gs, ps, tks) in EnTokenize(tokens))
            {
                if (ps.Length == 0) continue;
                yield return new PhonemeChunk(gs, ps.Length > 510 ? ps[..510] : ps,
                    tks.Select(t => new PhonemeToken(t.Phonemes ?? "", t.Tag, t.Whitespace.Length > 0)).ToArray());
            }
        }
    }
}
