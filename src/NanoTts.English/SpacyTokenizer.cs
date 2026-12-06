using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace NanoTts.English;

/// <summary>A token: its text, its trailing whitespace ("" or " ") and an exception-table norm (or null).</summary>
internal sealed class SpacyToken(string text, string whitespace = "", string? norm = null)
{
    public string Text = text;
    public string Whitespace = whitespace;
    public readonly string? Norm = norm;
}

/// <summary>
/// spaCy en_core_web_sm's tokenizer from its exported rules (tokenizer.json): affix splitting, infixes, URLs, the
/// exception table, and the second pass that re-joins exception keys split by affixes.
/// </summary>
internal sealed class SpacyTokenizer
{
    private readonly Regex _prefix, _suffix, _infix;
    private readonly Regex? _url;
    private readonly Dictionary<string, (string Orth, string? Norm)[]> _specials;
    private readonly Dictionary<string, ulong> _symbols;
    private readonly Dictionary<string, string> _baseNorms;
    private readonly Dictionary<ulong, string> _lexemeNorm;
    private readonly Dictionary<string, List<(string[] Orths, string Key)>> _rematch = new(StringComparer.Ordinal);

    public SpacyTokenizer(Stream json)
    {
        using var doc = JsonDocument.Parse(json);
        var r = doc.RootElement;
        _prefix = PyRegex.Compile(r.GetProperty("prefix_search").GetString()!);
        _suffix = PyRegex.Compile(r.GetProperty("suffix_search").GetString()!);
        _infix = PyRegex.Compile(r.GetProperty("infix_finditer").GetString()!);
        if (r.TryGetProperty("url_match", out var u) && u.ValueKind == JsonValueKind.String && u.GetString()!.Length > 0)
            _url = PyRegex.Compile(u.GetString()!);
        _specials = new(StringComparer.Ordinal);
        foreach (var p in r.GetProperty("exceptions").EnumerateObject())
            _specials[p.Name] = p.Value.EnumerateArray().Select(e => (e.GetProperty("orth").GetString()!,
                e.TryGetProperty("norm", out var n) && n.ValueKind == JsonValueKind.String ? n.GetString() : null)).ToArray();
        _symbols = r.GetProperty("symbols").EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetUInt64(), StringComparer.Ordinal);
        _baseNorms = r.GetProperty("base_norms").EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetString()!, StringComparer.Ordinal);
        _lexemeNorm = r.GetProperty("lexeme_norm").EnumerateObject().ToDictionary(p => ulong.Parse(p.Name), p => p.Value.GetString()!);
        foreach (var key in _specials.Keys)
        {
            if (FindPrefix(key) == 0 && FindSuffix(key) == 0 && !_infix.IsMatch(key) && !key.Contains(' ')) continue;
            var orths = Span(key, false).Select(t => t.Text).ToArray();
            if (orths.Length >= 2)
            {
                if (!_rematch.TryGetValue(orths[0], out var l)) _rematch[orths[0]] = l = new();
                l.Add((orths, key));
            }
        }
    }

    private int FindPrefix(string s)
    {
        var m = _prefix.Match(s);
        return m.Success ? m.Index + m.Length : 0;
    }

    private int FindSuffix(string s)
    {
        var m = _suffix.Match(s);
        return m.Success ? s.Length - m.Index : 0;
    }

    private IEnumerable<SpacyToken> Special(string key) => _specials[key].Select(e => new SpacyToken(e.Orth, "", e.Norm));

    /// <summary>One whitespace-delimited span, minus its affixes.</summary>
    private List<SpacyToken> Span(string s, bool withSpecials = true)
    {
        var prefixes = new List<string>();
        var suffixes = new List<string>();
        int last = -1;
        while (s.Length > 0 && s.Length != last)
        {
            if (withSpecials && _specials.ContainsKey(s)) break;
            last = s.Length;
            int pre = FindPrefix(s);
            string minusPre = pre > 0 ? s[pre..] : "";
            if (pre > 0 && withSpecials && minusPre.Length > 0 && _specials.ContainsKey(minusPre))
            {
                prefixes.Add(s[..pre]); s = minusPre;
                break;
            }
            int suf = FindSuffix(s[pre..]);
            string minusSuf = suf > 0 ? s[..(s.Length - suf)] : "";
            if (suf > 0 && withSpecials && minusSuf.Length > 0 && _specials.ContainsKey(minusSuf))
            {
                suffixes.Add(s[(s.Length - suf)..]); s = minusSuf;
                break;
            }
            if (pre > 0 && suf > 0 && pre + suf <= s.Length)
            {
                prefixes.Add(s[..pre]); suffixes.Add(s[(s.Length - suf)..]); s = s[pre..(s.Length - suf)];
            }
            else if (pre > 0) { prefixes.Add(s[..pre]); s = minusPre; }
            else if (suf > 0) { suffixes.Add(s[(s.Length - suf)..]); s = minusSuf; }
        }
        var outp = prefixes.Select(p => new SpacyToken(p)).ToList();
        if (s.Length > 0)
        {
            if (withSpecials && _specials.ContainsKey(s)) outp.AddRange(Special(s));
            else if (_url is not null && _url.Match(s) is { Success: true, Index: 0 }) outp.Add(new SpacyToken(s));
            else
            {
                int start = 0;
                foreach (Match m in _infix.Matches(s))
                {
                    int a = m.Index, b = m.Index + m.Length;
                    if (a == 0) continue;
                    if (a != start) outp.Add(new SpacyToken(s[start..a]));
                    if (a != b) outp.Add(new SpacyToken(s[a..b]));
                    start = b;
                }
                if (start < s.Length) outp.Add(new SpacyToken(s[start..]));
            }
        }
        for (int i = suffixes.Count - 1; i >= 0; i--) outp.Add(new SpacyToken(suffixes[i]));
        return outp;
    }

    private void Emit(List<SpacyToken> outp, string span)
    {
        if (_specials.ContainsKey(span)) outp.AddRange(Special(span));
        else outp.AddRange(Span(span));
    }

    /// <summary>spaCy's second pass: exception keys found in the split stream are put back; longest match first, then
    /// leftmost; a match is dropped if either end is inside one already kept.</summary>
    private List<SpacyToken> Rejoin(List<SpacyToken> tokens)
    {
        var spans = new List<(int A, int B, string Key)>();
        for (int i = 0; i < tokens.Count; i++)
        {
            if (!_rematch.TryGetValue(tokens[i].Text, out var cands)) continue;
            foreach (var (seq, key) in cands)
            {
                int end = i + seq.Length;
                if (end > tokens.Count) continue;
                bool ok = true;
                for (int j = 0; j < seq.Length && ok; j++) ok = seq[j] == tokens[i + j].Text;
                if (!ok) continue;
                var sb = new StringBuilder();
                for (int j = i; j < end - 1; j++) sb.Append(tokens[j].Text).Append(tokens[j].Whitespace);
                sb.Append(tokens[end - 1].Text);
                if (sb.ToString() == key) spans.Add((i, end, key));
            }
        }
        if (spans.Count == 0) return tokens;
        var ordered = spans.Select((s, idx) => (s, idx)).OrderBy(x => -(x.s.B - x.s.A)).ThenBy(x => x.s.A).ThenBy(x => x.idx).Select(x => x.s).ToList();
        var seen = new bool[tokens.Count];
        var kept = new List<(int A, int B, string Key)>();
        foreach (var (a, b, key) in ordered)
        {
            if (!seen[a] && !seen[b - 1]) kept.Add((a, b, key));
            for (int j = a; j < b; j++) seen[j] = true;
        }
        kept.Sort((x, y) => x.A != y.A ? x.A.CompareTo(y.A) : x.B != y.B ? x.B.CompareTo(y.B) : string.CompareOrdinal(x.Key, y.Key));
        var outp = new List<SpacyToken>();
        int ti = 0, k = 0;
        while (ti < tokens.Count)
        {
            if (k < kept.Count && kept[k].A == ti)
            {
                var (a, b, key) = kept[k++];
                string tail = tokens[b - 1].Whitespace;
                outp.AddRange(Special(key));
                outp[^1].Whitespace = tail;
                ti = b;
            }
            else outp.Add(tokens[ti++]);
        }
        return outp;
    }

    /// <summary>Tokens with their trailing-space flag (" " or ""); a run of two spaces yields a token for the second.</summary>
    public List<SpacyToken> Tokenize(string text)
    {
        var outp = new List<SpacyToken>();
        if (text.Length == 0) return outp;
        bool inWs = Py.IsSpace(text[0]);
        int start = 0;
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (Py.IsSpace(c) != inWs)
            {
                if (start < i) Emit(outp, text[start..i]);
                if (c == ' ')
                {
                    if (outp.Count > 0) outp[^1].Whitespace = " ";
                    start = i + 1;
                }
                else start = i;
                inWs = !inWs;
            }
        }
        if (start < text.Length)
        {
            Emit(outp, text[start..]);
            if (outp.Count > 0) outp[^1].Whitespace = text.EndsWith(' ') && !inWs ? " " : "";
        }
        return Rejoin(outp);
    }

    public ulong StringId(string s) => _symbols.TryGetValue(s, out var v) ? v : Hashing.Murmur64A(s);

    public string Norm(SpacyToken t)
    {
        if (t.Norm is not null) return t.Norm;
        if (_baseNorms.TryGetValue(t.Text, out var b)) return b;
        return _lexemeNorm.TryGetValue(Hashing.Murmur64A(t.Text), out var n) ? n : Py.Lower(t.Text);
    }
}
