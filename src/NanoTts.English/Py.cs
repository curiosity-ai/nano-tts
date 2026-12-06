using System.Globalization;
using System.IO.Compression;
using System.Text;

namespace NanoTts.English;

/// <summary>
/// Python's str semantics where the vendored misaki / spaCy code depends on them (isalpha, isdigit, isupper, lower,
/// capitalize, strip, NFKC / NFKD), working on code points like Python does.
/// </summary>
internal static class Py
{
    public static bool IsSpace(int c) => c is >= 0x1C and <= 0x1F || (c <= 0xFFFF ? char.IsWhiteSpace((char)c) : false);
    public static bool IsSpace(char c) => IsSpace((int)c);

    public static bool IsAlpha(Rune r) => Rune.IsLetter(r);

    public static bool IsAlpha(string s)
    {
        if (s.Length == 0) return false;
        foreach (var r in s.EnumerateRunes()) if (!Rune.IsLetter(r)) return false;
        return true;
    }

    /// <summary>str.isdigit: decimal digits and digit characters such as superscripts.</summary>
    public static bool IsDigit(Rune r)
    {
        var cat = Rune.GetUnicodeCategory(r);
        if (cat == UnicodeCategory.DecimalDigitNumber) return true;
        if (cat != UnicodeCategory.OtherNumber) return false;
        double v = Rune.GetNumericValue(r);
        return v >= 0 && v <= 9 && v == Math.Floor(v) && !IsVulgarFraction(r.Value);
    }

    private static bool IsVulgarFraction(int c) => c is >= 0xBC and <= 0xBE || c is >= 0x2150 and <= 0x215F || c == 0x2189;

    public static bool IsDigit(string s)
    {
        if (s.Length == 0) return false;
        foreach (var r in s.EnumerateRunes()) if (!IsDigit(r)) return false;
        return true;
    }

    public static bool IsSpace(string s)
    {
        if (s.Length == 0) return false;
        foreach (var r in s.EnumerateRunes()) if (!IsSpace(r.Value)) return false;
        return true;
    }

    public static bool IsUpperChar(Rune r) => Rune.IsUpper(r);

    public static string Lower(string s) => s.ToLowerInvariant();
    public static string Upper(string s) => s.ToUpperInvariant();

    /// <summary>str.capitalize: first character in title case, the rest lower case.</summary>
    public static string Capitalize(string s)
    {
        if (s.Length == 0) return s;
        var first = Rune.GetRuneAt(s, 0);
        var head = Rune.ToUpperInvariant(first).ToString();
        return head + s[first.Utf16SequenceLength..].ToLowerInvariant();
    }

    /// <summary>The first n code points (Python s[:n]).</summary>
    public static string Head(string s, int n)
    {
        int i = 0;
        for (int k = 0; k < n && i < s.Length; k++) i += char.IsHighSurrogate(s[i]) && i + 1 < s.Length ? 2 : 1;
        return s[..i];
    }

    /// <summary>The last n code points (Python s[-n:]).</summary>
    public static string Tail(string s, int n)
    {
        int i = s.Length;
        for (int k = 0; k < n && i > 0; k++) i -= i >= 2 && char.IsLowSurrogate(s[i - 1]) && char.IsHighSurrogate(s[i - 2]) ? 2 : 1;
        return s[i..];
    }

    public static string Strip(string s) => TrimPy(s, true, true);
    public static string LStrip(string s) => TrimPy(s, true, false);
    public static string RStrip(string s) => TrimPy(s, false, true);

    private static string TrimPy(string s, bool left, bool right)
    {
        int a = 0, b = s.Length;
        if (left) while (a < b && IsSpace(s[a])) a++;
        if (right) while (b > a && IsSpace(s[b - 1])) b--;
        return a == 0 && b == s.Length ? s : s[a..b];
    }

    public static string Strip(string s, string chars)
    {
        int a = 0, b = s.Length;
        while (a < b && chars.Contains(s[a])) a++;
        while (b > a && chars.Contains(s[b - 1])) b--;
        return s[a..b];
    }

    public static string RStrip(string s, string chars)
    {
        int b = s.Length;
        while (b > 0 && chars.Contains(s[b - 1])) b--;
        return s[..b];
    }

    public static string LStrip(string s, string chars)
    {
        int a = 0;
        while (a < s.Length && chars.Contains(s[a])) a++;
        return s[a..];
    }

    /// <summary>str.split() without arguments: runs of whitespace separate, no empty parts.</summary>
    public static List<string> SplitWhitespace(string s)
    {
        var r = new List<string>();
        int i = 0;
        while (i < s.Length)
        {
            while (i < s.Length && IsSpace(s[i])) i++;
            int a = i;
            while (i < s.Length && !IsSpace(s[i])) i++;
            if (i > a) r.Add(s[a..i]);
        }
        return r;
    }

    // ------------------------------------------------------------- normalisation (tables from Python's unicodedata)

    private static readonly Lazy<(Dictionary<int, int[]> Decomp, Dictionary<int, int> Ccc, Dictionary<long, int> Pairs)> Tables = new(LoadTables);

    private static (Dictionary<int, int[]>, Dictionary<int, int>, Dictionary<long, int>) LoadTables()
    {
        var d = new Dictionary<int, int[]>();
        var c = new Dictionary<int, int>();
        var p = new Dictionary<long, int>();
        using var s = typeof(Py).Assembly.GetManifestResourceStream("NanoTts.English.unicode-norm.txt.gz")
            ?? throw new FileNotFoundException("unicode-norm.txt.gz");
        using var r = new StreamReader(new GZipStream(s, CompressionMode.Decompress), Encoding.ASCII);
        string? line;
        while ((line = r.ReadLine()) is not null)
        {
            if (line.Length == 0 || line[0] == '#') continue;
            var f = line.Split(' ');
            int H(int i) => int.Parse(f[i], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
            switch (f[0])
            {
                case "D": d[H(1)] = f.Skip(2).Select(x => int.Parse(x, NumberStyles.HexNumber, CultureInfo.InvariantCulture)).ToArray(); break;
                case "C": c[H(1)] = int.Parse(f[2], CultureInfo.InvariantCulture); break;
                case "P": p[((long)H(1) << 21) | (uint)H(2)] = H(3); break;
            }
        }
        return (d, c, p);
    }

    public static int CombiningClass(int cp) => Tables.Value.Ccc.GetValueOrDefault(cp);

    private static bool IsAscii(string s)
    {
        foreach (var ch in s) if (ch >= 0x80) return false;
        return true;
    }

    private static List<int> Nfkd(string s)
    {
        var (d, ccc, _) = Tables.Value;
        var cps = new List<int>(s.Length + 4);
        foreach (var r in s.EnumerateRunes())
        {
            int v = r.Value;
            if (v is >= 0xAC00 and <= 0xD7A3)
            {
                // Hangul syllables decompose algorithmically
                int si = v - 0xAC00;
                cps.Add(0x1100 + si / 588);
                cps.Add(0x1161 + si % 588 / 28);
                if (si % 28 != 0) cps.Add(0x11A7 + si % 28);
            }
            else if (d.TryGetValue(v, out var m)) cps.AddRange(m);
            else cps.Add(v);
        }
        // canonical ordering: stable sort of each run of non-starters by combining class
        for (int i = 1; i < cps.Count; i++)
        {
            int k = ccc.GetValueOrDefault(cps[i]);
            if (k == 0) continue;
            int j = i;
            while (j > 0 && ccc.GetValueOrDefault(cps[j - 1]) > k) { (cps[j - 1], cps[j]) = (cps[j], cps[j - 1]); j--; }
        }
        return cps;
    }

    private static string FromCodePoints(List<int> cps)
    {
        var sb = new StringBuilder(cps.Count);
        foreach (var v in cps) sb.Append(char.ConvertFromUtf32(v));
        return sb.ToString();
    }

    public static string NormalizeNfkd(string s) => IsAscii(s) ? s : FromCodePoints(Nfkd(s));

    public static string NormalizeNfkc(string s)
    {
        if (IsAscii(s)) return s;
        var (_, ccc, pairs) = Tables.Value;
        var cps = Nfkd(s);
        // canonical composition
        int starter = -1, last = 0;
        var outp = new List<int>(cps.Count);
        foreach (var v in cps)
        {
            int k = ccc.GetValueOrDefault(v);
            if (starter >= 0)
            {
                int sv = outp[starter];
                bool blocked = outp.Count - 1 > starter && (last == 0 || last >= k);
                if (!blocked)
                {
                    int comp = -1;
                    if (sv is >= 0x1100 and < 0x1113 && v is >= 0x1161 and < 0x1176)
                        comp = 0xAC00 + ((sv - 0x1100) * 21 + (v - 0x1161)) * 28;
                    else if (sv is >= 0xAC00 and <= 0xD7A3 && (sv - 0xAC00) % 28 == 0 && v is > 0x11A7 and < 0x11C3)
                        comp = sv + (v - 0x11A7);
                    else if (pairs.TryGetValue(((long)sv << 21) | (uint)v, out var c2)) comp = c2;
                    if (comp >= 0) { outp[starter] = comp; continue; }
                }
            }
            if (k == 0) { starter = outp.Count; last = 0; }
            else last = k;
            outp.Add(v);
        }
        return FromCodePoints(outp);
    }

    /// <summary>NFKD of the lower-cased string without its combining marks (accents folded: Dantès → dantes).</summary>
    public static string FoldAccents(string lower)
    {
        if (IsAscii(lower)) return lower;
        var cps = Nfkd(lower);
        cps.RemoveAll(c => CombiningClass(c) != 0);
        return FromCodePoints(cps);
    }
}
