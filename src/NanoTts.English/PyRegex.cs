using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace NanoTts.English;

/// <summary>
/// Converts Python `re` patterns (as spaCy exports them) to .NET: \UXXXXXXXX escapes and character classes holding code
/// points above U+FFFF become UTF-16 surrogate-pair alternations, and the (?u) flag (the default in Python 3) is dropped.
/// </summary>
internal static class PyRegex
{
    public static Regex Compile(string pattern, RegexOptions options = RegexOptions.None) =>
        new(Convert(pattern), options | RegexOptions.CultureInvariant);

    public static string Convert(string p)
    {
        var sb = new StringBuilder(p.Length + 64);
        int i = 0;
        if (p.StartsWith("(?u)", StringComparison.Ordinal)) i = 4;
        while (i < p.Length)
        {
            char c = p[i];
            if (c == '\\')
            {
                if (i + 1 < p.Length && p[i + 1] == 'U')
                {
                    int cp = int.Parse(p.AsSpan(i + 2, 8), NumberStyles.HexNumber, CultureInfo.InvariantCulture);
                    sb.Append(Literal(cp));
                    i += 10;
                }
                else { sb.Append(p, i, Math.Min(2, p.Length - i)); i += 2; }
            }
            else if (c == '[') i = Class(p, i, sb);
            else { sb.Append(c); i++; }
        }
        return sb.ToString();
    }

    private static string Literal(int cp) =>
        cp <= 0xFFFF ? $"\\u{cp:X4}" : string.Concat(char.ConvertFromUtf32(cp).Select(ch => $"\\u{(int)ch:X4}"));

    /// <summary>Parses a character class starting at p[start] == '[' and appends its .NET form.</summary>
    private static int Class(string p, int start, StringBuilder sb)
    {
        int i = start + 1;
        bool negated = i < p.Length && p[i] == '^';
        if (negated) i++;
        // items: (lo, hi) code point ranges, or raw escapes (\d, \w, ...) kept as text
        var bmp = new StringBuilder();
        var astral = new List<(int Lo, int Hi)>();
        bool first = true;
        while (i < p.Length && (p[i] != ']' || first))
        {
            first = false;
            int lo = ReadAtom(p, ref i, bmp, out bool isClassEscape);
            if (isClassEscape) continue;
            int hi = lo;
            if (i + 1 < p.Length && p[i] == '-' && p[i + 1] != ']')
            {
                i++;
                var dummy = new StringBuilder();
                hi = ReadAtom(p, ref i, dummy, out bool esc2);
                if (esc2) throw new NotSupportedException("class escape as range end");
            }
            if (hi < lo) throw new ArgumentException("bad range in pattern");
            if (lo <= 0xFFFF) bmp.Append(Escape(lo)).Append(hi > lo ? "-" + Escape(Math.Min(hi, 0xFFFF)) : "");
            if (hi > 0xFFFF) astral.Add((Math.Max(lo, 0x10000), hi));
        }
        i++; // ']'
        if (astral.Count == 0)
        {
            sb.Append('[').Append(negated ? "^" : "").Append(bmp).Append(']');
            return i;
        }
        if (negated) throw new NotSupportedException("negated class with astral code points");
        sb.Append("(?:");
        if (bmp.Length > 0) sb.Append('[').Append(bmp).Append("]|");
        sb.Append(string.Join("|", astral.Select(r => AstralRange(r.Lo, r.Hi))));
        sb.Append(')');
        return i;
    }

    private static string Escape(int cp) => $"\\u{cp:X4}";

    private static int ReadAtom(string p, ref int i, StringBuilder bmp, out bool classEscape)
    {
        classEscape = false;
        char c = p[i];
        if (c != '\\')
        {
            if (char.IsHighSurrogate(c) && i + 1 < p.Length && char.IsLowSurrogate(p[i + 1]))
            {
                int v = char.ConvertToUtf32(c, p[i + 1]);
                i += 2;
                return v;
            }
            i++;
            return c;
        }
        char e = p[i + 1];
        switch (e)
        {
            case 'U': { int v = int.Parse(p.AsSpan(i + 2, 8), NumberStyles.HexNumber, CultureInfo.InvariantCulture); i += 10; return v; }
            case 'u': { int v = int.Parse(p.AsSpan(i + 2, 4), NumberStyles.HexNumber, CultureInfo.InvariantCulture); i += 6; return v; }
            case 'x': { int v = int.Parse(p.AsSpan(i + 2, 2), NumberStyles.HexNumber, CultureInfo.InvariantCulture); i += 4; return v; }
            case 'n': i += 2; return '\n';
            case 't': i += 2; return '\t';
            case 'r': i += 2; return '\r';
            case 'f': i += 2; return '\f';
            case 'v': i += 2; return '\v';
            case 'd' or 'D' or 'w' or 'W' or 's' or 'S':
                bmp.Append('\\').Append(e);
                i += 2;
                classEscape = true;
                return -1;
            default:
                i += 2;
                return e; // an escaped literal such as \- \] \\ \.
        }
    }

    private static string AstralRange(int lo, int hi)
    {
        string s = char.ConvertFromUtf32(lo), e = char.ConvertFromUtf32(hi);
        int h1 = s[0], l1 = s[1], h2 = e[0], l2 = e[1];
        if (h1 == h2) return $"\\u{h1:X4}[\\u{l1:X4}-\\u{l2:X4}]";
        var parts = new List<string> { $"\\u{h1:X4}[\\u{l1:X4}-\\uDFFF]" };
        if (h2 - h1 > 1) parts.Add($"[\\u{h1 + 1:X4}-\\u{h2 - 1:X4}][\\uDC00-\\uDFFF]");
        parts.Add($"\\u{h2:X4}[\\uDC00-\\u{l2:X4}]");
        return string.Join("|", parts);
    }
}
