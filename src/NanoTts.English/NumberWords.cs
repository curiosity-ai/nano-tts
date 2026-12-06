using System.Globalization;
using System.Numerics;

namespace NanoTts.English;

/// <summary>num2words' English (cardinal, ordinal, year, decimal) as misaki uses it.</summary>
internal static class NumberWords
{
    private static readonly string[] Ones =
    [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    ];
    private static readonly string[] Tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
    private static readonly string[] Scales = ["", "thousand", "million", "billion", "trillion", "quadrillion", "quintillion",
        "sextillion", "septillion", "octillion", "nonillion", "decillion"];

    private static string Under100(int v) => v < 20 ? Ones[v] : Tens[v / 10] + (v % 10 != 0 ? "-" + Ones[v % 10] : "");

    private static string Under1000(int v)
    {
        int h = v / 100, r = v % 100;
        if (h == 0) return Under100(r);
        return Ones[h] + " hundred" + (r != 0 ? " and " + Under100(r) : "");
    }

    public static string Cardinal(BigInteger n)
    {
        if (n < 0) return "minus " + Cardinal(-n);
        if (n == 0) return "zero";
        var groups = new List<(int G, int Scale)>();
        int scale = 0;
        while (n > 0)
        {
            int g = (int)(n % 1000);
            n /= 1000;
            if (g != 0) groups.Add((g, scale));
            scale++;
        }
        groups.Reverse();
        var parts = groups.Select(x => Under1000(x.G) + (x.Scale != 0 ? " " + (x.Scale < Scales.Length ? Scales[x.Scale] : "") : "")).ToList();
        if (parts.Count == 1) return parts[0];
        var (lg, ls) = groups[^1];
        return string.Join(", ", parts.Take(parts.Count - 1)) + (ls == 0 && lg < 100 ? " and " : ", ") + parts[^1];
    }

    public static string Ordinal(BigInteger n)
    {
        if (n.Sign < 0) throw new ArgumentOutOfRangeException(nameof(n), "Cannot treat negative num as ordinal."); // as num2words
        string c = Cardinal(n);
        int sp = c.LastIndexOf(' ');
        string head = sp >= 0 ? c[..sp] + " " : "", tail = sp >= 0 ? c[(sp + 1)..] : c;
        int hy = tail.LastIndexOf('-');
        string pre = hy >= 0 ? tail[..hy] + "-" : "", word = hy >= 0 ? tail[(hy + 1)..] : tail;
        string last = word switch
        {
            "one" => "first", "two" => "second", "three" => "third", "five" => "fifth", "eight" => "eighth",
            "nine" => "ninth", "twelve" => "twelfth",
            _ => word.EndsWith('y') ? word[..^1] + "ieth" : word + "th",
        };
        return head + pre + last;
    }

    public static string Year(BigInteger n)
    {
        var a = BigInteger.Abs(n);
        var high = a / 100;
        int low = (int)(a % 100);
        if (high == 0 || (high % 10 == 0 && low < 10) || high >= 100) return Cardinal(n);
        string tail = low == 0 ? "hundred" : low < 10 ? "oh-" + Cardinal(low) : Cardinal(low);
        return Cardinal(high) + " " + tail;
    }

    /// <summary>A decimal string read as num2words reads Python's repr of the float: '12.30' → 'twelve point three'.</summary>
    public static string Decimal(string s)
    {
        int dot = s.IndexOf('.');
        string whole = dot >= 0 ? s[..dot] : s, frac = dot >= 0 ? s[(dot + 1)..] : "";
        frac = frac.TrimEnd('0');
        bool neg = whole.StartsWith('-');
        var w = neg ? -ParseInt(whole[1..]) : ParseInt(whole);
        string head = Cardinal(w);
        return head + (frac.Length > 0 ? " point " + string.Join(" ", frac.Select(c => Ones[c - '0'])) : "");
    }

    private static BigInteger ParseInt(string s) => s.Length == 0 ? BigInteger.Zero : BigInteger.Parse(s, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture);

    /// <summary>Python's repr(float(s)) for a plain decimal string, then <see cref="Decimal(string)"/>.</summary>
    public static string FromFloat(string s)
    {
        double d = double.Parse(s, NumberStyles.Float, CultureInfo.InvariantCulture);
        string r = d.ToString("R", CultureInfo.InvariantCulture);
        if (r.Contains('E')) r = d.ToString("0.0###############", CultureInfo.InvariantCulture);
        if (!r.Contains('.')) r += ".0";
        return Decimal(r);
    }
}
