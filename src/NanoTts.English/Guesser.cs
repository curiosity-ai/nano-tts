using System.Numerics.Tensors;
using System.Text;
using NanoTts.Numerics;

namespace NanoTts.English;

/// <summary>g2p_en: a GRU encoder over letters and a GRU decoder over ARPAbet, greedy, at most 20 phonemes; the
/// result written as misaki writes American English.</summary>
internal sealed class Guesser
{
    private const int H = 256;
    private static readonly string[] Arpabet =
    [
        "<pad>", "<unk>", "<s>", "</s>", "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2", "AO0", "AO1",
        "AO2", "AW0", "AW1", "AW2", "AY0", "AY1", "AY2", "B", "CH", "D", "DH", "EH0", "EH1", "EH2", "ER0", "ER1", "ER2",
        "EY0", "EY1", "EY2", "F", "G", "HH", "IH0", "IH1", "IH2", "IY0", "IY1", "IY2", "JH", "K", "L", "M", "N", "NG",
        "OW0", "OW1", "OW2", "OY0", "OY1", "OY2", "P", "R", "S", "SH", "T", "TH", "UH0", "UH1", "UH2", "UW", "UW0",
        "UW1", "UW2", "V", "W", "Y", "Z", "ZH",
    ];
    private static readonly Dictionary<string, string> VowelIpa = new()
    {
        ["AA"] = "ɑ", ["AE"] = "æ", ["AO"] = "ɔ", ["AW"] = "W", ["AY"] = "I", ["EH"] = "ɛ", ["EY"] = "A", ["IH"] = "ɪ", ["IY"] = "i",
        ["OW"] = "O", ["OY"] = "Y", ["UH"] = "ʊ",
    };
    private static readonly Dictionary<string, string> ConsIpa = new()
    {
        ["B"] = "b", ["CH"] = "ʧ", ["D"] = "d", ["DH"] = "ð", ["F"] = "f", ["G"] = "ɡ", ["HH"] = "h", ["JH"] = "ʤ", ["K"] = "k",
        ["L"] = "l", ["M"] = "m", ["N"] = "n", ["NG"] = "ŋ", ["P"] = "p", ["R"] = "ɹ", ["S"] = "s", ["SH"] = "ʃ", ["T"] = "t",
        ["TH"] = "θ", ["V"] = "v", ["W"] = "w", ["Y"] = "j", ["Z"] = "z", ["ZH"] = "ʒ",
    };

    private readonly float[] _encEmb, _decEmb;
    private readonly Linear _encIh, _encHh, _decIh, _decHh, _fc;

    public Guesser(Stream safetensors)
    {
        var t = SafeTensors.Load(safetensors);
        _encEmb = t["enc_emb"].Data;
        _decEmb = t["dec_emb"].Data;
        _encIh = Linear.From(t["enc_w_ih"], t["enc_b_ih"]);
        _encHh = Linear.From(t["enc_w_hh"], t["enc_b_hh"]);
        _decIh = Linear.From(t["dec_w_ih"], t["dec_b_ih"]);
        _decHh = Linear.From(t["dec_w_hh"], t["dec_b_hh"]);
        _fc = Linear.From(t["fc_w"], t["fc_b"]);
    }

    private static void Gru(Linear ih, Linear hh, ReadOnlySpan<float> x, Span<float> h, Span<float> gi, Span<float> gh)
    {
        ih.Forward(x, gi, 1);
        hh.Forward(h, gh, 1);
        for (int i = 0; i < H; i++)
        {
            float r = 1f / (1f + MathF.Exp(-(gi[i] + gh[i])));
            float z = 1f / (1f + MathF.Exp(-(gi[H + i] + gh[H + i])));
            float n = MathF.Tanh(gi[2 * H + i] + r * gh[2 * H + i]);
            h[i] = (1 - z) * n + z * h[i];
        }
    }

    public List<string> ArpabetOf(string word)
    {
        Span<float> h = stackalloc float[H];
        Span<float> gi = stackalloc float[3 * H];
        Span<float> gh = stackalloc float[3 * H];
        h.Clear();
        foreach (char c in word)
            Gru(_encIh, _encHh, _encEmb.AsSpan((c is >= 'a' and <= 'z' ? c - 94 : 1) * H, H), h, gi, gh);
        Gru(_encIh, _encHh, _encEmb.AsSpan(2 * H, H), h, gi, gh);
        var outp = new List<string>();
        int last = 2;
        Span<float> logits = stackalloc float[Arpabet.Length];
        for (int step = 0; step < 20; step++)
        {
            Gru(_decIh, _decHh, _decEmb.AsSpan(last * H, H), h, gi, gh);
            _fc.Forward(h, logits, 1);
            int best = TensorPrimitives.IndexOfMax(logits);
            if (best == 3) break;
            if (best > 3) outp.Add(Arpabet[best]);
            last = best;
        }
        return outp;
    }

    /// <summary>misaki's American phonemes for a word of letters (accents folded: Dantès → dantes), else null.</summary>
    public string? Guess(string word)
    {
        var w = Py.FoldAccents(Py.Lower(word));
        if (w.Length == 0 || w.Any(c => c is < 'a' or > 'z')) return null;
        var a = ArpabetOf(w);
        return a.Count > 0 ? ToMisaki(a, w) : null;
    }

    private static char? Stress(string? p) => p is { Length: > 0 } && char.IsAsciiDigit(p[^1]) ? p[^1] : null;
    private static bool IsVowel(string? p) => p is not null && (Stress(p) is not null || p == "UW");

    /// <summary>ARPAbet written as misaki writes American English (flap, glottal stop, -ed/-est, syllabic l and n).</summary>
    public static string ToMisaki(List<string> ps, string word)
    {
        string? At(int i) => i >= 0 && i < ps.Count ? ps[i] : null;
        var sb = new StringBuilder();
        int i = 0;
        string[] noSyl = ["L", "R", "Y", "W", "SH", "ZH", "CH", "JH"];
        string[] sib = ["S", "Z", "SH", "ZH", "CH", "JH"];
        while (i < ps.Count)
        {
            string p = ps[i];
            string? prev = At(i - 1), nxt = At(i + 1), after = At(i + 2);
            if (p == "T" && IsVowel(prev) && nxt == "AH0" && after == "N" && !IsVowel(At(i + 3)))
            {
                sb.Append("ʔn"); i += 3;
                continue;
            }
            if (IsVowel(p))
            {
                char? s = Stress(p);
                sb.Append(s == '1' ? "ˈ" : s == '2' ? "ˌ" : "");
                string b = p.TrimEnd('0', '1', '2');
                bool un = s is '0' or null;
                if (b == "AH")
                {
                    bool syl = prev is not null && (
                        (nxt == "L" && after is null && !IsVowel(prev) && !noSyl.Contains(prev))
                        || (nxt == "N" && prev is "T" or "D" or "S" or "Z" && !IsVowel(after)));
                    sb.Append(un ? (syl ? "ᵊ" : "ə") : "ʌ");
                }
                else if (b == "ER") sb.Append(un ? "əɹ" : "ɜɹ");
                else if (b == "IH" && un && ((nxt == "D" && after is null && prev is "T" or "D")
                                            || (nxt == "S" && after == "T" && i + 3 == ps.Count && word.EndsWith("est", StringComparison.Ordinal))
                                            || (nxt == "Z" && after is null && prev is not null && sib.Contains(prev))))
                    sb.Append('ᵻ');
                else sb.Append(VowelIpa.GetValueOrDefault(b, "u"));
            }
            else if (p == "T" && (IsVowel(prev) || prev == "R") && nxt is not null && Stress(nxt) == '0') sb.Append('ɾ');
            else sb.Append(ConsIpa.GetValueOrDefault(p, "ʒ"));
            i++;
        }
        return sb.ToString();
    }
}
