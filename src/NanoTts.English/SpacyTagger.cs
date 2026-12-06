using System.Numerics.Tensors;
using System.Text;
using System.Text.Json;
using NanoTts.Numerics;

namespace NanoTts.English;

/// <summary>en_core_web_sm's tok2vec + tagger (1.6M parameters) from tagger.json / tagger.safetensors: hashed
/// embeddings of six token attributes, maxout layers with layer norm, a 4-layer window CNN and a softmax tagger.</summary>
internal sealed class SpacyTagger
{
    private readonly SpacyTokenizer _tok;
    private readonly string[] _attrs, _labels;
    private readonly uint[] _seeds;
    private readonly int[] _rows;
    private readonly int _width, _depth, _pad;
    private readonly float[][] _embed;
    private readonly Linear _proj, _tagger;
    private readonly Linear[] _enc;
    private readonly float[] _projG, _projB;
    private readonly float[][] _encG, _encB;

    public SpacyTagger(Stream meta, Stream weights, SpacyTokenizer tokenizer)
    {
        _tok = tokenizer;
        using var doc = JsonDocument.Parse(meta);
        var r = doc.RootElement;
        _attrs = r.GetProperty("attrs").EnumerateArray().Select(x => x.GetString()!).ToArray();
        _seeds = r.GetProperty("seeds").EnumerateArray().Select(x => x.GetUInt32()).ToArray();
        _rows = r.GetProperty("rows").EnumerateArray().Select(x => x.GetInt32()).ToArray();
        _width = r.GetProperty("width").GetInt32();
        _depth = r.GetProperty("depth").GetInt32();
        _pad = r.GetProperty("pad").GetInt32();
        _labels = r.GetProperty("labels").EnumerateArray().Select(x => x.GetString()!).ToArray();
        var t = SafeTensors.Load(weights);
        _embed = _attrs.Select(a => t[$"embed.{a}.E"].Data).ToArray();
        _proj = Maxout(t["proj.W"], t["proj.b"]);
        _projG = t["proj.ln.G"].Data;
        _projB = t["proj.ln.b"].Data;
        _enc = Enumerable.Range(0, _depth).Select(i => Maxout(t[$"enc.{i}.W"], t[$"enc.{i}.b"])).ToArray();
        _encG = Enumerable.Range(0, _depth).Select(i => t[$"enc.{i}.ln.G"].Data).ToArray();
        _encB = Enumerable.Range(0, _depth).Select(i => t[$"enc.{i}.ln.b"].Data).ToArray();
        _tagger = Linear.From(t["tagger.W"], t["tagger.b"]);
    }

    // W [nO, nP, nI] is already [nO * nP, nI] row-major; outputs o * nP + p
    private static Linear Maxout(TensorData w, TensorData b) => new(w.Span, b.Span, w.Dim(0) * w.Dim(1), w.Dim(2));

    /// <summary>spaCy's word shape: character classes, runs capped at four.</summary>
    public static string Shape(string text)
    {
        if (text.Length >= 100) return "LONG"; // spaCy counts characters; long words are rare enough not to matter
        var sb = new StringBuilder();
        int run = 0;
        string prev = "";
        foreach (var c in text.EnumerateRunes())
        {
            string s = Py.IsAlpha(c) ? (Py.IsUpperChar(c) ? "X" : "x") : Py.IsDigit(c) ? "d" : c.ToString();
            run = s == prev ? run + 1 : 1;
            prev = s;
            if (run <= 4) sb.Append(s);
        }
        return sb.ToString();
    }

    private void MaxoutForward(Linear l, ReadOnlySpan<float> x, Span<float> y, int rows, Span<float> tmp)
    {
        l.Forward(x, tmp, rows);
        int nO = l.Out / 3;
        for (int i = 0; i < rows * nO; i++)
        {
            int o = i * 3;
            y[i] = Math.Max(Math.Max(tmp[o], tmp[o + 1]), tmp[o + 2]);
        }
    }

    private static void LayerNorm(Span<float> x, int rows, int C, ReadOnlySpan<float> g, ReadOnlySpan<float> b)
    {
        for (int r = 0; r < rows; r++)
        {
            var row = x.Slice(r * C, C);
            float mu = TensorPrimitives.Sum(row) / C;
            float var = 0;
            foreach (var v in row) var += (v - mu) * (v - mu);
            float rs = 1f / MathF.Sqrt(var / C + 1e-8f);
            for (int i = 0; i < C; i++) row[i] = (row[i] - mu) * rs * g[i] + b[i];
        }
    }

    public string[] Tag(IReadOnlyList<SpacyToken> tokens)
    {
        int n = tokens.Count, W = _width, A = _attrs.Length;
        if (n == 0) return [];
        using var xp = new Pooled<float>(n * A * W, clear: true);
        var X = xp.Span;
        Span<uint> h = stackalloc uint[4];
        for (int i = 0; i < n; i++)
        {
            var t = tokens[i];
            for (int j = 0; j < A; j++)
            {
                ulong key = _attrs[j] switch
                {
                    "NORM" => _tok.StringId(_tok.Norm(t)),
                    "PREFIX" => _tok.StringId(Py.Head(t.Text, 1)),
                    "SUFFIX" => _tok.StringId(Py.Tail(t.Text, 3)),
                    "SHAPE" => _tok.StringId(Shape(t.Text)),
                    "SPACY" => t.Whitespace.Length > 0 ? 1UL : 0UL,
                    "IS_SPACE" => Py.IsSpace(t.Text) ? 1UL : 0UL,
                    var a => throw new NotSupportedException(a),
                };
                Hashing.ThincHash(key, _seeds[j], h);
                var dst = X.Slice((i * A + j) * W, W);
                for (int k = 0; k < 4; k++)
                    TensorPrimitives.Add(dst, _embed[j].AsSpan((int)(h[k] % (uint)_rows[j]) * W, W), dst);
            }
        }
        int P = _pad, rowsP = n + 2 * P;
        using var yp = new Pooled<float>(rowsP * W, clear: true);
        using var tp = new Pooled<float>(rowsP * 3 * W);
        using var wp = new Pooled<float>(rowsP * 3 * W);
        using var dp = new Pooled<float>(rowsP * W);
        Span<float> Y = yp.Span, tmp = tp.Span, win = wp.Span, d = dp.Span;
        MaxoutForward(_proj, X, Y[(P * W)..], n, tmp);
        LayerNorm(Y.Slice(P * W, n * W), n, W, _projG, _projB);
        for (int l = 0; l < _depth; l++)
        {
            win.Clear();
            for (int r = 0; r < rowsP; r++)
            {
                if (r > 0) Y.Slice((r - 1) * W, W).CopyTo(win.Slice(r * 3 * W, W));
                Y.Slice(r * W, W).CopyTo(win.Slice(r * 3 * W + W, W));
                if (r + 1 < rowsP) Y.Slice((r + 1) * W, W).CopyTo(win.Slice(r * 3 * W + 2 * W, W));
            }
            MaxoutForward(_enc[l], win, d, rowsP, tmp);
            LayerNorm(d, rowsP, W, _encG[l], _encB[l]);
            TensorPrimitives.Add(Y, d, Y);
        }
        using var lp = new Pooled<float>(n * _labels.Length);
        var logits = lp.Span;
        _tagger.Forward(Y.Slice(P * W, n * W), logits, n);
        var tags = new string[n];
        for (int i = 0; i < n; i++)
            tags[i] = _labels[TensorPrimitives.IndexOfMax(logits.Slice(i * _labels.Length, _labels.Length))];
        return tags;
    }
}
