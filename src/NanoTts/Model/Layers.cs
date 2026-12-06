using System.Numerics.Tensors;
using NanoTts.Numerics;

namespace NanoTts.Model;

/// <summary>How a block normalises: LayerNorm over channels (AdaLN, the text side's Norm) or statistics over the whole
/// utterance per channel (AdaIN).</summary>
internal enum NormKind { Layer, Instance }

/// <summary>
/// A norm whose gain and shift depend on the voice. Its modulation (scale = 1 + g, shift = b) is computed once per
/// utterance by <see cref="Prepare"/> into a caller-owned span of 2C floats, so the per-frame work is one fused pass.
/// </summary>
internal sealed class ModulatedNorm
{
    private readonly Linear? _fc;        // AdaLN / AdaIN: Linear(style, 2C) -> (g, b)
    private readonly float[]? _a, _b;    // text-side Norm: 1 + a g, b_param + b with (g, b) shared by every site

    public NormKind Kind { get; }
    public int C { get; }

    public ModulatedNorm(Linear fc, int dim, NormKind kind)
    {
        _fc = fc;
        C = dim;
        Kind = kind;
    }

    public ModulatedNorm(float[] a, float[] b)
    {
        _a = a;
        _b = b;
        C = a.Length;
        Kind = NormKind.Layer;
    }

    /// <param name="style">The voice half for AdaLN/AdaIN; for the text side's Norm the shared (g, b) of 2C.</param>
    /// <param name="dest">2C floats: scale then shift.</param>
    public void Prepare(ReadOnlySpan<float> style, Span<float> dest)
    {
        var scale = dest[..C];
        var shift = dest.Slice(C, C);
        if (_fc is not null)
        {
            _fc.Forward(style, dest, 1);
            TensorPrimitives.Add(scale, 1f, scale);
        }
        else
        {
            // 1 + a g, b_param + b
            TensorPrimitives.FusedMultiplyAdd(_a, style[..C], 1f, scale);
            TensorPrimitives.Add(_b, style.Slice(C, C), shift);
        }
    }

    public void Apply(ReadOnlySpan<float> x, Span<float> y, int rows, ReadOnlySpan<float> prepared)
    {
        if (Kind == NormKind.Layer) Ops.LayerNormRows(x, y, rows, C, prepared[..C], prepared.Slice(C, C));
        else Ops.InstanceNormColumns(x, y, rows, C, prepared[..C], prepared.Slice(C, C));
    }
}

/// <summary>
/// The ConvNeXt block of every part of the model: depthwise convolution over time, a voice-modulated norm, an inverted
/// bottleneck with GELU, and a residual with a learned per-channel scale. x is [rows, C] and is updated in place.
/// </summary>
internal sealed class ConvBlock
{
    private readonly float[] _dw;     // [k][C]
    private readonly float[] _dwBias;
    private readonly float[] _scale;
    private readonly Linear _up, _down;

    public ModulatedNorm Norm { get; }
    public int C { get; }
    public int Kernel { get; }
    public int Hidden => _up.Out;

    public ConvBlock(Weights w, string prefix, int dim, int kernel, ModulatedNorm norm)
    {
        C = dim;
        Kernel = kernel;
        _dw = Ops.KernelToKC(w[prefix + "dw.weight"].Span, dim, kernel);
        _dwBias = w[prefix + "dw.bias"].Data;
        _scale = w[prefix + "scale"].Data;
        _up = w.Linear(prefix + "up");
        _down = w.Linear(prefix + "down");
        Norm = norm;
    }

    public void Forward(Span<float> x, int rows, ReadOnlySpan<float> normParams)
    {
        using var h = new Pooled<float>(rows * C);
        using var u = new Pooled<float>(rows * Hidden);
        Ops.DepthwiseConvRows(x, h.Span, rows, C, _dw, _dwBias, Kernel);
        Norm.Apply(h.Span, h.Span, rows, normParams);
        _up.Forward(h.Span, u.Span, rows);
        Ops.Gelu(u.Span);
        _down.Forward(u.Span, h.Span, rows);
        Ops.AddScaledRows(x, h.Span, rows, C, _scale);
    }
}

/// <summary>The text side's attention block (4 heads, pre-norm, feed-forward), shared by all its repeats; a learned
/// step embedding says which repeat it is.</summary>
internal sealed class AttentionBlock
{
    private const int Heads = 4;
    private readonly Linear _qkv, _out, _ff0, _ff2;
    private readonly float[] _step;

    public ModulatedNorm N1 { get; }
    public ModulatedNorm N2 { get; }
    public int Dim { get; }

    public AttentionBlock(Weights w, string p, int dim)
    {
        Dim = dim;
        N1 = new ModulatedNorm(w[p + "n1.a"].Data, w[p + "n1.b"].Data);
        N2 = new ModulatedNorm(w[p + "n2.a"].Data, w[p + "n2.b"].Data);
        _qkv = w.Linear(p + "qkv");
        _out = w.Linear(p + "out");
        _ff0 = w.Linear(p + "ff.0");
        _ff2 = w.Linear(p + "ff.2");
        _step = w[p + "step.weight"].Data;
    }

    /// <summary>x [n, dim] in place. n1, n2: the prepared modulation of the two norms.</summary>
    public void Forward(Span<float> x, int n, int step, ReadOnlySpan<float> n1, ReadOnlySpan<float> n2)
    {
        int d = Dim, hd = d / Heads;
        var stepRow = _step.AsSpan(step * d, d);
        for (int i = 0; i < n; i++) TensorPrimitives.Add(x.Slice(i * d, d), stepRow, x.Slice(i * d, d));

        using var h = new Pooled<float>(n * d);
        using var qkv = new Pooled<float>(n * 3 * d);
        using var att = new Pooled<float>(n * d);
        using var scores = new Pooled<float>(n);
        N1.Apply(x, h.Span, n, n1);
        _qkv.Forward(h.Span, qkv.Span, n);
        var q = qkv.Span;
        float scale = 1f / MathF.Sqrt(hd);
        // per head, keys and values transposed to [hd, n]: a score row is hd vector updates of length n and an output
        // row hd dot products of length n, instead of n² short dot products
        using var kt = new Pooled<float>(hd * n);
        using var vt = new Pooled<float>(hd * n);
        var s = scores.Span[..n];
        for (int head = 0; head < Heads; head++)
        {
            int qo = head * hd, ko = d + head * hd, vo = 2 * d + head * hd;
            for (int j = 0; j < n; j++)
            {
                var kj = q.Slice(j * 3 * d + ko, hd);
                var vj = q.Slice(j * 3 * d + vo, hd);
                for (int c = 0; c < hd; c++) { kt[c * n + j] = kj[c]; vt[c * n + j] = vj[c]; }
            }
            for (int i = 0; i < n; i++)
            {
                var qi = q.Slice(i * 3 * d + qo, hd);
                s.Clear();
                for (int c = 0; c < hd; c++) TensorPrimitives.MultiplyAdd(kt.Span.Slice(c * n, n), qi[c], s, s);
                TensorPrimitives.Multiply(s, scale, s);
                TensorPrimitives.SoftMax(s, s);
                var o = att.Span.Slice(i * d + head * hd, hd);
                for (int c = 0; c < hd; c++) o[c] = TensorPrimitives.Dot(vt.Span.Slice(c * n, n), s);
            }
        }
        _out.Forward(att.Span, h.Span, n);
        TensorPrimitives.Add(x[..(n * d)], h.Span, x[..(n * d)]);

        using var f = new Pooled<float>(n * _ff0.Out);
        N2.Apply(x, h.Span, n, n2);
        _ff0.Forward(h.Span, f.Span, n);
        Ops.Gelu(f.Span);
        _ff2.Forward(f.Span, h.Span, n);
        TensorPrimitives.Add(x[..(n * d)], h.Span, x[..(n * d)]);
    }
}

/// <summary>The model's tensors by name, with helpers that build the layers.</summary>
internal sealed class Weights(Dictionary<string, TensorData> tensors)
{
    public TensorData this[string name] => tensors.TryGetValue(name, out var t) ? t : throw new KeyNotFoundException($"Missing weight '{name}'.");
    public bool Contains(string name) => tensors.ContainsKey(name);
    public Linear Linear(string prefix) => Numerics.Linear.From(this[prefix + ".weight"], tensors.GetValueOrDefault(prefix + ".bias"));
}
