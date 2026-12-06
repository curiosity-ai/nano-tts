using NanoTts.Numerics;

namespace NanoTts.Model;

/// <summary>
/// Per-phoneme features laid on frames, F0 and energy → a 512-channel description of the sound at 80 frames/s:
/// a 1x1 input convolution, six ConvNeXt blocks with AdaIN, AdaLN and a linear head de-normalised by fixed statistics.
/// </summary>
internal sealed class Mapper
{
    private readonly int _dim, _featDim, _outDim;
    private readonly Linear _inpFeat, _head;
    private readonly float[] _inpPros;  // [dim, 3]
    private readonly ConvBlock[] _blocks;
    private readonly ModulatedNorm _norm;
    private readonly float[] _mean, _std;

    public Mapper(Weights w, ModelConfig.MapperConfig c)
    {
        _dim = c.Dim;
        _featDim = c.FeatDim;
        _outDim = c.OutDim;
        var inp = w["mapper.inp.weight"]; // [dim, feat + 3, 1]
        _inpFeat = new Linear(inp.Span, w["mapper.inp.bias"].Span, _dim, _featDim, _featDim + 3, 0);
        _inpPros = new float[_dim * 3];
        for (int o = 0; o < _dim; o++)
            for (int j = 0; j < 3; j++) _inpPros[o * 3 + j] = inp.Data[o * (_featDim + 3) + _featDim + j];
        _blocks = Enumerable.Range(0, c.Depth).Select(i => new ConvBlock(w, $"mapper.blocks.{i}.", _dim, c.Kernel,
            new ModulatedNorm(w.Linear($"mapper.blocks.{i}.norm.fc"), _dim, NormKind.Instance))).ToArray();
        _norm = new ModulatedNorm(w.Linear("mapper.norm.fc"), _dim, NormKind.Layer);
        _head = w.Linear("mapper.head");
        _mean = w["mapper.mean"].Data;
        _std = w["mapper.std"].Data;
    }

    public int OutDim => _outDim;

    /// <summary>The prosody inputs of mapper and renderer: log1p(max(F0, 0)) / 6, voiced, energy / 4.</summary>
    public static void ProsodyFeatures(float f0, float n, Span<float> dest)
    {
        dest[0] = MathF.Log(1f + Math.Max(f0, 0f)) / 6f;
        dest[1] = f0 > 10f ? 1f : 0f;
        dest[2] = n / 4f;
    }

    /// <param name="featRows">Feature rows [rows, feat_dim] (one per phoneme, or per 40/s frame).</param>
    /// <param name="frameToRow">For each 80/s frame, the row of featRows it shows (nearest-neighbour stretch).</param>
    /// <param name="output">[frames, out_dim].</param>
    public void Forward(ReadOnlySpan<float> featRows, int rows, ReadOnlySpan<int> frameToRow, ReadOnlySpan<float> f0, ReadOnlySpan<float> energy,
        ReadOnlySpan<float> style, Span<float> output, Tracer? trace = null)
    {
        int F = frameToRow.Length, d = _dim;
        using var proj = new Pooled<float>(rows * d);
        _inpFeat.Forward(featRows, proj.Span, rows);
        using var x = new Pooled<float>(F * d);
        Span<float> p = stackalloc float[3];
        for (int f = 0; f < F; f++)
        {
            var row = x.Span.Slice(f * d, d);
            proj.Span.Slice(frameToRow[f] * d, d).CopyTo(row);
            ProsodyFeatures(f0[f], energy[f], p);
            for (int o = 0; o < d; o++) row[o] += _inpPros[o * 3] * p[0] + _inpPros[o * 3 + 1] * p[1] + _inpPros[o * 3 + 2] * p[2];
        }
        trace?.Invoke("map.inp", x.Span);
        Span<float> np = stackalloc float[2 * d];
        for (int i = 0; i < _blocks.Length; i++)
        {
            _blocks[i].Norm.Prepare(style, np);
            _blocks[i].Forward(x.Span, F, np);
            trace?.Invoke($"map.block{i}", x.Span);
        }
        _norm.Prepare(style, np);
        _norm.Apply(x.Span, x.Span, F, np);
        _head.Forward(x.Span, output, F);
        for (int f = 0; f < F; f++)
        {
            var row = output.Slice(f * _outDim, _outDim);
            System.Numerics.Tensors.TensorPrimitives.FusedMultiplyAdd(row, _std, _mean, row);
        }
        trace?.Invoke("map.out_rows", output[..(F * _outDim)]);
    }
}
