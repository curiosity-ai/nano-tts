using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace NanoTts.Numerics;

/// <summary>
/// y = x Wᵀ + b for row-major x [rows, In] and y [rows, Out]: nn.Linear, and nn.Conv1d with a kernel of 1.
/// The weights are packed once into column panels of <see cref="NR"/> outputs, each laid out [In][NR], so the
/// micro-kernel streams one panel with aligned vector loads while it holds a 4 x NR block of y in registers.
/// </summary>
internal sealed unsafe class Linear
{
    /// <summary>Panel width: two vectors of the widest accelerated size.</summary>
    internal static readonly int NR = Vector512.IsHardwareAccelerated ? 32 : Vector256.IsHardwareAccelerated ? 16 : 8;

    private readonly float[] _packed;   // [panels][In][NR]
    private readonly float[] _bias;     // [panels * NR], zero padded

    public int In { get; }
    public int Out { get; }

    /// <param name="weight">[Out, In] (or [Out, In, 1]) row-major, as PyTorch stores it.</param>
    /// <param name="bias">[Out] or null.</param>
    /// <param name="columnOffset">Use only input columns [columnOffset, columnOffset + inCount) of the weight.</param>
    public Linear(ReadOnlySpan<float> weight, ReadOnlySpan<float> bias, int outCount, int inCount, int weightStride = -1, int columnOffset = 0)
    {
        if (weightStride < 0) weightStride = inCount;
        In = inCount;
        Out = outCount;
        int panels = (outCount + NR - 1) / NR;
        _packed = GC.AllocateArray<float>(panels * inCount * NR, pinned: true);
        _bias = new float[panels * NR];
        for (int o = 0; o < outCount; o++)
        {
            int p = o / NR, j = o % NR;
            var row = weight.Slice(o * weightStride + columnOffset, inCount);
            for (int k = 0; k < inCount; k++)
                _packed[(p * inCount + k) * NR + j] = row[k];
            if (!bias.IsEmpty) _bias[o] = bias[o];
        }
    }

    public static Linear From(TensorData w, TensorData? b) => new(w.Span, b is null ? default : b.Span, w.Shape[0], w.Length / w.Shape[0]);

    /// <summary>y[rows, Out] = x[rows, In] Wᵀ + b. x rows have stride <paramref name="xStride"/> (default In).</summary>
    public void Forward(ReadOnlySpan<float> x, Span<float> y, int rows, int xStride = -1, int yStride = -1)
    {
        if (xStride < 0) xStride = In;
        if (yStride < 0) yStride = Out;
        if (rows == 0) return;
        if (x.Length < (rows - 1) * xStride + In || y.Length < (rows - 1) * yStride + Out)
            throw new ArgumentException("buffer too small");
        fixed (float* px = x)
        fixed (float* py = y)
        fixed (float* pw = _packed)
        fixed (float* pb = _bias)
        {
            if (Vector512.IsHardwareAccelerated) Kernel512(px, py, pw, pb, rows, xStride, yStride);
            else if (Vector256.IsHardwareAccelerated) Kernel256(px, py, pw, pb, rows, xStride, yStride);
            else KernelScalar(px, py, pw, pb, rows, xStride, yStride);
        }
    }

    private void Kernel512(float* x, float* y, float* w, float* bias, int rows, int xs, int ys)
    {
        const int V = 16;
        int K = In, panels = (Out + NR - 1) / NR;
        float* tmp = stackalloc float[4 * 2 * V];
        for (int p = 0; p < panels; p++)
        {
            float* wp = w + (long)p * K * NR;
            var b0 = Vector512.Load(bias + p * NR);
            var b1 = Vector512.Load(bias + p * NR + V);
            int cols = Math.Min(NR, Out - p * NR);
            int r = 0;
            for (; r + 4 <= rows; r += 4)
            {
                float* x0 = x + (long)r * xs, x1 = x0 + xs, x2 = x1 + xs, x3 = x2 + xs;
                Vector512<float> c00 = b0, c01 = b1, c10 = b0, c11 = b1, c20 = b0, c21 = b1, c30 = b0, c31 = b1;
                float* wk = wp;
                for (int k = 0; k < K; k++, wk += 2 * V)
                {
                    var w0 = Vector512.Load(wk);
                    var w1 = Vector512.Load(wk + V);
                    var a = Vector512.Create(x0[k]);
                    c00 = Vector512.FusedMultiplyAdd(a, w0, c00); c01 = Vector512.FusedMultiplyAdd(a, w1, c01);
                    a = Vector512.Create(x1[k]);
                    c10 = Vector512.FusedMultiplyAdd(a, w0, c10); c11 = Vector512.FusedMultiplyAdd(a, w1, c11);
                    a = Vector512.Create(x2[k]);
                    c20 = Vector512.FusedMultiplyAdd(a, w0, c20); c21 = Vector512.FusedMultiplyAdd(a, w1, c21);
                    a = Vector512.Create(x3[k]);
                    c30 = Vector512.FusedMultiplyAdd(a, w0, c30); c31 = Vector512.FusedMultiplyAdd(a, w1, c31);
                }
                float* y0 = y + (long)r * ys + p * NR;
                if (cols == NR)
                {
                    c00.Store(y0); c01.Store(y0 + V); y0 += ys;
                    c10.Store(y0); c11.Store(y0 + V); y0 += ys;
                    c20.Store(y0); c21.Store(y0 + V); y0 += ys;
                    c30.Store(y0); c31.Store(y0 + V);
                }
                else
                {
                    c00.Store(tmp); c01.Store(tmp + V); c10.Store(tmp + 2 * V); c11.Store(tmp + 3 * V);
                    c20.Store(tmp + 4 * V); c21.Store(tmp + 5 * V); c30.Store(tmp + 6 * V); c31.Store(tmp + 7 * V);
                    for (int i = 0; i < 4; i++)
                        new ReadOnlySpan<float>(tmp + i * NR, cols).CopyTo(new Span<float>(y0 + (long)i * ys, cols));
                }
            }
            for (; r < rows; r++)
            {
                float* x0 = x + (long)r * xs;
                Vector512<float> c00 = b0, c01 = b1;
                float* wk = wp;
                for (int k = 0; k < K; k++, wk += 2 * V)
                {
                    var a = Vector512.Create(x0[k]);
                    c00 = Vector512.FusedMultiplyAdd(a, Vector512.Load(wk), c00);
                    c01 = Vector512.FusedMultiplyAdd(a, Vector512.Load(wk + V), c01);
                }
                float* y0 = y + (long)r * ys + p * NR;
                c00.Store(tmp); c01.Store(tmp + V);
                new ReadOnlySpan<float>(tmp, cols).CopyTo(new Span<float>(y0, cols));
            }
        }
    }

    private void Kernel256(float* x, float* y, float* w, float* bias, int rows, int xs, int ys)
    {
        const int V = 8;
        int K = In, panels = (Out + NR - 1) / NR;
        float* tmp = stackalloc float[4 * 2 * V];
        for (int p = 0; p < panels; p++)
        {
            float* wp = w + (long)p * K * NR;
            var b0 = Vector256.Load(bias + p * NR);
            var b1 = Vector256.Load(bias + p * NR + V);
            int cols = Math.Min(NR, Out - p * NR);
            int r = 0;
            for (; r + 4 <= rows; r += 4)
            {
                float* x0 = x + (long)r * xs, x1 = x0 + xs, x2 = x1 + xs, x3 = x2 + xs;
                Vector256<float> c00 = b0, c01 = b1, c10 = b0, c11 = b1, c20 = b0, c21 = b1, c30 = b0, c31 = b1;
                float* wk = wp;
                for (int k = 0; k < K; k++, wk += 2 * V)
                {
                    var w0 = Vector256.Load(wk);
                    var w1 = Vector256.Load(wk + V);
                    var a = Vector256.Create(x0[k]);
                    c00 = Vector256.FusedMultiplyAdd(a, w0, c00); c01 = Vector256.FusedMultiplyAdd(a, w1, c01);
                    a = Vector256.Create(x1[k]);
                    c10 = Vector256.FusedMultiplyAdd(a, w0, c10); c11 = Vector256.FusedMultiplyAdd(a, w1, c11);
                    a = Vector256.Create(x2[k]);
                    c20 = Vector256.FusedMultiplyAdd(a, w0, c20); c21 = Vector256.FusedMultiplyAdd(a, w1, c21);
                    a = Vector256.Create(x3[k]);
                    c30 = Vector256.FusedMultiplyAdd(a, w0, c30); c31 = Vector256.FusedMultiplyAdd(a, w1, c31);
                }
                float* y0 = y + (long)r * ys + p * NR;
                if (cols == NR)
                {
                    c00.Store(y0); c01.Store(y0 + V); y0 += ys;
                    c10.Store(y0); c11.Store(y0 + V); y0 += ys;
                    c20.Store(y0); c21.Store(y0 + V); y0 += ys;
                    c30.Store(y0); c31.Store(y0 + V);
                }
                else
                {
                    c00.Store(tmp); c01.Store(tmp + V); c10.Store(tmp + 2 * V); c11.Store(tmp + 3 * V);
                    c20.Store(tmp + 4 * V); c21.Store(tmp + 5 * V); c30.Store(tmp + 6 * V); c31.Store(tmp + 7 * V);
                    for (int i = 0; i < 4; i++)
                        new ReadOnlySpan<float>(tmp + i * NR, cols).CopyTo(new Span<float>(y0 + (long)i * ys, cols));
                }
            }
            for (; r < rows; r++)
            {
                float* x0 = x + (long)r * xs;
                Vector256<float> c00 = b0, c01 = b1;
                float* wk = wp;
                for (int k = 0; k < K; k++, wk += 2 * V)
                {
                    var a = Vector256.Create(x0[k]);
                    c00 = Vector256.FusedMultiplyAdd(a, Vector256.Load(wk), c00);
                    c01 = Vector256.FusedMultiplyAdd(a, Vector256.Load(wk + V), c01);
                }
                float* y0 = y + (long)r * ys + p * NR;
                c00.Store(tmp); c01.Store(tmp + V);
                new ReadOnlySpan<float>(tmp, cols).CopyTo(new Span<float>(y0, cols));
            }
        }
    }

    private void KernelScalar(float* x, float* y, float* w, float* bias, int rows, int xs, int ys)
    {
        int K = In, panels = (Out + NR - 1) / NR;
        float* acc = stackalloc float[NR];
        for (int p = 0; p < panels; p++)
        {
            float* wp = w + (long)p * K * NR;
            int cols = Math.Min(NR, Out - p * NR);
            for (int r = 0; r < rows; r++)
            {
                float* x0 = x + (long)r * xs;
                for (int j = 0; j < NR; j++) acc[j] = bias[p * NR + j];
                for (int k = 0; k < K; k++)
                {
                    float a = x0[k];
                    float* wk = wp + k * NR;
                    for (int j = 0; j < NR; j++) acc[j] = MathF.FusedMultiplyAdd(a, wk[j], acc[j]);
                }
                for (int j = 0; j < cols; j++) y[(long)r * ys + p * NR + j] = acc[j];
            }
        }
    }
}
