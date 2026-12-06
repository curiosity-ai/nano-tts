using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace NanoTts.Numerics;

/// <summary>The elementwise and normalisation kernels of the model, on row-major [rows, channels] data.</summary>
internal static unsafe class Ops
{
    /// <summary>y = (x - mean) / sqrt(var + eps) * scale + shift over each row (LayerNorm without its own affine,
    /// followed by the per-channel modulation of AdaLN / the text side's Norm). In place is allowed.</summary>
    public static void LayerNormRows(ReadOnlySpan<float> x, Span<float> y, int rows, int C, ReadOnlySpan<float> scale, ReadOnlySpan<float> shift, float eps = 1e-5f)
    {
        for (int r = 0; r < rows; r++)
        {
            var xr = x.Slice(r * C, C);
            var yr = y.Slice(r * C, C);
            float mean = TensorPrimitives.Sum(xr) / C;
            float var = 0;
            fixed (float* px = xr)
            {
                int i = 0;
                if (Vector256.IsHardwareAccelerated)
                {
                    var m = Vector256.Create(mean);
                    var acc = Vector256<float>.Zero;
                    for (; i + 8 <= C; i += 8)
                    {
                        var d = Vector256.Load(px + i) - m;
                        acc = Vector256.FusedMultiplyAdd(d, d, acc);
                    }
                    var = Vector256.Sum(acc);
                }
                for (; i < C; i++) { float d = px[i] - mean; var += d * d; }
            }
            float rstd = 1f / MathF.Sqrt(var / C + eps);
            fixed (float* px = xr)
            fixed (float* py = yr)
            fixed (float* ps = scale)
            fixed (float* pb = shift)
            {
                int i = 0;
                if (Vector256.IsHardwareAccelerated)
                {
                    var m = Vector256.Create(mean);
                    var rs = Vector256.Create(rstd);
                    for (; i + 8 <= C; i += 8)
                        Vector256.FusedMultiplyAdd((Vector256.Load(px + i) - m) * rs, Vector256.Load(ps + i), Vector256.Load(pb + i)).Store(py + i);
                }
                for (; i < C; i++) py[i] = (px[i] - mean) * rstd * ps[i] + pb[i];
            }
        }
    }

    /// <summary>AdaIN: statistics over the rows (time) of each channel, then y = (x - mean) * rstd * (1 + g) + b.</summary>
    public static void InstanceNormColumns(ReadOnlySpan<float> x, Span<float> y, int rows, int C, ReadOnlySpan<float> gainPlusOne, ReadOnlySpan<float> shift, float eps = 1e-5f)
    {
        Span<float> mean = C <= 1024 ? stackalloc float[C] : new float[C];
        Span<float> var = C <= 1024 ? stackalloc float[C] : new float[C];
        mean.Clear();
        var.Clear();
        for (int r = 0; r < rows; r++) TensorPrimitives.Add(mean, x.Slice(r * C, C), mean);
        TensorPrimitives.Multiply(mean, 1f / rows, mean);
        Span<float> d = C <= 1024 ? stackalloc float[C] : new float[C];
        for (int r = 0; r < rows; r++)
        {
            TensorPrimitives.Subtract(x.Slice(r * C, C), mean, d);
            TensorPrimitives.MultiplyAdd(d, d, var, var);
        }
        // a = rstd * (1 + g), c = b - mean * a: y = x * a + c
        for (int c = 0; c < C; c++)
        {
            float a = 1f / MathF.Sqrt(var[c] / rows + eps) * gainPlusOne[c];
            var[c] = a;
            mean[c] = shift[c] - mean[c] * a;
        }
        for (int r = 0; r < rows; r++) TensorPrimitives.FusedMultiplyAdd(x.Slice(r * C, C), var, mean, y.Slice(r * C, C));
    }

    /// <summary>Depthwise convolution along the rows (time) with zero padding k/2: y[t, c] = b[c] + Σ_j w[j, c] x[t + j - k/2, c].
    /// weightKC is the kernel laid out [k][C].</summary>
    public static void DepthwiseConvRows(ReadOnlySpan<float> x, Span<float> y, int rows, int C, ReadOnlySpan<float> weightKC, ReadOnlySpan<float> bias, int k)
    {
        int pad = k / 2;
        for (int t = 0; t < rows; t++)
        {
            var yr = y.Slice(t * C, C);
            bias.CopyTo(yr);
            int j0 = Math.Max(0, pad - t), j1 = Math.Min(k, rows - t + pad);
            for (int j = j0; j < j1; j++)
                TensorPrimitives.FusedMultiplyAdd(x.Slice((t + j - pad) * C, C), weightKC.Slice(j * C, C), yr, yr);
        }
    }

    /// <summary>Exact (erf) GELU, with PyTorch's vectorised erf (Abramowitz-Stegun 7.1.26), in place.</summary>
    public static void Gelu(Span<float> x)
    {
        fixed (float* p = x)
        {
            int n = x.Length, i = 0;
            if (Vector512.IsHardwareAccelerated)
                for (; i + 16 <= n; i += 16) Gelu(Vector512.Load(p + i)).Store(p + i);
            if (Vector256.IsHardwareAccelerated)
                for (; i + 8 <= n; i += 8) Gelu(Vector256.Load(p + i)).Store(p + i);
            for (; i < n; i++) p[i] = Gelu(p[i]);
        }
    }

    private const float ErfP = 0.3275911f, P1 = 0.254829592f, P2 = -0.284496736f, P3 = 1.421413741f, P4 = -1.453152027f, P5 = 1.061405429f;
    private const float Sqrt1_2 = 0.70710678118654752440f;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Gelu(Vector512<float> x)
    {
        var one = Vector512<float>.One;
        var v = x * Sqrt1_2;
        var sign = v & Vector512.Create(-0f);
        var t = one / Vector512.FusedMultiplyAdd(Vector512.Create(ErfP), Vector512.Abs(v), one);
        var r = Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(Vector512.FusedMultiplyAdd(
            Vector512.Create(P5), t, Vector512.Create(P4)), t, Vector512.Create(P3)), t, Vector512.Create(P2)), t, Vector512.Create(P1));
        var e = -Vector512.Exp(-(v * v));
        var erf = Vector512.FusedMultiplyAdd(e * t, r, one) ^ sign;
        return x * 0.5f * (one + erf);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Gelu(Vector256<float> x)
    {
        var one = Vector256<float>.One;
        var v = x * Sqrt1_2;
        var sign = v & Vector256.Create(-0f);
        var t = one / Vector256.FusedMultiplyAdd(Vector256.Create(ErfP), Vector256.Abs(v), one);
        var r = Vector256.FusedMultiplyAdd(Vector256.FusedMultiplyAdd(Vector256.FusedMultiplyAdd(Vector256.FusedMultiplyAdd(
            Vector256.Create(P5), t, Vector256.Create(P4)), t, Vector256.Create(P3)), t, Vector256.Create(P2)), t, Vector256.Create(P1));
        var e = -Vector256.Exp(-(v * v));
        var erf = Vector256.FusedMultiplyAdd(e * t, r, one) ^ sign;
        return x * 0.5f * (one + erf);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Gelu(float x)
    {
        float v = x * Sqrt1_2;
        float a = MathF.Abs(v);
        float t = 1f / MathF.FusedMultiplyAdd(ErfP, a, 1f);
        float r = MathF.FusedMultiplyAdd(MathF.FusedMultiplyAdd(MathF.FusedMultiplyAdd(MathF.FusedMultiplyAdd(P5, t, P4), t, P3), t, P2), t, P1);
        float erf = MathF.FusedMultiplyAdd(-MathF.Exp(-(v * v)) * t, r, 1f);
        return x * 0.5f * (1f + (v < 0 ? -erf : erf));
    }

    /// <summary>avg_pool1d(k, stride 1, padding k/2, count_include_pad=False) along the columns of each row, over
    /// columns [c0, c0 + n) only (edges average what exists). In place.</summary>
    public static void PoolColumns(Span<float> x, int rows, int stride, int c0, int n, int k)
    {
        int pad = k / 2;
        Span<float> tmp = n <= 2048 ? stackalloc float[n] : new float[n];
        int inner = n - 2 * pad; // outputs whose window lies inside the row: summed as k shifted vector adds
        for (int r = 0; r < rows; r++)
        {
            var row = x.Slice(r * stride + c0, n);
            if (inner > 0 && 2 * pad + 1 == k)
            {
                var mid = tmp.Slice(pad, inner);
                row[..inner].CopyTo(mid);
                for (int j = 1; j < k; j++) TensorPrimitives.Add(mid, row.Slice(j, inner), mid);
                TensorPrimitives.Divide(mid, (float)k, mid);
                for (int i = 0; i < pad; i++) tmp[i] = Edge(row, i, pad, k, n);
                for (int i = n - pad; i < n; i++) tmp[i] = Edge(row, i, pad, k, n);
            }
            else
            {
                for (int i = 0; i < n; i++) tmp[i] = Edge(row, i, pad, k, n);
            }
            tmp.CopyTo(row);
        }

        static float Edge(ReadOnlySpan<float> row, int i, int pad, int k, int n)
        {
            int a = Math.Max(0, i - pad), b = Math.Min(n, i - pad + k);
            float s = 0;
            for (int j = a; j < b; j++) s += row[j];
            return s / (b - a);
        }
    }

    /// <summary>The same pooling along the rows (time), for every column of [rows, C] data, into y (not in place).</summary>
    public static void PoolRows(ReadOnlySpan<float> x, Span<float> y, int rows, int C, int k)
    {
        int pad = k / 2;
        for (int t = 0; t < rows; t++)
        {
            int a = Math.Max(0, t - pad), b = Math.Min(rows, t - pad + k);
            var yr = y.Slice(t * C, C);
            x.Slice(a * C, C).CopyTo(yr);
            for (int j = a + 1; j < b; j++) TensorPrimitives.Add(yr, x.Slice(j * C, C), yr);
            TensorPrimitives.Multiply(yr, 1f / (b - a), yr);
        }
    }

    /// <summary>x[r, :] += scale ⊙ h[r, :] for all rows (the blocks' residual with their learned scale).</summary>
    public static void AddScaledRows(Span<float> x, ReadOnlySpan<float> h, int rows, int C, ReadOnlySpan<float> scale)
    {
        for (int r = 0; r < rows; r++)
            TensorPrimitives.FusedMultiplyAdd(h.Slice(r * C, C), scale, x.Slice(r * C, C), x.Slice(r * C, C));
    }

    /// <summary>Transposes a [C, K] PyTorch depthwise kernel ([C, 1, K]) to [K, C].</summary>
    public static float[] KernelToKC(ReadOnlySpan<float> w, int C, int k)
    {
        var r = new float[C * k];
        for (int c = 0; c < C; c++)
            for (int j = 0; j < k; j++)
                r[j * C + c] = w[c * k + j];
        return r;
    }
}
