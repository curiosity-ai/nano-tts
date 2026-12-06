using NanoTts.Numerics;

namespace NanoTts.Model;

/// <summary>
/// STFT and inverse as nano_tts.STFT defines them: periodic Hann window, centred frames with reflect padding, inverse by
/// windowed overlap-add divided by the summed squared window. Spectra are stored time-major: [frames, bins].
/// </summary>
internal sealed class Stft
{
    private readonly float[] _window;
    private readonly float[] _windowSq;
    private readonly RealFft<float> _fft;

    public int N { get; }
    public int Hop { get; }
    public int Bins => N / 2 + 1;
    public ReadOnlySpan<float> Window => _window;

    public Stft(int n, int hop)
    {
        N = n;
        Hop = hop;
        _window = HannWindow(n);
        _windowSq = _window.Select(v => v * v).ToArray();
        _fft = RealFft<float>.Get(n);
    }

    /// <summary>torch.hann_window(n, periodic=True), computed the way PyTorch computes it in float32.</summary>
    public static float[] HannWindow(int n)
    {
        var w = new float[n];
        float step = (float)(Math.PI * 2.0 / n);
        for (int i = 0; i < n; i++) w[i] = MathF.Cos(i * step) * -0.5f + 0.5f;
        return w;
    }

    public int Frames(int length) => length / Hop + 1;

    /// <summary>x[length] (times inputScale) → re, im [frames, bins].</summary>
    public void Forward(ReadOnlySpan<float> x, Span<float> re, Span<float> im, float inputScale = 1f)
    {
        int L = x.Length, T = Frames(L), B = Bins, half = N / 2;
        if (L <= half) throw new ArgumentException("signal shorter than half a window");
        using var frame = new Pooled<float>(N);
        using var spec = new Pooled<float>(2 * B);
        using var scratch = new Pooled<float>(_fft.ScratchLength);
        var fr = frame.Span;
        for (int t = 0; t < T; t++)
        {
            int start = t * Hop - half;
            if (start >= 0 && start + N <= L)
            {
                for (int j = 0; j < N; j++) fr[j] = x[start + j] * inputScale * _window[j];
            }
            else
            {
                for (int j = 0; j < N; j++)
                {
                    int i = start + j;
                    if (i < 0) i = -i;
                    else if (i >= L) i = 2 * (L - 1) - i;
                    fr[j] = x[i] * inputScale * _window[j];
                }
            }
            _fft.Forward(fr, spec.Span, scratch.Span);
            var s = spec.Span;
            var r = re.Slice(t * B, B);
            var m = im.Slice(t * B, B);
            for (int k = 0; k < B; k++) { r[k] = s[2 * k]; m[k] = s[2 * k + 1]; }
        }
    }

    /// <summary>re, im [frames, bins] → output[length] (added to what output holds when accumulate is set).</summary>
    public void Inverse(ReadOnlySpan<float> re, ReadOnlySpan<float> im, int frames, Span<float> output, bool accumulate = false)
    {
        int B = Bins, total = (frames - 1) * Hop + N, half = N / 2, L = output.Length;
        using var ola = new Pooled<float>(total, clear: true);
        using var wsum = new Pooled<float>(total, clear: true);
        using var frame = new Pooled<float>(N);
        using var spec = new Pooled<float>(2 * B);
        using var scratch = new Pooled<float>(_fft.ScratchLength);
        var s = spec.Span;
        for (int t = 0; t < frames; t++)
        {
            var r = re.Slice(t * B, B);
            var m = im.Slice(t * B, B);
            for (int k = 0; k < B; k++) { s[2 * k] = r[k]; s[2 * k + 1] = m[k]; }
            _fft.Inverse(s, frame.Span, scratch.Span);
            var o = ola.Span.Slice(t * Hop, N);
            var ws = wsum.Span.Slice(t * Hop, N);
            System.Numerics.Tensors.TensorPrimitives.FusedMultiplyAdd(frame.Span, _window, o, o);
            System.Numerics.Tensors.TensorPrimitives.Add(ws, _windowSq, ws);
        }
        for (int i = 0; i < L; i++)
        {
            float v = ola[i + half] / Math.Max(wsum[i + half], 1e-8f);
            output[i] = accumulate ? output[i] + v : v;
        }
    }
}
