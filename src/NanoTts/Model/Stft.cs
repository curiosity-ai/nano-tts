using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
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

    /// <summary>x[length] (times inputScale) → re, im [frames, bins]. Frames are transformed 2 × <see cref="BatchFft{T}.Lanes"/>
    /// at a time: one SIMD lane per frame, two real frames packed into each complex transform.</summary>
    public void Forward(ReadOnlySpan<float> x, Span<float> re, Span<float> im, float inputScale = 1f)
    {
        int L = x.Length, T = Frames(L), B = Bins, half = N / 2, W = BatchFft<float>.Lanes;
        if (L <= half) throw new ArgumentException("signal shorter than half a window");
        var fft = BatchFft<float>.Get(N);
        using var buf = new Pooled<float>((2 * N + 4 * B + fft.ScratchLength) * W);
        var v = MemoryMarshal.Cast<float, Vector<float>>(buf.Span);
        var zr = v[..N]; var zi = v.Slice(N, N);
        var xr = v.Slice(2 * N, B); var xi = v.Slice(2 * N + B, B); var yr = v.Slice(2 * N + 2 * B, B); var yi = v.Slice(2 * N + 3 * B, B);
        var scratch = v[(2 * N + 4 * B)..];
        var half2 = new Vector<float>(0.5f);
        // frames whose samples are all zero (the pulse train where unvoiced, the creak where voiced) transform to zero
        using var todo = new Pooled<int>(T);
        int count = 0;
        for (int t = 0; t < T; t++)
        {
            int a = Math.Max(t * Hop - half, 0), b = Math.Min(t * Hop - half + N, L);
            bool zero = a < b && !x[a..b].ContainsAnyExcept(0f) && t * Hop - half >= 0 && t * Hop - half + N <= L;
            if (zero) { re.Slice(t * B, B).Clear(); im.Slice(t * B, B).Clear(); }
            else todo[count++] = t;
        }
        for (int c0 = 0; c0 < count; c0 += 2 * W)
        {
            for (int lane = 0; lane < 2 * W; lane++)
            {
                var plane = MemoryMarshal.Cast<Vector<float>, float>(lane < W ? zr : zi);
                int l = lane % W;
                if (c0 + lane >= count) { for (int j = 0; j < N; j++) plane[j * W + l] = 0f; continue; }
                int t = todo[c0 + lane];
                int start = t * Hop - half;
                if (start >= 0 && start + N <= L)
                {
                    for (int j = 0; j < N; j++) plane[j * W + l] = x[start + j] * inputScale * _window[j];
                }
                else
                {
                    for (int j = 0; j < N; j++)
                    {
                        int i = start + j;
                        if (i < 0) i = -i;
                        else if (i >= L) i = 2 * (L - 1) - i;
                        plane[j * W + l] = x[i] * inputScale * _window[j];
                    }
                }
            }
            fft.Forward(zr, zi, scratch);
            // unpack: X_k = (Z_k + conj Z_{N-k}) / 2, Y_k = (Z_k - conj Z_{N-k}) / 2i
            for (int k = 0; k < B; k++)
            {
                int m = k == 0 ? 0 : N - k;
                var ar = zr[k]; var ai = zi[k]; var br = zr[m]; var bi = zi[m];
                xr[k] = (ar + br) * half2; xi[k] = (ai - bi) * half2;
                yr[k] = (ai + bi) * half2; yi[k] = (br - ar) * half2;
            }
            var sxr = MemoryMarshal.Cast<Vector<float>, float>(xr); var sxi = MemoryMarshal.Cast<Vector<float>, float>(xi);
            var syr = MemoryMarshal.Cast<Vector<float>, float>(yr); var syi = MemoryMarshal.Cast<Vector<float>, float>(yi);
            for (int lane = 0; lane < 2 * W && c0 + lane < count; lane++)
            {
                int l = lane % W, t = todo[c0 + lane];
                var pr = lane < W ? sxr : syr; var pi = lane < W ? sxi : syi;
                var r = re.Slice(t * B, B); var m = im.Slice(t * B, B);
                for (int k = 0; k < B; k++) { r[k] = pr[k * W + l]; m[k] = pi[k * W + l]; }
            }
        }
    }

    /// <summary>re, im [frames, bins] → output[length] (added to what output holds when accumulate is set). Two frames per
    /// SIMD lane: Z = X + iY with both spectra extended Hermitian, so Re z and Im z are the two frames.</summary>
    public void Inverse(ReadOnlySpan<float> re, ReadOnlySpan<float> im, int frames, Span<float> output, bool accumulate = false)
    {
        int B = Bins, total = (frames - 1) * Hop + N, half = N / 2, L = output.Length, W = BatchFft<float>.Lanes;
        var fft = BatchFft<float>.Get(N);
        using var ola = new Pooled<float>(total, clear: true);
        using var wsum = new Pooled<float>(total, clear: true);
        using var buf = new Pooled<float>((2 * N + 4 * B + fft.ScratchLength) * W);
        var v = MemoryMarshal.Cast<float, Vector<float>>(buf.Span);
        var zr = v[..N]; var zi = v.Slice(N, N);
        var xr = v.Slice(2 * N, B); var xi = v.Slice(2 * N + B, B); var yr = v.Slice(2 * N + 2 * B, B); var yi = v.Slice(2 * N + 3 * B, B);
        var scratch = v[(2 * N + 4 * B)..];
        float inv = 1f / N;
        for (int t0 = 0; t0 < frames; t0 += 2 * W)
        {
            var sxr = MemoryMarshal.Cast<Vector<float>, float>(xr); var sxi = MemoryMarshal.Cast<Vector<float>, float>(xi);
            var syr = MemoryMarshal.Cast<Vector<float>, float>(yr); var syi = MemoryMarshal.Cast<Vector<float>, float>(yi);
            for (int lane = 0; lane < 2 * W; lane++)
            {
                int l = lane % W, t = t0 + lane;
                var pr = lane < W ? sxr : syr; var pi = lane < W ? sxi : syi;
                if (t >= frames) { for (int k = 0; k < B; k++) { pr[k * W + l] = 0f; pi[k * W + l] = 0f; } continue; }
                var r = re.Slice(t * B, B); var m = im.Slice(t * B, B);
                for (int k = 0; k < B; k++) { pr[k * W + l] = r[k]; pi[k * W + l] = m[k]; }
                pi[l] = 0f;                 // irfft ignores the imaginary parts of DC
                if (N % 2 == 0) pi[(B - 1) * W + l] = 0f; // and Nyquist
            }
            for (int k = 0; k < B; k++)
            {
                var ar = xr[k]; var ai = xi[k]; var br = yr[k]; var bi = yi[k];
                zr[k] = ar - bi; zi[k] = ai + br;
                int m = N - k;
                if (k > 0 && m > k) { zr[m] = ar + bi; zi[m] = br - ai; }
            }
            fft.Inverse(zr, zi, scratch);
            var pzr = MemoryMarshal.Cast<Vector<float>, float>(zr); var pzi = MemoryMarshal.Cast<Vector<float>, float>(zi);
            for (int lane = 0; lane < 2 * W && t0 + lane < frames; lane++)
            {
                int l = lane % W, t = t0 + lane;
                var pz = lane < W ? pzr : pzi;
                var o = ola.Span.Slice(t * Hop, N);
                for (int j = 0; j < N; j++) o[j] += pz[j * W + l] * inv * _window[j];
                var ws = wsum.Span.Slice(t * Hop, N);
                TensorPrimitives.Add(ws, _windowSq, ws);
            }
        }
        for (int i = 0; i < L; i++)
        {
            float val = ola[i + half] / Math.Max(wsum[i + half], 1e-8f);
            output[i] = accumulate ? output[i] + val : val;
        }
    }
}
