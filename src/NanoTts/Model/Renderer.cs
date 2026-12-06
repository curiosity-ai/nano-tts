using System.Numerics.Tensors;
using System.Runtime.Intrinsics;
using NanoTts.Numerics;

namespace NanoTts.Model;

/// <summary>
/// The renderer: per STFT frame (160/s) a gain and a phase rotation for each of 301 bins of the pulse train's STFT (25 ms
/// window) and a gain for each of 61 bins of the noise's STFT (5 ms window) at five sub-steps; two inverse STFTs, summed.
/// Includes the micro-F0 bend, the creaky-voice pulses where the pitch track is unvoiced, the harmonic gain smoothing
/// above 2 kHz and the noise post-filter.
/// </summary>
internal sealed class Renderer
{
    public const int SampleRate = 24000;
    public const int SamplesPerFrame = 300; // 80 frames/s

    private readonly ModelConfig.RendererConfig _c;
    private readonly Linear? _bend;
    private readonly Linear _inpFeat, _inpLog, _head;
    private readonly float[] _inpPros; // [dim, 3]
    private readonly ConvBlock[] _blocks;
    private readonly ModulatedNorm _norm;
    private readonly int _dim, _sub;
    private readonly float _hScale, _nScale, _logHScale;

    public Stft Harmonic { get; }
    public Stft Noise { get; }

    public Renderer(Weights w, ModelConfig.RendererConfig c)
    {
        _c = c;
        _dim = c.Dim;
        Harmonic = new Stft(c.NFft, c.Hop);
        Noise = new Stft(c.NoiseNFft, c.NoiseNFft / 4);
        _sub = c.Hop / (c.NoiseNFft / 4);
        int hb = Harmonic.Bins, inDim = c.FeatDim + hb + 3;
        var inp = w["renderer.inp.weight"];
        if (inp.Length != _dim * inDim) throw new InvalidDataException("renderer.inp has an unexpected size");
        _inpFeat = new Linear(inp.Span, w["renderer.inp.bias"].Span, _dim, c.FeatDim, inDim, 0);
        _inpLog = new Linear(inp.Span, default, _dim, hb, inDim, c.FeatDim + 3);
        _inpPros = new float[_dim * 3];
        for (int o = 0; o < _dim; o++)
            for (int j = 0; j < 3; j++) _inpPros[o * 3 + j] = inp.Data[o * inDim + c.FeatDim + j];
        _blocks = Enumerable.Range(0, c.Depth).Select(i => new ConvBlock(w, $"renderer.blocks.{i}.", _dim, 7,
            new ModulatedNorm(w.Linear($"renderer.blocks.{i}.norm.fc"), _dim, NormKind.Layer))).ToArray();
        _norm = new ModulatedNorm(w.Linear("renderer.norm.fc"), _dim, NormKind.Layer);
        _head = w.Linear("renderer.head");
        if (_head.Out != 2 * hb + _sub * Noise.Bins) throw new InvalidDataException("renderer.head has an unexpected size");
        if (c.F0Bend || w.Contains("renderer.f0_bend.weight")) _bend = w.Linear("renderer.f0_bend");

        var win = Harmonic.Window;
        float sum = 0, sq = 0;
        foreach (var v in win) { sum += v; sq += v * v; }
        _hScale = (float)(0.05 * sum);
        _nScale = (float)(0.1 * MathF.Sqrt(sq));
        _logHScale = (float)Math.Log(_hScale);
    }

    public int HeadDim => _head.Out;
    public int Dim => _dim;
    public int StftFrames(int frames) => 2 * frames + 1;

    /// <summary>The whole renderer: mapper output m [F, 512], F0 and energy [F] → audio [F * 300].</summary>
    public void Forward(ReadOnlySpan<float> m, ReadOnlySpan<float> f0, ReadOnlySpan<float> energy, ReadOnlySpan<float> style, ulong seed,
        Span<float> audio, Tracer? trace = null)
    {
        int F = f0.Length, L = F * SamplesPerFrame;
        using var f0b = new Pooled<float>(F);
        Bend(m, f0, f0b.Span, trace);

        var e = BeginExcitation(f0b.Span, seed, trace);
        try
        {
            e.Advance(L);
            Render(ref e, m, f0b.Span, energy, style, L, audio, trace);
        }
        finally { e.Dispose(); }
    }

    private void Render(ref Excitation e, ReadOnlySpan<float> m, ReadOnlySpan<float> f0b, ReadOnlySpan<float> energy, ReadOnlySpan<float> style,
        int L, Span<float> audio, Tracer? trace)
    {
        int F = f0b.Length, T = StftFrames(F), hb = Harmonic.Bins;
        int Q = Noise.Frames(L), nb = Noise.Bins;
        trace?.Invoke("ren.pulse", e.Pulse);
        trace?.Invoke("ren.creak", e.Creak);

        using var hr = new Pooled<float>(T * hb);
        using var hi = new Pooled<float>(T * hb);
        using var cr = new Pooled<float>(T * hb);
        using var ci = new Pooled<float>(T * hb);
        using var nr = new Pooled<float>(Q * nb);
        using var ni = new Pooled<float>(Q * nb);
        Harmonic.Forward(e.Pulse, hr.Span, hi.Span);
        Harmonic.Forward(e.Creak, cr.Span, ci.Span);
        Noise.Forward(e.Noise, nr.Span, ni.Span, 0.1f);
        trace?.Invoke("ren.Hr", hr.Span); trace?.Invoke("ren.Hi", hi.Span);
        trace?.Invoke("ren.Cr", cr.Span); trace?.Invoke("ren.Ci", ci.Span);
        trace?.Invoke("ren.Nr", nr.Span); trace?.Invoke("ren.Ni", ni.Span);

        using var logmag = new Pooled<float>(T * hb);
        LogMagnitude(hr.Span, hi.Span, logmag.Span);
        trace?.Invoke("ren.logmag", logmag.Span);
        TensorPrimitives.Add(hr.Span, cr.Span, hr.Span);
        TensorPrimitives.Add(hi.Span, ci.Span, hi.Span);

        using var head = new Pooled<float>(T * HeadDim);
        Network(m, f0b, energy, logmag.Span, style, head.Span, trace);
        Synthesize(head.Span, hr.Span, hi.Span, nr.Span, ni.Span, F, audio, trace);
    }

    /// <summary>The micro-F0 bend: F0 · exp(0.05 tanh(pool5(w·m))) where voiced.</summary>
    public void Bend(ReadOnlySpan<float> m, ReadOnlySpan<float> f0, Span<float> bent, Tracer? trace = null)
    {
        int F = f0.Length;
        if (_bend is null) { f0.CopyTo(bent); return; }
        using var raw = new Pooled<float>(F);
        using var sm = new Pooled<float>(F);
        _bend.Forward(m, raw.Span, F);
        trace?.Invoke("ren.f0_bend_raw", raw.Span);
        Ops.PoolRows(raw.Span, sm.Span, F, 1, 5);
        for (int f = 0; f < F; f++)
            bent[f] = f0[f] > 10f ? f0[f] * MathF.Exp(0.05f * MathF.Tanh(sm[f])) : f0[f];
        trace?.Invoke("ren.F0", bent);
    }

    /// <summary>F.interpolate(x, scale_factor=300, mode='linear', align_corners=False) in PyTorch's float arithmetic.</summary>
    public static void Upsample(ReadOnlySpan<float> x, Span<float> y)
    {
        int n = x.Length;
        float scale = (float)(1.0 / SamplesPerFrame);
        for (int i = 0; i < y.Length; i++)
        {
            float src = scale * (i + 0.5f) - 0.5f;
            if (src < 0) src = 0;
            int i0 = Math.Min((int)MathF.Floor(src), n - 1);
            float l1 = Math.Min(Math.Max(src - i0, 0f), 1f);
            int i1 = i0 + (i0 < n - 1 ? 1 : 0);
            y[i] = x[i0] * (1f - l1) + x[i1] * l1;
        }
    }

    /// <summary>Σ_{k=1..K} cos(kθ) in closed form (a band-limited pulse per cycle).</summary>
    private static float Dirichlet(float theta, float k)
    {
        float half = MathF.Sin(theta / 2f);
        if (MathF.Abs(half) < 1e-3f) return k;
        return MathF.Sin((k + 0.5f) * theta) / (2f * half) - 0.5f;
    }

    /// <summary>The pulse train (every harmonic of F0 below Nyquist, zero where unvoiced), the breath noise drawn from
    /// <paramref name="seed"/> as torch.randn draws it, and the creak pulses where unvoiced.</summary>
    public void Excitation(ReadOnlySpan<float> f0, ulong seed, Span<float> pulse, Span<float> noise, Span<float> creak, Tracer? trace = null)
    {
        var e = BeginExcitation(f0, seed, trace);
        int L = e.Length;
        try
        {
            e.Advance(L);
            e.Pulse.CopyTo(pulse);
            e.Noise.CopyTo(noise);
            e.Creak.CopyTo(creak);
        }
        finally { e.Dispose(); }
        trace?.Invoke("ren.pulse", pulse[..L]);
        trace?.Invoke("ren.creak", creak[..L]);
    }

    /// <summary>The excitation of a whole sentence, its samples produced in order on demand (<see cref="Model.Excitation.Advance"/>):
    /// the noise and the creak's frequency curve are drawn at once (they need the whole sentence), the pulse and creak
    /// trains as far as asked, with their phases summed over the whole sentence as forward() sums them.</summary>
    public Excitation BeginExcitation(ReadOnlySpan<float> f0, ulong seed, Tracer? trace = null)
    {
        int L = f0.Length * SamplesPerFrame;
        var e = new Excitation(L, _c.Creak > 0, _c.Creak, _c.CreakHi);
        Upsample(f0, e.Up);
        trace?.Invoke("ren.f0_up", e.Up);
        new TorchRandom(seed).Normal(e.Noise);
        trace?.Invoke("ren.noise", e.Noise);
        if (_c.Creak > 0)
        {
            var jit = e.Fc;
            CreakJitter(jit);
            trace?.Invoke("ren.jitter", jit);
            double ss = 0;
            foreach (var v in jit) ss += (double)v * v;
            float rms = (float)Math.Sqrt(ss / L);
            float denom = rms + 1e-9f;
            // fc = rate · 2^(cents / 1200), cents = x · 300 / (rms + 1e-9), in place
            TensorPrimitives.Multiply(jit, 300f, jit);
            TensorPrimitives.Divide(jit, denom, jit);
            TensorPrimitives.Divide(jit, 1200f, jit);
            TensorPrimitives.Exp2(jit, jit);
            TensorPrimitives.Multiply(jit, _c.Creak, jit);
        }
        return e;
    }

    /// <summary>gate · Σ_{k=1..K} cos(kθ) in closed form, 8 samples at a time (K where sin(θ/2) is tiny).</summary>
    internal static void Dirichlet(ReadOnlySpan<float> theta, ReadOnlySpan<float> k, ReadOnlySpan<float> gate, Span<float> y)
    {
        int i = 0, n = theta.Length;
        var halfV = Vector256.Create(0.5f); var two = Vector256.Create(2f); var tiny = Vector256.Create(1e-3f);
        for (; i + 8 <= n; i += 8)
        {
            var t = Vector256.Create<float>(theta.Slice(i, 8));
            var kk = Vector256.Create<float>(k.Slice(i, 8));
            var h = Vector256.Sin(t / two);
            var near = Vector256.LessThan(Vector256.Abs(h), tiny);
            var d = Vector256.Sin((kk + halfV) * t) / (two * Vector256.ConditionalSelect(near, Vector256<float>.One, h)) - halfV;
            (Vector256.ConditionalSelect(near, kk, d) * Vector256.Create<float>(gate.Slice(i, 8))).CopyTo(y.Slice(i, 8));
        }
        for (; i < n; i++) y[i] = gate[i] == 0f ? 0f : Dirichlet(theta[i], k[i]) * gate[i];
    }

    /// <summary>creak_jitter: torch.randn(L) seeded with 1, low-passed to 25 Hz through rfft / irfft.</summary>
    /// <remarks>Only the K = 25 L / 24000 + 1 lowest bins survive, so with L = R F (F ≥ K, chosen by cost) the
    /// transforms split exactly: X_k = Σ_r e^{-2πi kr/L} DFT_F(x[R m + r])_k, and back, x[R m + r] = Re IDFT_F(c_k X_k
    /// e^{2πi kr/L})_m / L. That is R transforms of length F (batched one per SIMD lane) and R K twiddles instead of
    /// two transforms of length L.</remarks>
    public static void CreakJitter(Span<float> x, double bandwidth = 25.0)
    {
        int L = x.Length;
        new TorchRandom(1).Normal(x);
        int keep = (int)(bandwidth * L / SampleRate) + 1;
        int F = JitterSplit(L, keep), R = F == 0 ? 0 : L / F;
        if (F == 0) { CreakJitterDirect(x, keep); return; }

        LowPassSplit<float>(x, F, keep);
    }

    /// <summary>The split low-pass in precision T (float: 8 lanes; torch itself transforms in float32).</summary>
    private static void LowPassSplit<T>(Span<float> x, int F, int keep) where T : unmanaged, System.Numerics.IFloatingPointIeee754<T>
    {
        int L = x.Length, R = L / F;
        int W = BatchFft<T>.Lanes, G = (R + W - 1) / W;
        var fft = BatchFft<T>.Get(F);
        using var buf = new Pooled<T>((2 * F + fft.ScratchLength) * W);
        using var acc = new Pooled<double>(2 * keep);
        var v = System.Runtime.InteropServices.MemoryMarshal.Cast<T, System.Numerics.Vector<T>>(buf.Span);
        var pr = v[..F]; var pi = v.Slice(F, F); var scratch = v[(2 * F)..];
        var sr = System.Runtime.InteropServices.MemoryMarshal.Cast<System.Numerics.Vector<T>, T>(pr);
        var si = System.Runtime.InteropServices.MemoryMarshal.Cast<System.Numerics.Vector<T>, T>(pi);
        var Xr = acc.Span[..keep]; var Xi = acc.Span.Slice(keep, keep);
        Xr.Clear(); Xi.Clear();

        // forward: R real sequences x[R m + r], m < F, one per lane
        for (int g = 0; g < G; g++)
        {
            for (int l = 0; l < W; l++)
            {
                int r = g * W + l;
                if (r < R) for (int m = 0; m < F; m++) sr[m * W + l] = T.CreateTruncating(x[R * m + r]);
                else for (int m = 0; m < F; m++) sr[m * W + l] = T.Zero;
            }
            pi.Clear();
            fft.Forward(pr, pi, scratch);
            for (int l = 0; l < W && g * W + l < R; l++)
            {
                int r = g * W + l;
                (double sn, double cs) = Math.SinCos(-2 * Math.PI * r / L);
                double wr = 1, wi = 0; // e^{-2πi k r / L}, k = 0, 1, ...
                for (int k = 0; k < keep; k++)
                {
                    double a = double.CreateTruncating(sr[k * W + l]), b = double.CreateTruncating(si[k * W + l]);
                    Xr[k] += a * wr - b * wi;
                    Xi[k] += a * wi + b * wr;
                    double t = wr * cs - wi * sn;
                    wi = wr * sn + wi * cs;
                    wr = t;
                }
            }
        }
        // inverse: irfft of the kept bins (DC's imaginary part ignored, the others counted twice)
        Xi[0] = 0;
        for (int g = 0; g < G; g++)
        {
            pr.Clear(); pi.Clear();
            for (int l = 0; l < W && g * W + l < R; l++)
            {
                int r = g * W + l;
                (double sn, double cs) = Math.SinCos(2 * Math.PI * r / L);
                double wr = 1, wi = 0;
                for (int k = 0; k < keep; k++)
                {
                    double c = k == 0 ? 1 : 2;
                    sr[k * W + l] = T.CreateTruncating(c * (Xr[k] * wr - Xi[k] * wi));
                    si[k * W + l] = T.CreateTruncating(c * (Xr[k] * wi + Xi[k] * wr));
                    double t = wr * cs - wi * sn;
                    wi = wr * sn + wi * cs;
                    wr = t;
                }
            }
            fft.Inverse(pr, pi, scratch);
            double inv = 1.0 / L;
            for (int l = 0; l < W && g * W + l < R; l++)
            {
                int r = g * W + l;
                for (int m = 0; m < F; m++) x[R * m + r] = (float)(double.CreateTruncating(sr[m * W + l]) * inv);
            }
        }
    }

    /// <summary>The length F (a divisor of L, at least keep) whose split costs least: R = L / F batched transforms of
    /// length F plus R · keep twiddles. 0 when no split applies.</summary>
    internal static int JitterSplit(int L, int keep)
    {
        if (2 * (keep - 1) >= L) return 0;
        int W = BatchFft<float>.Lanes, best = 0;
        double bestCost = double.MaxValue;
        for (int d = 1; (long)d * d <= L; d++)
        {
            if (L % d != 0) continue;
            foreach (int f in (ReadOnlySpan<int>)[d, L / d])
            {
                if (f < keep) continue;
                int r = L / f;
                double cost = 2.0 * ((r + W - 1) / W) * f * PerElement(f) + 2.0 * r * keep;
                if (cost < bestCost) { bestCost = cost; best = f; }
            }
        }
        return best;

        static double PerElement(int n)
        {
            double c = 0;
            int m = n;
            while (m % 4 == 0) { c += 2.0; m /= 4; }
            while (m % 2 == 0) { c += 1.2; m /= 2; }
            for (int p = 3; p <= Fft<double>.MaxRadix && m > 1; p += 2)
                while (m % p == 0) { c += p switch { 3 => 1.5, 5 => 2.0, _ => 0.9 * p }; m /= p; }
            if (m == 1) return c;
            int M = Fft<double>.Smooth(2 * n - 1);
            return 2 + 2 * PerElement(M) * M / n;
        }
    }

    private static void CreakJitterDirect(Span<float> x, int keep)
    {
        int L = x.Length;
        var fft = RealFft<double>.Get(L);
        using var d = new Pooled<double>(L);
        using var spec = new Pooled<double>(2 * fft.Bins);
        using var scratch = new Pooled<double>(fft.ScratchLength);
        for (int i = 0; i < L; i++) d[i] = x[i];
        fft.Forward(d.Span, spec.Span, scratch.Span);
        if (keep < fft.Bins) spec.Span[(2 * keep)..].Clear();
        fft.Inverse(spec.Span, d.Span, scratch.Span);
        for (int i = 0; i < L; i++) x[i] = (float)d[i];
    }

    public void LogMagnitude(ReadOnlySpan<float> re, ReadOnlySpan<float> im, Span<float> logmag)
    {
        for (int i = 0; i < logmag.Length; i++)
            logmag[i] = 0.5f * MathF.Log(re[i] * re[i] + im[i] * im[i] + 1e-4f) - _logHScale;
    }

    /// <summary>The network: features and prosody stretched onto the STFT frames, with the pulse train's log magnitude,
    /// through the input projection, the blocks, the norm and the head → head [T, 907]. logmag is scaled in place.</summary>
    public void Network(ReadOnlySpan<float> m, ReadOnlySpan<float> f0, ReadOnlySpan<float> energy, Span<float> logmag, ReadOnlySpan<float> style,
        Span<float> head, Tracer? trace = null)
    {
        int F = f0.Length, T = StftFrames(F), d = _dim;
        using var feat = new Pooled<float>(T * d);
        using var pros = new Pooled<float>(T * 3);
        Conditioning(m, f0, energy, feat.Span, pros.Span);
        Network(feat.Span, pros.Span, T, logmag, style, head, trace);
    }

    /// <summary>The features (projected, nearest-stretched) and prosody (linearly stretched) of a sentence on its T STFT
    /// frames: feat [T, dim], pros [T, 3]. A piece of a stream takes its rows of the whole sentence's, as the reference
    /// does (positions depend on the sentence's length).</summary>
    public void Conditioning(ReadOnlySpan<float> m, ReadOnlySpan<float> f0, ReadOnlySpan<float> energy, Span<float> feat, Span<float> pros)
    {
        int F = f0.Length, T = StftFrames(F), d = _dim;
        using var pm = new Pooled<float>(F * d);
        _inpFeat.Forward(m, pm.Span, F);
        using var p80 = new Pooled<float>(F * 3);
        for (int i = 0; i < F; i++) Mapper.ProsodyFeatures(f0[i], energy[i], p80.Span.Slice(3 * i, 3));
        float scale = (float)F / T;
        for (int t = 0; t < T; t++)
        {
            int near = Math.Min((int)MathF.Floor(t * scale), F - 1);
            float src = scale * (t + 0.5f) - 0.5f;
            if (src < 0) src = 0;
            int i0 = Math.Min((int)MathF.Floor(src), F - 1);
            float l1 = Math.Min(Math.Max(src - i0, 0f), 1f);
            int i1 = i0 + (i0 < F - 1 ? 1 : 0);
            for (int j = 0; j < 3; j++) pros[3 * t + j] = p80[3 * i0 + j] * (1f - l1) + p80[3 * i1 + j] * l1;
            pm.Span.Slice(near * d, d).CopyTo(feat.Slice(t * d, d));
        }
    }

    /// <summary>The network on T STFT frames from their conditioning rows and the pulse train's log magnitude.</summary>
    public void Network(ReadOnlySpan<float> feat, ReadOnlySpan<float> pros, int T, Span<float> logmag, ReadOnlySpan<float> style,
        Span<float> head, Tracer? trace = null)
    {
        int d = _dim, hb = Harmonic.Bins;
        using var x = new Pooled<float>(T * d);
        TensorPrimitives.Multiply(logmag[..(T * hb)], 0.25f, logmag[..(T * hb)]);
        _inpLog.Forward(logmag, x.Span, T);
        for (int t = 0; t < T; t++)
        {
            var row = x.Span.Slice(t * d, d);
            TensorPrimitives.Add(row, feat.Slice(t * d, d), row);
            float p0 = pros[3 * t], p1 = pros[3 * t + 1], p2 = pros[3 * t + 2];
            for (int o = 0; o < d; o++) row[o] += _inpPros[o * 3] * p0 + _inpPros[o * 3 + 1] * p1 + _inpPros[o * 3 + 2] * p2;
        }
        trace?.Invoke("ren.inp", x.Span);
        Span<float> np = stackalloc float[2 * d];
        for (int i = 0; i < _blocks.Length; i++)
        {
            _blocks[i].Norm.Prepare(style, np);
            _blocks[i].Forward(x.Span, T, np);
            trace?.Invoke($"ren.block{i}", x.Span);
        }
        _norm.Prepare(style, np);
        _norm.Apply(x.Span, x.Span, T, np);
        _head.Forward(x.Span, head, T);
        trace?.Invoke("ren.head_rows", head[..(T * HeadDim)]);
    }

    /// <summary>The renderer on frames [start, end) of a sentence (reference: Renderer.render on a piece): the
    /// excitation's samples there (advanced as needed), the conditioning rows [2 start, 2 end + 1), → audio [(end - start) · 300].</summary>
    public void RenderPiece(ref Excitation e, ReadOnlySpan<float> feat, ReadOnlySpan<float> pros, ReadOnlySpan<float> style, int start, int end, Span<float> audio)
    {
        int F = end - start, L = F * SamplesPerFrame, T = StftFrames(F), hb = Harmonic.Bins, d = _dim;
        int Q = Noise.Frames(L), nb = Noise.Bins, s0 = start * SamplesPerFrame;
        e.Advance(end * SamplesPerFrame);
        using var hr = new Pooled<float>(T * hb);
        using var hi = new Pooled<float>(T * hb);
        using var cr = new Pooled<float>(T * hb);
        using var ci = new Pooled<float>(T * hb);
        using var nr = new Pooled<float>(Q * nb);
        using var ni = new Pooled<float>(Q * nb);
        Harmonic.Forward(e.Pulse.Slice(s0, L), hr.Span, hi.Span);
        Harmonic.Forward(e.Creak.Slice(s0, L), cr.Span, ci.Span);
        Noise.Forward(e.Noise.Slice(s0, L), nr.Span, ni.Span, 0.1f);
        using var logmag = new Pooled<float>(T * hb);
        LogMagnitude(hr.Span, hi.Span, logmag.Span);
        TensorPrimitives.Add(hr.Span, cr.Span, hr.Span);
        TensorPrimitives.Add(hi.Span, ci.Span, hi.Span);
        using var head = new Pooled<float>(T * HeadDim);
        Network(feat.Slice(2 * start * d, T * d), pros.Slice(6 * start, 3 * T), T, logmag.Span, style, head.Span);
        Synthesize(head.Span, hr.Span, hi.Span, nr.Span, ni.Span, F, audio[..L]);
    }

    /// <summary>The gains and rotations of the head applied to the excitation spectra, the noise post-filter, and the
    /// two inverse STFTs. hr/hi: pulse + creak spectra [T, 301] (modified in place); nr/ni: noise spectra [Q, 61]
    /// (modified in place); head is modified in place.</summary>
    public void Synthesize(Span<float> head, Span<float> hr, Span<float> hi, Span<float> nr, Span<float> ni, int frames, Span<float> audio, Tracer? trace = null)
    {
        int T = StftFrames(frames), L = frames * SamplesPerFrame, hb = Harmonic.Bins, nb = Noise.Bins, H = HeadDim;
        int Q = Noise.Frames(L);
        int i0 = (int)(2000L * Harmonic.N / SampleRate);
        if (_c.HarmFSmooth > 1) Ops.PoolColumns(head, T, H, i0, hb - i0, _c.HarmFSmooth);
        float invH = 1f / _hScale;
        for (int t = 0; t < T; t++)
        {
            var row = head.Slice(t * H, H);
            var r = hr.Slice(t * hb, hb);
            var m = hi.Slice(t * hb, hb);
            int k = 0;
            var eight = Vector256.Create(8f); var three = Vector256.Create(3f); var vInvH = Vector256.Create(invH);
            for (; k + 8 <= hb; k += 8)
            {
                var gh = Vector256.Exp(Vector256.Min(Vector256.Create<float>(row.Slice(k, 8)), eight) - three) * vInvH;
                var (sn, cs) = Vector256.SinCos(Vector256.Create<float>(row.Slice(hb + k, 8)));
                var a = Vector256.Create<float>(r.Slice(k, 8)); var b = Vector256.Create<float>(m.Slice(k, 8));
                (gh * (a * cs - b * sn)).CopyTo(r.Slice(k, 8));
                (gh * (a * sn + b * cs)).CopyTo(m.Slice(k, 8));
            }
            for (; k < hb; k++)
            {
                float gh = MathF.Exp(MathF.Min(row[k], 8f) - 3f) * invH;
                (float sn, float cs) = MathF.SinCos(row[hb + k]);
                float a = r[k], b = m[k];
                r[k] = gh * (a * cs - b * sn);
                m[k] = gh * (a * sn + b * cs);
            }
        }

        trace?.Invoke("ren.harm_rotated", hr[..(T * hb)]);
        // noise gains: [T, sub, 61] laid out as sub-steps in time, offset by sub/2
        using var lg = new Pooled<float>(Q * nb);
        var g = lg.Span[..(Q * nb)];
        for (int q = 0; q < Q; q++)
        {
            int u = q + _sub / 2, t = u / _sub, j = u % _sub;
            head.Slice(t * H + 2 * hb + j * nb, nb).CopyTo(g.Slice(q * nb, nb));
        }
        TensorPrimitives.Min(g, 8f, g);
        TensorPrimitives.Subtract(g, 3f, g);
        TensorPrimitives.Exp(g, g);
        TensorPrimitives.Multiply(g, 1f / _nScale, g);
        trace?.Invoke("ren.noise_gain", g);
        if (_c.NoiseSharpen is { Length: 4 } sh)
        {
            float alpha = sh[0], lo = sh[1];
            int width = (int)sh[2], fr = (int)sh[3];
            TensorPrimitives.Add(g, 1e-12f, g);
            TensorPrimitives.Log(g, g);
            using var dd = new Pooled<float>(Q * nb);
            g.CopyTo(dd.Span);
            Ops.PoolColumns(dd.Span, Q, nb, 0, nb, width);
            TensorPrimitives.Subtract(g, dd.Span[..(Q * nb)], dd.Span[..(Q * nb)]);       // d = lg - pool_freq(lg)
            using var dp = new Pooled<float>(Q * nb);
            if (fr > 1) Ops.PoolRows(dd.Span, dp.Span, Q, nb, fr); else dd.Span.CopyTo(dp.Span);
            int on = 0;
            while (on < nb && on * SampleRate / (float)Noise.N < lo) on++;
            for (int q = 0; q < Q; q++)
            {
                var gr = g.Slice(q * nb + on, nb - on);
                TensorPrimitives.MultiplyAdd(dp.Span.Slice(q * nb + on, nb - on), alpha - 1f, gr, gr);
            }
            TensorPrimitives.Exp(g, g);
        }
        trace?.Invoke("ren.g", lg.Span);
        TensorPrimitives.Multiply(nr[..(Q * nb)], lg.Span, nr[..(Q * nb)]);
        TensorPrimitives.Multiply(ni[..(Q * nb)], lg.Span, ni[..(Q * nb)]);

        Harmonic.Inverse(hr, hi, T, audio[..L]);
        trace?.Invoke("ren.harm", audio[..L]);
        Noise.Inverse(nr, ni, Q, audio[..L], accumulate: true);
        trace?.Invoke("ren.out", audio[..L]);
    }
}
