using System.Numerics.Tensors;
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
    public int StftFrames(int frames) => 2 * frames + 1;

    /// <summary>The whole renderer: mapper output m [F, 512], F0 and energy [F] → audio [F * 300].</summary>
    public void Forward(ReadOnlySpan<float> m, ReadOnlySpan<float> f0, ReadOnlySpan<float> energy, ReadOnlySpan<float> style, ulong seed,
        Span<float> audio, Tracer? trace = null)
    {
        int F = f0.Length, L = F * SamplesPerFrame, T = StftFrames(F), hb = Harmonic.Bins;
        int Q = Noise.Frames(L), nb = Noise.Bins;
        using var f0b = new Pooled<float>(F);
        Bend(m, f0, f0b.Span, trace);

        using var pulse = new Pooled<float>(L);
        using var noise = new Pooled<float>(L);
        using var creak = new Pooled<float>(L);
        Excitation(f0b.Span, seed, pulse.Span, noise.Span, creak.Span, trace);

        using var hr = new Pooled<float>(T * hb);
        using var hi = new Pooled<float>(T * hb);
        using var cr = new Pooled<float>(T * hb);
        using var ci = new Pooled<float>(T * hb);
        using var nr = new Pooled<float>(Q * nb);
        using var ni = new Pooled<float>(Q * nb);
        Harmonic.Forward(pulse.Span, hr.Span, hi.Span);
        Harmonic.Forward(creak.Span, cr.Span, ci.Span);
        Noise.Forward(noise.Span, nr.Span, ni.Span, 0.1f);
        trace?.Invoke("ren.Hr", hr.Span); trace?.Invoke("ren.Hi", hi.Span);
        trace?.Invoke("ren.Cr", cr.Span); trace?.Invoke("ren.Ci", ci.Span);
        trace?.Invoke("ren.Nr", nr.Span); trace?.Invoke("ren.Ni", ni.Span);

        using var logmag = new Pooled<float>(T * hb);
        LogMagnitude(hr.Span, hi.Span, logmag.Span);
        trace?.Invoke("ren.logmag", logmag.Span);
        TensorPrimitives.Add(hr.Span, cr.Span, hr.Span);
        TensorPrimitives.Add(hi.Span, ci.Span, hi.Span);

        using var head = new Pooled<float>(T * HeadDim);
        Network(m, f0b.Span, energy, logmag.Span, style, head.Span, trace);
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
        int L = f0.Length * SamplesPerFrame;
        using var f = new Pooled<float>(L);
        Upsample(f0, f.Span);
        trace?.Invoke("ren.f0_up", f.Span);
        double phase = 0;
        const float nyquist = SampleRate / 2f;
        for (int i = 0; i < L; i++)
        {
            float fi = f[i];
            bool voiced = fi > 10f;
            float fv = voiced ? fi : 100f;
            phase += (double)fv / SampleRate;
            float theta = (float)(2 * Math.PI * (phase - Math.Floor(phase)));
            float k = Math.Clamp(MathF.Floor(1f / fv * nyquist), 1f, 240f);
            pulse[i] = voiced ? Dirichlet(theta, k) * 0.1f : 0f;
        }
        trace?.Invoke("ren.pulse", pulse[..L]);

        new TorchRandom(seed).Normal(noise[..L]);
        trace?.Invoke("ren.noise", noise[..L]);

        if (_c.Creak <= 0) { creak[..L].Clear(); return; }
        using var jitter = new Pooled<float>(L);
        CreakJitter(jitter.Span);
        trace?.Invoke("ren.jitter", jitter.Span);
        double ss = 0;
        foreach (var v in jitter.Span) ss += (double)v * v;
        float rms = (float)Math.Sqrt(ss / L);
        float denom = rms + 1e-9f;
        phase = 0;
        for (int i = 0; i < L; i++)
        {
            bool un = f[i] <= 10f;
            float cents = jitter[i] * 300f / denom;
            float fc = _c.Creak * float.Exp2(cents / 1200f);
            phase += (double)(un ? fc : 0f) / SampleRate;
            if (!un) { creak[i] = 0f; continue; }
            float theta = (float)(2 * Math.PI * (phase - Math.Floor(phase)));
            float k = Math.Clamp(MathF.Floor(1f / fc * _c.CreakHi), 1f, 240f);
            creak[i] = Dirichlet(theta, k) * 0.1f;
        }
        trace?.Invoke("ren.creak", creak[..L]);
    }

    /// <summary>creak_jitter: torch.randn(L) seeded with 1, low-passed to 25 Hz through rfft / irfft.</summary>
    public static void CreakJitter(Span<float> x, double bandwidth = 25.0)
    {
        int L = x.Length;
        new TorchRandom(1).Normal(x);
        var fft = RealFft<double>.Get(L);
        using var d = new Pooled<double>(L);
        using var spec = new Pooled<double>(2 * fft.Bins);
        using var scratch = new Pooled<double>(fft.ScratchLength);
        for (int i = 0; i < L; i++) d[i] = x[i];
        fft.Forward(d.Span, spec.Span, scratch.Span);
        int keep = (int)(bandwidth * L / SampleRate) + 1;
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
        int F = f0.Length, T = StftFrames(F), d = _dim, hb = Harmonic.Bins;
        using var pm = new Pooled<float>(F * d);
        _inpFeat.Forward(m, pm.Span, F);
        using var x = new Pooled<float>(T * d);
        TensorPrimitives.Multiply(logmag[..(T * hb)], 0.25f, logmag[..(T * hb)]);
        _inpLog.Forward(logmag, x.Span, T);

        // prosody at 80/s, then linearly stretched onto the T STFT frames (PyTorch's index arithmetic)
        using var pros = new Pooled<float>(F * 3);
        for (int i = 0; i < F; i++) Mapper.ProsodyFeatures(f0[i], energy[i], pros.Span.Slice(3 * i, 3));
        float scale = (float)F / T;
        Span<float> p = stackalloc float[3];
        for (int t = 0; t < T; t++)
        {
            int near = Math.Min((int)MathF.Floor(t * scale), F - 1);
            float src = scale * (t + 0.5f) - 0.5f;
            if (src < 0) src = 0;
            int i0 = Math.Min((int)MathF.Floor(src), F - 1);
            float l1 = Math.Min(Math.Max(src - i0, 0f), 1f);
            int i1 = i0 + (i0 < F - 1 ? 1 : 0);
            for (int j = 0; j < 3; j++) p[j] = pros[3 * i0 + j] * (1f - l1) + pros[3 * i1 + j] * l1;
            var row = x.Span.Slice(t * d, d);
            TensorPrimitives.Add(row, pm.Span.Slice(near * d, d), row);
            for (int o = 0; o < d; o++) row[o] += _inpPros[o * 3] * p[0] + _inpPros[o * 3 + 1] * p[1] + _inpPros[o * 3 + 2] * p[2];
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

    /// <summary>The gains and rotations of the head applied to the excitation spectra, the noise post-filter, and the
    /// two inverse STFTs. hr/hi: pulse + creak spectra [T, 301] (modified in place); nr/ni: noise spectra [Q, 61]
    /// (modified in place); head is modified in place.</summary>
    public void Synthesize(Span<float> head, Span<float> hr, Span<float> hi, Span<float> nr, Span<float> ni, int frames, Span<float> audio, Tracer? trace = null)
    {
        int T = StftFrames(frames), L = frames * SamplesPerFrame, hb = Harmonic.Bins, nb = Noise.Bins, H = HeadDim;
        int Q = Noise.Frames(L);
        int i0 = (int)(2000L * Harmonic.N / SampleRate);
        if (_c.HarmFSmooth > 1) Ops.PoolColumns(head, T, H, i0, hb - i0, _c.HarmFSmooth);
        for (int t = 0; t < T; t++)
        {
            var row = head.Slice(t * H, H);
            var r = hr.Slice(t * hb, hb);
            var m = hi.Slice(t * hb, hb);
            for (int k = 0; k < hb; k++)
            {
                float gh = MathF.Exp(MathF.Min(row[k], 8f) - 3f) / _hScale;
                float c = MathF.Cos(row[hb + k]), s = MathF.Sin(row[hb + k]);
                float a = r[k], b = m[k];
                r[k] = gh * (a * c - b * s);
                m[k] = gh * (a * s + b * c);
            }
        }

        // noise gains: [T, sub, 61] laid out as sub-steps in time, offset by sub/2
        using var lg = new Pooled<float>(Q * nb);
        for (int q = 0; q < Q; q++)
        {
            int u = q + _sub / 2, t = u / _sub, j = u % _sub;
            var src = head.Slice(t * H + 2 * hb + j * nb, nb);
            var dst = lg.Span.Slice(q * nb, nb);
            for (int k = 0; k < nb; k++) dst[k] = MathF.Exp(MathF.Min(src[k], 8f) - 3f) / _nScale;
        }
        if (_c.NoiseSharpen is { Length: 4 } sh)
        {
            float alpha = sh[0], lo = sh[1];
            int width = (int)sh[2], fr = (int)sh[3];
            var g = lg.Span;
            for (int i = 0; i < g.Length; i++) g[i] = MathF.Log(g[i] + 1e-12f);
            using var dd = new Pooled<float>(Q * nb);
            g.CopyTo(dd.Span);
            Ops.PoolColumns(dd.Span, Q, nb, 0, nb, width);
            TensorPrimitives.Subtract(g, dd.Span, dd.Span);       // d = lg - pool_freq(lg)
            using var dp = new Pooled<float>(Q * nb);
            if (fr > 1) Ops.PoolRows(dd.Span, dp.Span, Q, nb, fr); else dd.Span.CopyTo(dp.Span);
            int on = 0;
            while (on < nb && on * SampleRate / (float)Noise.N < lo) on++;
            for (int q = 0; q < Q; q++)
                for (int k = 0; k < nb; k++)
                {
                    int i = q * nb + k;
                    g[i] = MathF.Exp(g[i] + (k >= on ? (alpha - 1f) * dp[i] : 0f));
                }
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
