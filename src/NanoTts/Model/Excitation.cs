using NanoTts.Numerics;

namespace NanoTts.Model;

/// <summary>
/// A sentence's excitation: breath noise, the creak's frequency curve, and the pulse and creak trains, which
/// <see cref="Advance"/> extends in order (each sample's phase is the running sum over the whole sentence, as the
/// reference sums it). Buffers come from the array pool and go back on <see cref="Dispose"/>. A struct (no allocation):
/// keep it in a mutable location and pass it by reference.
/// </summary>
internal struct Excitation : IDisposable
{
    private const float Nyquist = Renderer.SampleRate / 2f;
    private Pooled<float> _up, _noise, _fc, _pulse, _creak;
    private bool _hasCreak;
    private float _creakHi;
    private double _pulsePhase, _creakPhase;

    public Excitation(int length, bool creak, float creakRate, float creakHi)
    {
        Length = length;
        _hasCreak = creak;
        _creakHi = creakHi;
        _up = new Pooled<float>(length);
        _noise = new Pooled<float>(length);
        _fc = new Pooled<float>(creak ? length : 0);
        _pulse = new Pooled<float>(length);
        _creak = new Pooled<float>(length, clear: !creak);
    }

    public int Length { get; private set; }
    /// <summary>Samples of the pulse and creak trains produced so far.</summary>
    public int Done { get; private set; }

    public readonly Span<float> Up => _up.Span;
    public readonly Span<float> Noise => _noise.Span;
    public readonly Span<float> Fc => _fc.Span;
    public readonly Span<float> Pulse => _pulse.Span;
    public readonly Span<float> Creak => _creak.Span;

    /// <summary>Produces the pulse and creak trains up to sample <paramref name="end"/>.</summary>
    public void Advance(int end)
    {
        end = Math.Min(end, Length);
        if (end <= Done) return;
        const int C = 1024;
        Span<float> theta = stackalloc float[C];
        Span<float> harmonics = stackalloc float[C];
        Span<float> gate = stackalloc float[C];
        var f = Up;
        for (int i0 = Done; i0 < end; i0 += C)
        {
            int n = Math.Min(C, end - i0);
            double phase = _pulsePhase;
            for (int j = 0; j < n; j++)
            {
                float fi = f[i0 + j];
                bool voiced = fi > 10f;
                float fv = voiced ? fi : 100f;
                phase += (double)fv / Renderer.SampleRate;
                theta[j] = (float)(2 * Math.PI * (phase - Math.Floor(phase)));
                harmonics[j] = Math.Clamp(MathF.Floor(1f / fv * Nyquist), 1f, 240f);
                gate[j] = voiced ? 0.1f : 0f;
            }
            _pulsePhase = phase;
            Renderer.Dirichlet(theta[..n], harmonics[..n], gate[..n], Pulse.Slice(i0, n));

            if (!_hasCreak) continue;
            var fcs = Fc;
            phase = _creakPhase;
            for (int j = 0; j < n; j++)
            {
                bool un = f[i0 + j] <= 10f;
                float fc = fcs[i0 + j];
                phase += (double)(un ? fc : 0f) / Renderer.SampleRate;
                theta[j] = (float)(2 * Math.PI * (phase - Math.Floor(phase)));
                harmonics[j] = Math.Clamp(MathF.Floor(1f / fc * _creakHi), 1f, 240f);
                gate[j] = un ? 0.1f : 0f;
            }
            _creakPhase = phase;
            Renderer.Dirichlet(theta[..n], harmonics[..n], gate[..n], Creak.Slice(i0, n));
        }
        Done = end;
    }

    public void Dispose()
    {
        _up.Dispose(); _noise.Dispose(); _fc.Dispose(); _pulse.Dispose(); _creak.Dispose();
    }
}
