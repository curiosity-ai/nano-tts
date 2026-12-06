using System.Collections.Concurrent;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace NanoTts.Numerics;

/// <summary>
/// Complex FFT of any length on interleaved (re, im) data. Lengths whose prime factors are all at most
/// <see cref="MaxRadix"/> run as a mixed-radix Stockham autosort FFT (radix 4, 2, 3 butterflies and a generic one for
/// other primes); other lengths use Bluestein's algorithm over a power-of-two FFT. Plans are immutable and thread-safe;
/// <see cref="Get"/> caches them per length.
/// </summary>
internal sealed class Fft<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    public const int MaxRadix = 64;
    private static readonly ConcurrentDictionary<int, Fft<T>> Cache = new();

    public static Fft<T> Get(int n)
    {
        if (Cache.TryGetValue(n, out var f)) return f;
        if (Cache.Count > 256) Cache.Clear(); // lengths of whole sentences vary: keep the cache bounded
        return Cache.GetOrAdd(n, static n => new Fft<T>(n));
    }

    private readonly int[] _radix = [];
    private readonly T[][] _twiddles = [];   // per stage: [L_prev][p-1] complex
    private readonly T[][] _roots = [];      // per stage, generic radix only: ω_p^k, k < p
    private readonly Bluestein? _bluestein;

    public int Length { get; }

    /// <summary>Scratch (in T) that <see cref="Forward"/> needs.</summary>
    public int ScratchLength => _bluestein is null ? 2 * Length : _bluestein.ScratchLength;

    private Fft(int n)
    {
        if (n < 1) throw new ArgumentOutOfRangeException(nameof(n));
        Length = n;
        var radix = Factor(n);
        if (radix is null)
        {
            _bluestein = new Bluestein(n);
            return;
        }
        _radix = radix;
        _twiddles = new T[radix.Length][];
        _roots = new T[radix.Length][];
        int lPrev = 1;
        for (int s = 0; s < radix.Length; s++)
        {
            int p = radix[s], ls = lPrev * p;
            var tw = new T[2 * lPrev * (p - 1)];
            for (int j = 0; j < lPrev; j++)
                for (int q = 1; q < p; q++)
                {
                    double a = -2 * Math.PI * ((long)j * q % ls) / ls;
                    tw[2 * (j * (p - 1) + q - 1)] = T.CreateTruncating(Math.Cos(a));
                    tw[2 * (j * (p - 1) + q - 1) + 1] = T.CreateTruncating(Math.Sin(a));
                }
            _twiddles[s] = tw;
            if (p != 2 && p != 3 && p != 4)
            {
                var r = new T[2 * p];
                for (int k = 0; k < p; k++)
                {
                    double a = -2 * Math.PI * k / p;
                    r[2 * k] = T.CreateTruncating(Math.Cos(a));
                    r[2 * k + 1] = T.CreateTruncating(Math.Sin(a));
                }
                _roots[s] = r;
            }
            lPrev = ls;
        }
    }

    /// <summary>The smallest 2^a 3^b 5^c ≥ n (Bluestein's convolution length).</summary>
    internal static int Smooth(int n)
    {
        long best = (long)BitOperations.RoundUpToPowerOf2((uint)n);
        for (long p5 = 1; p5 < best; p5 *= 5)
            for (long p3 = p5; p3 < best; p3 *= 3)
            {
                long v = p3;
                while (v < n) v *= 2;
                if (v < best) best = v;
            }
        return (int)best;
    }

    private static int[]? Factor(int n)
    {
        var f = new List<int>();
        while (n % 4 == 0) { f.Add(4); n /= 4; }
        while (n % 2 == 0) { f.Add(2); n /= 2; }
        for (int p = 3; p <= MaxRadix && n > 1; p += 2)
            while (n % p == 0) { f.Add(p); n /= p; }
        return n == 1 ? f.ToArray() : null;
    }

    /// <summary>In-place forward DFT (e^{-2πi kn/N}, unnormalised) of data[2N].</summary>
    public void Forward(Span<T> data, Span<T> scratch)
    {
        if (_bluestein is not null) { _bluestein.Transform(data, scratch); return; }
        if (Length == 1) return;
        Span<T> x = data, y = scratch[..(2 * Length)];
        int lPrev = 1, n = Length;
        for (int s = 0; s < _radix.Length; s++)
        {
            int p = _radix[s], ls = lPrev * p, r = n / ls;
            switch (p)
            {
                case 2: Radix2(x, y, r, lPrev, _twiddles[s]); break;
                case 3: Radix3(x, y, r, lPrev, _twiddles[s]); break;
                case 4: Radix4(x, y, r, lPrev, _twiddles[s]); break;
                default: RadixGeneric(x, y, r, lPrev, p, _twiddles[s], _roots[s]); break;
            }
            var t = x; x = y; y = t;
            lPrev = ls;
        }
        if (_radix.Length % 2 == 1) x.CopyTo(data);
    }

    /// <summary>In-place inverse DFT (e^{+2πi kn/N}, unnormalised).</summary>
    public void Inverse(Span<T> data, Span<T> scratch)
    {
        for (int i = 1; i < data.Length; i += 2) data[i] = -data[i];
        Forward(data, scratch);
        for (int i = 1; i < data.Length; i += 2) data[i] = -data[i];
    }

    // Stockham step: x viewed as [p][r][lPrev] (index (q*r + k)*lPrev + j), y as [r][p][lPrev].
    private static void Radix2(ReadOnlySpan<T> x, Span<T> y, int r, int l, ReadOnlySpan<T> tw)
    {
        for (int k = 0; k < r; k++)
            for (int j = 0; j < l; j++)
            {
                int i0 = 2 * (k * l + j), i1 = 2 * ((r + k) * l + j);
                T ar = x[i0], ai = x[i0 + 1];
                T wr = tw[2 * j], wi = tw[2 * j + 1];
                T br = x[i1] * wr - x[i1 + 1] * wi, bi = x[i1] * wi + x[i1 + 1] * wr;
                int o = 2 * (k * 2 * l + j);
                y[o] = ar + br; y[o + 1] = ai + bi;
                y[o + 2 * l] = ar - br; y[o + 2 * l + 1] = ai - bi;
            }
    }

    private static void Radix3(ReadOnlySpan<T> x, Span<T> y, int r, int l, ReadOnlySpan<T> tw)
    {
        T c = T.CreateTruncating(-0.5), s = T.CreateTruncating(-0.86602540378443864676);
        for (int k = 0; k < r; k++)
            for (int j = 0; j < l; j++)
            {
                int i0 = 2 * (k * l + j), i1 = 2 * ((r + k) * l + j), i2 = 2 * ((2 * r + k) * l + j);
                T ar = x[i0], ai = x[i0 + 1];
                Mul(x[i1], x[i1 + 1], tw[4 * j], tw[4 * j + 1], out T br, out T bi);
                Mul(x[i2], x[i2 + 1], tw[4 * j + 2], tw[4 * j + 3], out T cr, out T ci);
                T sr = br + cr, si = bi + ci, dr = br - cr, di = bi - ci;
                T mr = ar + c * sr, mi = ai + c * si;
                int o = 2 * (k * 3 * l + j);
                y[o] = ar + sr; y[o + 1] = ai + si;
                // ω3 = c + i s (forward): y1 = a + ω b + ω² c = m + i s (b - c); y2 = m - i s (b - c)
                y[o + 2 * l] = mr - s * di; y[o + 2 * l + 1] = mi + s * dr;
                y[o + 4 * l] = mr + s * di; y[o + 4 * l + 1] = mi - s * dr;
            }
    }

    private static void Radix4(ReadOnlySpan<T> x, Span<T> y, int r, int l, ReadOnlySpan<T> tw)
    {
        for (int k = 0; k < r; k++)
            for (int j = 0; j < l; j++)
            {
                int i0 = 2 * (k * l + j), i1 = 2 * ((r + k) * l + j), i2 = 2 * ((2 * r + k) * l + j), i3 = 2 * ((3 * r + k) * l + j);
                T ar = x[i0], ai = x[i0 + 1];
                Mul(x[i1], x[i1 + 1], tw[6 * j], tw[6 * j + 1], out T br, out T bi);
                Mul(x[i2], x[i2 + 1], tw[6 * j + 2], tw[6 * j + 3], out T cr, out T ci);
                Mul(x[i3], x[i3 + 1], tw[6 * j + 4], tw[6 * j + 5], out T dr, out T di);
                T t0r = ar + cr, t0i = ai + ci, t1r = ar - cr, t1i = ai - ci;
                T t2r = br + dr, t2i = bi + di, t3r = br - dr, t3i = bi - di;
                int o = 2 * (k * 4 * l + j);
                y[o] = t0r + t2r; y[o + 1] = t0i + t2i;
                y[o + 2 * l] = t1r + t3i; y[o + 2 * l + 1] = t1i - t3r;          // a - i b - c + i d
                y[o + 4 * l] = t0r - t2r; y[o + 4 * l + 1] = t0i - t2i;
                y[o + 6 * l] = t1r - t3i; y[o + 6 * l + 1] = t1i + t3r;          // a + i b - c - i d
            }
    }

    private static void RadixGeneric(ReadOnlySpan<T> x, Span<T> y, int r, int l, int p, ReadOnlySpan<T> tw, ReadOnlySpan<T> roots)
    {
        Span<T> a = stackalloc T[2 * p];
        for (int k = 0; k < r; k++)
            for (int j = 0; j < l; j++)
            {
                a[0] = x[2 * (k * l + j)]; a[1] = x[2 * (k * l + j) + 1];
                for (int q = 1; q < p; q++)
                {
                    int i = 2 * ((q * r + k) * l + j), t = 2 * (j * (p - 1) + q - 1);
                    Mul(x[i], x[i + 1], tw[t], tw[t + 1], out a[2 * q], out a[2 * q + 1]);
                }
                int o = 2 * (k * p * l + j);
                for (int q = 0; q < p; q++)
                {
                    T sr = T.Zero, si = T.Zero;
                    int w = 0;
                    for (int t = 0; t < p; t++)
                    {
                        T rr = roots[2 * w], ri = roots[2 * w + 1];
                        sr += a[2 * t] * rr - a[2 * t + 1] * ri;
                        si += a[2 * t] * ri + a[2 * t + 1] * rr;
                        w += q; if (w >= p) w -= p;
                    }
                    y[o + 2 * q * l] = sr; y[o + 2 * q * l + 1] = si;
                }
            }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Mul(T ar, T ai, T br, T bi, out T cr, out T ci)
    {
        cr = ar * br - ai * bi;
        ci = ar * bi + ai * br;
    }

    /// <summary>Bluestein's chirp-z: a length-N DFT as a circular convolution of 5-smooth length M ≥ 2N - 1.</summary>
    private sealed class Bluestein
    {
        private readonly int _n, _m;
        private readonly T[] _chirp;   // exp(-iπ k²/N), k < N
        private readonly T[] _filter;  // FFT_M of conj(chirp), wrapped
        private readonly Fft<T> _inner;

        public Bluestein(int n)
        {
            _n = n;
            _m = Smooth(2 * n - 1);
            _inner = Get(_m);
            _chirp = new T[2 * n];
            for (int k = 0; k < n; k++)
            {
                long kk = (long)k * k % (2L * n);
                double a = -Math.PI * kk / n;
                _chirp[2 * k] = T.CreateTruncating(Math.Cos(a));
                _chirp[2 * k + 1] = T.CreateTruncating(Math.Sin(a));
            }
            _filter = new T[2 * _m];
            _filter[0] = _chirp[0]; _filter[1] = -_chirp[1];
            for (int k = 1; k < n; k++)
            {
                _filter[2 * k] = _filter[2 * (_m - k)] = _chirp[2 * k];
                _filter[2 * k + 1] = _filter[2 * (_m - k) + 1] = -_chirp[2 * k + 1];
            }
            _inner.Forward(_filter, new T[2 * _m]);
        }

        public int ScratchLength => 4 * _m;

        public void Transform(Span<T> data, Span<T> scratch)
        {
            var a = scratch[..(2 * _m)];
            var s = scratch.Slice(2 * _m, 2 * _m);
            a.Clear();
            for (int k = 0; k < _n; k++)
                Mul(data[2 * k], data[2 * k + 1], _chirp[2 * k], _chirp[2 * k + 1], out a[2 * k], out a[2 * k + 1]);
            _inner.Forward(a, s);
            for (int k = 0; k < _m; k++)
            {
                Mul(a[2 * k], a[2 * k + 1], _filter[2 * k], _filter[2 * k + 1], out T r, out T i);
                a[2 * k] = r; a[2 * k + 1] = i;
            }
            _inner.Inverse(a, s);
            T scale = T.One / T.CreateTruncating(_m);
            for (int k = 0; k < _n; k++)
            {
                Mul(a[2 * k], a[2 * k + 1], _chirp[2 * k], _chirp[2 * k + 1], out T r, out T i);
                data[2 * k] = r * scale; data[2 * k + 1] = i * scale;
            }
        }
    }
}

/// <summary>Real FFT of even length N through a complex FFT of N/2 (numpy's rfft / irfft conventions).</summary>
internal sealed class RealFft<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    private static readonly ConcurrentDictionary<int, RealFft<T>> Cache = new();

    public static RealFft<T> Get(int n)
    {
        if (Cache.TryGetValue(n, out var f)) return f;
        if (Cache.Count > 256) Cache.Clear();
        return Cache.GetOrAdd(n, static n => new RealFft<T>(n));
    }

    private readonly Fft<T> _half;
    private readonly T[] _w; // e^{-2πik/N}, k ≤ N/2

    public int Length { get; }
    public int Bins => Length / 2 + 1;

    /// <summary>Scratch (in T) that <see cref="Forward"/> and <see cref="Inverse"/> need.</summary>
    public int ScratchLength => Length + 2 + _half.ScratchLength;

    private RealFft(int n)
    {
        if (n < 2 || n % 2 != 0) throw new ArgumentException("RealFft needs an even length.", nameof(n));
        Length = n;
        _half = Fft<T>.Get(n / 2);
        _w = new T[n + 2];
        for (int k = 0; k <= n / 2; k++)
        {
            double a = -2 * Math.PI * k / n;
            _w[2 * k] = T.CreateTruncating(Math.Cos(a));
            _w[2 * k + 1] = T.CreateTruncating(Math.Sin(a));
        }
    }

    /// <summary>x[N] → spectrum[2 (N/2 + 1)] interleaved (unnormalised, as numpy.fft.rfft).</summary>
    public void Forward(ReadOnlySpan<T> x, Span<T> spectrum, Span<T> scratch)
    {
        int h = Length / 2;
        var z = scratch[..Length];
        x[..Length].CopyTo(z);
        _half.Forward(z, scratch[(Length + 2)..]);
        T half = T.CreateTruncating(0.5);
        for (int k = 0; k <= h / 2; k++)
        {
            int k1 = k == 0 ? 0 : k, k2 = (h - k) % h;
            T zr = z[2 * k1], zi = z[2 * k1 + 1], cr = z[2 * k2], ci = -z[2 * k2 + 1];
            // E = (Z_k + conj Z_{h-k}) / 2, O = -i (Z_k - conj Z_{h-k}) / 2
            T er = (zr + cr) * half, ei = (zi + ci) * half;
            T or = (zi - ci) * half, oi = -(zr - cr) * half;
            T wr = _w[2 * k], wi = _w[2 * k + 1];
            spectrum[2 * k] = er + or * wr - oi * wi;
            spectrum[2 * k + 1] = ei + or * wi + oi * wr;
            // the mirror bin h - k: E' = conj E, O' = conj O
            int m = h - k;
            if (m != k)
            {
                T wr2 = _w[2 * m], wi2 = _w[2 * m + 1];
                spectrum[2 * m] = er + or * wr2 + oi * wi2;
                spectrum[2 * m + 1] = -ei + or * wi2 - oi * wr2;
            }
        }
        // Nyquist: X_{N/2} = E_0 - O_0
        T r0 = z[0], i0 = z[1];
        spectrum[2 * h] = r0 - i0;
        spectrum[2 * h + 1] = T.Zero;
        spectrum[1] = T.Zero;
        spectrum[0] = r0 + i0;
    }

    /// <summary>spectrum[2 (N/2 + 1)] → x[N] with the 1/N normalisation (numpy.fft.irfft). The imaginary parts of the
    /// DC and Nyquist bins are ignored.</summary>
    public void Inverse(ReadOnlySpan<T> spectrum, Span<T> x, Span<T> scratch)
    {
        int h = Length / 2;
        var z = scratch[..Length];
        T half = T.CreateTruncating(0.5);
        for (int k = 0; k < h; k++)
        {
            int m = h - k;
            T xr = spectrum[2 * k], xi = k == 0 ? T.Zero : spectrum[2 * k + 1];
            T yr = spectrum[2 * m], yi = m == h ? T.Zero : -spectrum[2 * m + 1]; // conj X_{h-k}
            T er = (xr + yr) * half, ei = (xi + yi) * half;
            T dr = (xr - yr) * half, di = (xi - yi) * half;
            // O = D e^{+2πik/N} = D conj(w_k)
            T wr = _w[2 * k], wi = -_w[2 * k + 1];
            T or = dr * wr - di * wi, oi = dr * wi + di * wr;
            z[2 * k] = er - oi;
            z[2 * k + 1] = ei + or;
        }
        _half.Inverse(z, scratch[(Length + 2)..]);
        T scale = T.One / T.CreateTruncating(h);
        for (int i = 0; i < Length; i++) x[i] = z[i] * scale;
    }
}
