using System.Collections.Concurrent;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NanoTts.Numerics;

/// <summary>
/// <see cref="Vector{T}.Count"/> complex FFTs of one length at once, one per SIMD lane: the data are split into real
/// and imaginary planes of n vectors (element i of transform j at <c>plane[i][j]</c>), so every butterfly is plain
/// vector arithmetic with no shuffles. Mixed-radix Stockham (radix 4, 2, 3, 5 butterflies, a generic one for primes up
/// to <see cref="Fft{T}.MaxRadix"/>) or Bluestein's algorithm for lengths with a larger prime factor. Thread-safe.
/// </summary>
internal sealed class BatchFft<T> where T : unmanaged, IFloatingPointIeee754<T>
{
    private static readonly ConcurrentDictionary<int, BatchFft<T>> Cache = new();

    public static BatchFft<T> Get(int n)
    {
        if (Cache.TryGetValue(n, out var f)) return f;
        if (Cache.Count > 256) Cache.Clear();
        return Cache.GetOrAdd(n, static n => new BatchFft<T>(n));
    }

    /// <summary>Transforms per call (the SIMD width).</summary>
    public static int Lanes => Vector<T>.Count;

    private readonly int[] _radix = [];
    private readonly T[][] _twr = [], _twi = [];   // per stage: [lPrev][p - 1]
    private readonly T[][] _rootR = [], _rootI = []; // generic radix: ω_p^k
    private readonly Bluestein? _bluestein;

    public int Length { get; }

    /// <summary>Scratch vectors <see cref="Forward"/> needs.</summary>
    public int ScratchLength => _bluestein?.ScratchLength ?? 2 * Length;

    private BatchFft(int n)
    {
        if (n < 1) throw new ArgumentOutOfRangeException(nameof(n));
        Length = n;
        var radix = Factor(n);
        if (radix is null) { _bluestein = new Bluestein(n); return; }
        _radix = radix;
        int stages = radix.Length;
        _twr = new T[stages][]; _twi = new T[stages][];
        _rootR = new T[stages][]; _rootI = new T[stages][];
        int lPrev = 1;
        for (int s = 0; s < stages; s++)
        {
            int p = radix[s], ls = lPrev * p;
            var tr = new T[lPrev * (p - 1)];
            var ti = new T[lPrev * (p - 1)];
            for (int j = 0; j < lPrev; j++)
                for (int q = 1; q < p; q++)
                {
                    double a = -2 * Math.PI * ((long)j * q % ls) / ls;
                    tr[j * (p - 1) + q - 1] = T.CreateTruncating(Math.Cos(a));
                    ti[j * (p - 1) + q - 1] = T.CreateTruncating(Math.Sin(a));
                }
            _twr[s] = tr; _twi[s] = ti;
            if (p > 5)
            {
                _rootR[s] = new T[p]; _rootI[s] = new T[p];
                for (int k = 0; k < p; k++)
                {
                    _rootR[s][k] = T.CreateTruncating(Math.Cos(-2 * Math.PI * k / p));
                    _rootI[s][k] = T.CreateTruncating(Math.Sin(-2 * Math.PI * k / p));
                }
            }
            lPrev = ls;
        }
    }

    private static int[]? Factor(int n)
    {
        var f = new List<int>();
        while (n % 4 == 0) { f.Add(4); n /= 4; }
        while (n % 2 == 0) { f.Add(2); n /= 2; }
        for (int p = 3; p <= Fft<T>.MaxRadix && n > 1; p += 2)
            while (n % p == 0) { f.Add(p); n /= p; }
        return n == 1 ? f.ToArray() : null;
    }

    /// <summary>In-place forward DFT (e^{-2πi kn/N}, unnormalised) of every lane of re, im [N vectors].</summary>
    public void Forward(Span<Vector<T>> re, Span<Vector<T>> im, Span<Vector<T>> scratch)
    {
        if (_bluestein is not null) { _bluestein.Transform(re, im, scratch); return; }
        int n = Length;
        if (n == 1) return;
        Span<Vector<T>> xr = re[..n], xi = im[..n], yr = scratch[..n], yi = scratch.Slice(n, n);
        int lPrev = 1;
        for (int s = 0; s < _radix.Length; s++)
        {
            int p = _radix[s], r = n / (lPrev * p);
            switch (p)
            {
                case 2: Radix2(xr, xi, yr, yi, r, lPrev, _twr[s], _twi[s]); break;
                case 3: Radix3(xr, xi, yr, yi, r, lPrev, _twr[s], _twi[s]); break;
                case 4: Radix4(xr, xi, yr, yi, r, lPrev, _twr[s], _twi[s]); break;
                case 5: Radix5(xr, xi, yr, yi, r, lPrev, _twr[s], _twi[s]); break;
                default: RadixGeneric(xr, xi, yr, yi, r, lPrev, p, _twr[s], _twi[s], _rootR[s], _rootI[s]); break;
            }
            var tr = xr; xr = yr; yr = tr;
            var ti = xi; xi = yi; yi = ti;
            lPrev *= p;
        }
        if (_radix.Length % 2 == 1) { xr.CopyTo(re); xi.CopyTo(im); }
    }

    /// <summary>In-place inverse DFT (e^{+2πi kn/N}, unnormalised): the forward transform with the planes swapped.</summary>
    public void Inverse(Span<Vector<T>> re, Span<Vector<T>> im, Span<Vector<T>> scratch) => Forward(im, re, scratch);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Twiddle(ref Vector<T> r, ref Vector<T> i, T wr, T wi)
    {
        var a = r;
        r = a * wr - i * wi;
        i = a * wi + i * wr;
    }

    // Stockham step: x as [p][r][l] (index (q r + k) l + j), y as [r][p][l].
    private static void Radix2(Span<Vector<T>> xr, Span<Vector<T>> xi, Span<Vector<T>> yr, Span<Vector<T>> yi, int r, int l, T[] twr, T[] twi)
    {
        for (int k = 0; k < r; k++)
        {
            int a0 = k * l, a1 = (r + k) * l, o = 2 * k * l;
            for (int j = 0; j < l; j++)
            {
                var ar = xr[a0 + j]; var ai = xi[a0 + j];
                var br = xr[a1 + j]; var bi = xi[a1 + j];
                if (j != 0) Twiddle(ref br, ref bi, twr[j], twi[j]);
                yr[o + j] = ar + br; yi[o + j] = ai + bi;
                yr[o + l + j] = ar - br; yi[o + l + j] = ai - bi;
            }
        }
    }

    private static void Radix3(Span<Vector<T>> xr, Span<Vector<T>> xi, Span<Vector<T>> yr, Span<Vector<T>> yi, int r, int l, T[] twr, T[] twi)
    {
        var c = new Vector<T>(T.CreateTruncating(-0.5));
        var s = new Vector<T>(T.CreateTruncating(-0.86602540378443864676));
        for (int k = 0; k < r; k++)
        {
            int a0 = k * l, a1 = (r + k) * l, a2 = (2 * r + k) * l, o = 3 * k * l;
            for (int j = 0; j < l; j++)
            {
                var ar = xr[a0 + j]; var ai = xi[a0 + j];
                var br = xr[a1 + j]; var bi = xi[a1 + j];
                var cr = xr[a2 + j]; var ci = xi[a2 + j];
                if (j != 0)
                {
                    Twiddle(ref br, ref bi, twr[2 * j], twi[2 * j]);
                    Twiddle(ref cr, ref ci, twr[2 * j + 1], twi[2 * j + 1]);
                }
                var sr = br + cr; var si = bi + ci; var dr = br - cr; var di = bi - ci;
                var mr = ar + c * sr; var mi = ai + c * si;
                yr[o + j] = ar + sr; yi[o + j] = ai + si;
                yr[o + l + j] = mr - s * di; yi[o + l + j] = mi + s * dr;
                yr[o + 2 * l + j] = mr + s * di; yi[o + 2 * l + j] = mi - s * dr;
            }
        }
    }

    private static void Radix4(Span<Vector<T>> xr, Span<Vector<T>> xi, Span<Vector<T>> yr, Span<Vector<T>> yi, int r, int l, T[] twr, T[] twi)
    {
        for (int k = 0; k < r; k++)
        {
            int a0 = k * l, a1 = (r + k) * l, a2 = (2 * r + k) * l, a3 = (3 * r + k) * l, o = 4 * k * l;
            for (int j = 0; j < l; j++)
            {
                var ar = xr[a0 + j]; var ai = xi[a0 + j];
                var br = xr[a1 + j]; var bi = xi[a1 + j];
                var cr = xr[a2 + j]; var ci = xi[a2 + j];
                var dr = xr[a3 + j]; var di = xi[a3 + j];
                if (j != 0)
                {
                    Twiddle(ref br, ref bi, twr[3 * j], twi[3 * j]);
                    Twiddle(ref cr, ref ci, twr[3 * j + 1], twi[3 * j + 1]);
                    Twiddle(ref dr, ref di, twr[3 * j + 2], twi[3 * j + 2]);
                }
                var t0r = ar + cr; var t0i = ai + ci; var t1r = ar - cr; var t1i = ai - ci;
                var t2r = br + dr; var t2i = bi + di; var t3r = br - dr; var t3i = bi - di;
                yr[o + j] = t0r + t2r; yi[o + j] = t0i + t2i;
                yr[o + l + j] = t1r + t3i; yi[o + l + j] = t1i - t3r;
                yr[o + 2 * l + j] = t0r - t2r; yi[o + 2 * l + j] = t0i - t2i;
                yr[o + 3 * l + j] = t1r - t3i; yi[o + 3 * l + j] = t1i + t3r;
            }
        }
    }

    private static void Radix5(Span<Vector<T>> xr, Span<Vector<T>> xi, Span<Vector<T>> yr, Span<Vector<T>> yi, int r, int l, T[] twr, T[] twi)
    {
        var c1 = new Vector<T>(T.CreateTruncating(Math.Cos(2 * Math.PI / 5)));
        var c2 = new Vector<T>(T.CreateTruncating(Math.Cos(4 * Math.PI / 5)));
        var s1 = new Vector<T>(T.CreateTruncating(Math.Sin(2 * Math.PI / 5)));
        var s2 = new Vector<T>(T.CreateTruncating(Math.Sin(4 * Math.PI / 5)));
        for (int k = 0; k < r; k++)
        {
            int a0 = k * l, a1 = (r + k) * l, a2 = (2 * r + k) * l, a3 = (3 * r + k) * l, a4 = (4 * r + k) * l, o = 5 * k * l;
            for (int j = 0; j < l; j++)
            {
                var x0r = xr[a0 + j]; var x0i = xi[a0 + j];
                var x1r = xr[a1 + j]; var x1i = xi[a1 + j];
                var x2r = xr[a2 + j]; var x2i = xi[a2 + j];
                var x3r = xr[a3 + j]; var x3i = xi[a3 + j];
                var x4r = xr[a4 + j]; var x4i = xi[a4 + j];
                if (j != 0)
                {
                    Twiddle(ref x1r, ref x1i, twr[4 * j], twi[4 * j]);
                    Twiddle(ref x2r, ref x2i, twr[4 * j + 1], twi[4 * j + 1]);
                    Twiddle(ref x3r, ref x3i, twr[4 * j + 2], twi[4 * j + 2]);
                    Twiddle(ref x4r, ref x4i, twr[4 * j + 3], twi[4 * j + 3]);
                }
                var t1r = x1r + x4r; var t1i = x1i + x4i; var t3r = x1r - x4r; var t3i = x1i - x4i;
                var t2r = x2r + x3r; var t2i = x2i + x3i; var t4r = x2r - x3r; var t4i = x2i - x3i;
                var m1r = x0r + c1 * t1r + c2 * t2r; var m1i = x0i + c1 * t1i + c2 * t2i;
                var m2r = x0r + c2 * t1r + c1 * t2r; var m2i = x0i + c2 * t1i + c1 * t2i;
                // u = s1 t3 + s2 t4, v = s2 t3 - s1 t4; y1 = m1 - i u, y4 = m1 + i u, y2 = m2 - i v, y3 = m2 + i v
                var ur = s1 * t3r + s2 * t4r; var ui = s1 * t3i + s2 * t4i;
                var vr = s2 * t3r - s1 * t4r; var vi = s2 * t3i - s1 * t4i;
                yr[o + j] = x0r + t1r + t2r; yi[o + j] = x0i + t1i + t2i;
                yr[o + l + j] = m1r + ui; yi[o + l + j] = m1i - ur;
                yr[o + 4 * l + j] = m1r - ui; yi[o + 4 * l + j] = m1i + ur;
                yr[o + 2 * l + j] = m2r + vi; yi[o + 2 * l + j] = m2i - vr;
                yr[o + 3 * l + j] = m2r - vi; yi[o + 3 * l + j] = m2i + vr;
            }
        }
    }

    private static void RadixGeneric(Span<Vector<T>> xr, Span<Vector<T>> xi, Span<Vector<T>> yr, Span<Vector<T>> yi,
        int r, int l, int p, T[] twr, T[] twi, T[] rootR, T[] rootI)
    {
        Span<Vector<T>> ar = stackalloc Vector<T>[p];
        Span<Vector<T>> ai = stackalloc Vector<T>[p];
        for (int k = 0; k < r; k++)
            for (int j = 0; j < l; j++)
            {
                for (int q = 0; q < p; q++)
                {
                    int i = (q * r + k) * l + j;
                    ar[q] = xr[i]; ai[q] = xi[i];
                    if (q != 0 && j != 0) Twiddle(ref ar[q], ref ai[q], twr[j * (p - 1) + q - 1], twi[j * (p - 1) + q - 1]);
                }
                int o = k * p * l + j;
                for (int q = 0; q < p; q++)
                {
                    Vector<T> sr = ar[0], si = ai[0];
                    int w = 0;
                    for (int t = 1; t < p; t++)
                    {
                        w += q; if (w >= p) w -= p;
                        T rr = rootR[w], ri = rootI[w];
                        sr += ar[t] * rr - ai[t] * ri;
                        si += ar[t] * ri + ai[t] * rr;
                    }
                    yr[o + q * l] = sr; yi[o + q * l] = si;
                }
            }
    }

    /// <summary>Bluestein's chirp-z on the lanes: a length-N DFT as a circular convolution of 5-smooth length M.</summary>
    private sealed class Bluestein
    {
        private readonly int _n, _m;
        private readonly T[] _cr, _ci;          // exp(-iπ k²/N)
        private readonly Vector<T>[] _fr, _fi;  // FFT_M of the wrapped conjugate chirp, divided by M
        private readonly BatchFft<T> _inner;

        public Bluestein(int n)
        {
            _n = n;
            _m = Fft<T>.Smooth(2 * n - 1);
            _inner = Get(_m);
            _cr = new T[n]; _ci = new T[n];
            for (int k = 0; k < n; k++)
            {
                long kk = (long)k * k % (2L * n);
                double a = -Math.PI * kk / n;
                _cr[k] = T.CreateTruncating(Math.Cos(a));
                _ci[k] = T.CreateTruncating(Math.Sin(a));
            }
            _fr = new Vector<T>[_m]; _fi = new Vector<T>[_m];
            var inv = T.One / T.CreateTruncating(_m);
            _fr[0] = new Vector<T>(_cr[0] * inv); _fi[0] = new Vector<T>(-_ci[0] * inv);
            for (int k = 1; k < n; k++)
            {
                _fr[k] = _fr[_m - k] = new Vector<T>(_cr[k] * inv);
                _fi[k] = _fi[_m - k] = new Vector<T>(-_ci[k] * inv);
            }
            _inner.Forward(_fr, _fi, new Vector<T>[_inner.ScratchLength]);
        }

        public int ScratchLength => 2 * _m + _inner.ScratchLength;

        public void Transform(Span<Vector<T>> re, Span<Vector<T>> im, Span<Vector<T>> scratch)
        {
            var ar = scratch[.._m];
            var ai = scratch.Slice(_m, _m);
            var s = scratch[(2 * _m)..];
            for (int k = 0; k < _n; k++)
            {
                var r = re[k]; var i = im[k];
                Twiddle(ref r, ref i, _cr[k], _ci[k]);
                ar[k] = r; ai[k] = i;
            }
            ar[_n..].Clear(); ai[_n..].Clear();
            _inner.Forward(ar, ai, s);
            for (int k = 0; k < _m; k++)
            {
                var r = ar[k]; var i = ai[k];
                ar[k] = r * _fr[k] - i * _fi[k];
                ai[k] = r * _fi[k] + i * _fr[k];
            }
            _inner.Inverse(ar, ai, s);
            for (int k = 0; k < _n; k++)
            {
                var r = ar[k]; var i = ai[k];
                Twiddle(ref r, ref i, _cr[k], _ci[k]);
                re[k] = r; im[k] = i;
            }
        }
    }
}

/// <summary>Helpers to move data between ordinary arrays and the lane layout.</summary>
internal static class Lanes
{
    public static Span<T> Scalars<T>(Span<Vector<T>> v) where T : unmanaged => MemoryMarshal.Cast<Vector<T>, T>(v);
}
