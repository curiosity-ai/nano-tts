using System.Numerics;
using System.Runtime.InteropServices;
using NanoTts.Model;
using NanoTts.Numerics;

namespace NanoTts.Tests;

[TestClass]
public sealed class NumericsTests
{
    private static (double[] Re, double[] Im) NaiveDft(double[] re, double[] im, int sign = -1)
    {
        int n = re.Length;
        var or = new double[n]; var oi = new double[n];
        for (int k = 0; k < n; k++)
            for (int j = 0; j < n; j++)
            {
                double a = sign * 2 * Math.PI * ((long)k * j % n) / n;
                or[k] += re[j] * Math.Cos(a) - im[j] * Math.Sin(a);
                oi[k] += re[j] * Math.Sin(a) + im[j] * Math.Cos(a);
            }
        return (or, oi);
    }

    // smooth lengths, every butterfly, a generic radix (7, 31, 53) and Bluestein (67, 127, 1277)
    [TestMethod]
    [DataRow(1)] [DataRow(2)] [DataRow(3)] [DataRow(4)] [DataRow(5)] [DataRow(8)] [DataRow(60)] [DataRow(120)]
    [DataRow(600)] [DataRow(7)] [DataRow(186)] [DataRow(53)] [DataRow(67)] [DataRow(127)] [DataRow(1277)]
    public void Fft_MatchesNaiveDft(int n)
    {
        var rng = new Random(n);
        var re = Enumerable.Range(0, n).Select(_ => rng.NextDouble() - 0.5).ToArray();
        var im = Enumerable.Range(0, n).Select(_ => rng.NextDouble() - 0.5).ToArray();
        var (wr, wi) = NaiveDft(re, im);
        double tol = 1e-9 * n;

        var fft = Fft<double>.Get(n);
        var data = new double[2 * n];
        for (int i = 0; i < n; i++) { data[2 * i] = re[i]; data[2 * i + 1] = im[i]; }
        fft.Forward(data, new double[fft.ScratchLength]);
        for (int k = 0; k < n; k++)
        {
            Assert.AreEqual(wr[k], data[2 * k], tol, $"Fft re[{k}]");
            Assert.AreEqual(wi[k], data[2 * k + 1], tol, $"Fft im[{k}]");
        }

        // the batched transform: lane l holds the input scaled by (l + 1)
        var bf = BatchFft<double>.Get(n);
        int W = BatchFft<double>.Lanes;
        var pr = new Vector<double>[n]; var pi = new Vector<double>[n];
        var sr = MemoryMarshal.Cast<Vector<double>, double>(pr.AsSpan()); var si = MemoryMarshal.Cast<Vector<double>, double>(pi.AsSpan());
        for (int i = 0; i < n; i++)
            for (int l = 0; l < W; l++) { sr[i * W + l] = re[i] * (l + 1); si[i * W + l] = im[i] * (l + 1); }
        bf.Forward(pr, pi, new Vector<double>[bf.ScratchLength]);
        for (int k = 0; k < n; k++)
            for (int l = 0; l < W; l++)
            {
                Assert.AreEqual(wr[k] * (l + 1), sr[k * W + l], tol * (l + 1), $"BatchFft re[{k}] lane {l}");
                Assert.AreEqual(wi[k] * (l + 1), si[k * W + l], tol * (l + 1), $"BatchFft im[{k}] lane {l}");
            }
        bf.Inverse(pr, pi, new Vector<double>[bf.ScratchLength]);
        for (int i = 0; i < n; i++)
            Assert.AreEqual(re[i] * n, sr[i * W], tol * n, $"inverse[{i}]");
    }

    [TestMethod]
    [DataRow(10)] [DataRow(600)] [DataRow(254)]
    public void RealFft_RoundTrips(int n)
    {
        var rng = new Random(n);
        var x = Enumerable.Range(0, n).Select(_ => rng.NextDouble() - 0.5).ToArray();
        var f = RealFft<double>.Get(n);
        var spec = new double[2 * f.Bins];
        var scratch = new double[f.ScratchLength];
        f.Forward(x, spec, scratch);
        var (wr, wi) = NaiveDft(x, new double[n]);
        for (int k = 0; k < f.Bins; k++)
        {
            Assert.AreEqual(wr[k], spec[2 * k], 1e-9 * n);
            Assert.AreEqual(wi[k], spec[2 * k + 1], 1e-9 * n);
        }
        var y = new double[n];
        f.Inverse(spec, y, scratch);
        for (int i = 0; i < n; i++) Assert.AreEqual(x[i], y[i], 1e-12 * n);
    }

    [TestMethod]
    public void Smooth_IsTheNext235Number()
    {
        Assert.AreEqual(1, Fft<float>.Smooth(1));
        Assert.AreEqual(2560, Fft<float>.Smooth(2553));
        Assert.AreEqual(1024, Fft<float>.Smooth(1024));
        Assert.AreEqual(1080, Fft<float>.Smooth(1025));
    }

    /// <summary>The split low-pass equals the two long transforms it replaces, for frame counts with small and large
    /// prime factors.</summary>
    [TestMethod]
    [DataRow(16)] [DataRow(186)] [DataRow(1272)] [DataRow(1277)] [DataRow(97)]
    public void CreakJitter_SplitEqualsDirect(int frames)
    {
        int L = frames * Renderer.SamplesPerFrame;
        var fast = new float[L];
        Renderer.CreakJitter(fast);
        // the direct path: rfft / irfft in double of the same noise
        var x = new float[L];
        new TorchRandom(1).Normal(x);
        var f = RealFft<double>.Get(L);
        var d = x.Select(v => (double)v).ToArray();
        var spec = new double[2 * f.Bins];
        var scratch = new double[f.ScratchLength];
        f.Forward(d, spec, scratch);
        int keep = (int)(25.0 * L / Renderer.SampleRate) + 1;
        Array.Clear(spec, 2 * keep, spec.Length - 2 * keep);
        f.Inverse(spec, d, scratch);
        double max = d.Max(Math.Abs), err = 0;
        for (int i = 0; i < L; i++) err = Math.Max(err, Math.Abs(d[i] - fast[i]));
        Assert.IsLessThan(1e-5 * max, err, $"max error {err} vs signal {max}");
    }

    [TestMethod]
    public void TorchRandom_KnownValues()
    {
        // torch.manual_seed(0); torch.randn(20)[:4] and [16:20] (the recomputed tail block)
        var x = new float[20];
        new TorchRandom(0).Normal(x);
        float[] head = [-1.1258398f, -1.1523602f, -0.2505786f, -0.4338788f];
        float[] tail = [0.9318266f, 1.2590092f, 2.0049806f, 0.0537369f];
        for (int i = 0; i < 4; i++)
        {
            Assert.AreEqual(head[i], x[i], 1e-5f, $"x[{i}]");
            Assert.AreEqual(tail[i], x[16 + i], 1e-5f, $"x[{16 + i}]");
        }
    }

    [TestMethod]
    public void Stft_InverseRecoversSignal()
    {
        var stft = new Stft(600, 150);
        int L = 24000;
        var rng = new Random(3);
        var x = Enumerable.Range(0, L).Select(i => (float)(Math.Sin(i * 0.01) + 0.1 * (rng.NextDouble() - 0.5))).ToArray();
        x.AsSpan(5000, 4000).Clear(); // zero frames take the shortcut
        int T = stft.Frames(L);
        var re = new float[T * stft.Bins]; var im = new float[T * stft.Bins];
        stft.Forward(x, re, im);
        var y = new float[L];
        stft.Inverse(re, im, T, y);
        for (int i = 0; i < L; i++) Assert.AreEqual(x[i], y[i], 1e-4f, $"y[{i}]");
    }
}
