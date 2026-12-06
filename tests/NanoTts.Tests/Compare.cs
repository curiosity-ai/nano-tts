using NanoTts.Numerics;

namespace NanoTts.Tests;

/// <summary>Reference fixtures written by tools/reference/dump_model.py and the comparisons the tests make.</summary>
internal static class Fixtures
{
    public static string Dir(params string[] parts) => Path.Combine([AppContext.BaseDirectory, "Fixtures", .. parts]);

    private static readonly Dictionary<string, Dictionary<string, TensorData>> Cache = new();

    public static Dictionary<string, TensorData> Model(string name)
    {
        lock (Cache)
        {
            if (!Cache.TryGetValue(name, out var t))
                Cache[name] = t = SafeTensors.Load(Dir("model", name + ".safetensors"));
            return t;
        }
    }

    public static readonly string[] ModelCases = ["hello_af_heart", "question_bm_george"];

    /// <summary>[rows, cols] → [cols, rows].</summary>
    public static float[] Transpose(ReadOnlySpan<float> x, int rows, int cols)
    {
        var r = new float[x.Length];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++) r[j * rows + i] = x[i * cols + j];
        return r;
    }
}

internal static class Compare
{
    public readonly record struct Stats(double MaxAbs, double MaxRef, double Rmse, double RefRms)
    {
        /// <summary>Largest error relative to the reference's largest magnitude.</summary>
        public double Relative => MaxAbs / Math.Max(MaxRef, 1e-12);
        /// <summary>Signal-to-error ratio in dB.</summary>
        public double SnrDb => 20 * Math.Log10(Math.Max(RefRms, 1e-20) / Math.Max(Rmse, 1e-20));
        public override string ToString() => $"max|d|={MaxAbs:G3} rel={Relative:G3} snr={SnrDb:F1}dB (ref max {MaxRef:G3})";
    }

    public static Stats Of(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
    {
        Assert.AreEqual(expected.Length, actual.Length, "length");
        double maxAbs = 0, maxRef = 0, se = 0, sr = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = Math.Abs((double)actual[i] - expected[i]);
            if (double.IsNaN(d)) d = double.PositiveInfinity;
            maxAbs = Math.Max(maxAbs, d);
            maxRef = Math.Max(maxRef, Math.Abs(expected[i]));
            se += d * d;
            sr += (double)expected[i] * expected[i];
        }
        return new Stats(maxAbs, maxRef, Math.Sqrt(se / Math.Max(1, expected.Length)), Math.Sqrt(sr / Math.Max(1, expected.Length)));
    }

    /// <summary>Asserts the largest error is at most <paramref name="relative"/> of the reference's largest value.</summary>
    public static Stats Close(string name, ReadOnlySpan<float> actual, ReadOnlySpan<float> expected, double relative = 1e-4, double minSnrDb = 0)
    {
        var s = Of(actual, expected);
        Console.WriteLine($"{name,-24} {s}");
        Assert.IsTrue(s.Relative <= relative, $"{name}: {s} exceeds relative tolerance {relative}");
        if (minSnrDb > 0) Assert.IsTrue(s.SnrDb >= minSnrDb, $"{name}: {s} below {minSnrDb} dB");
        return s;
    }
}
