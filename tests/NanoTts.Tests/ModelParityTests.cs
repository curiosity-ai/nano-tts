using System.Buffers;
using NanoTts.Model;
using NanoTts.Numerics;

namespace NanoTts.Tests;

/// <summary>
/// The C# model against the PyTorch reference (tools/reference/dump_model.py), layer by layer. Each stage is fed the
/// reference's own input for that stage, so an error shows where it starts instead of accumulating. Tolerances are
/// relative to the largest reference value; the STFT stages are looser because the reference builds its DFT matrices
/// from float32 angles (errors of ~1e-4) while the port uses an exact FFT.
/// </summary>
[TestClass]
public sealed class ModelParityTests
{
    private static NanoTtsModel Model => NanoTtsModel.Load();

    public static IEnumerable<object[]> Cases => Fixtures.ModelCases.Select(c => new object[] { c });

    private static int[] Ints(TensorData t) => t.Data.Select(v => (int)v).ToArray();

    private sealed class TraceCheck(Dictionary<string, TensorData> r, Dictionary<string, (double Tol, Func<float[], float[]>? Map)> checks)
    {
        public readonly HashSet<string> Seen = new();

        public void On(string name, ReadOnlySpan<float> data)
        {
            if (!checks.TryGetValue(name, out var c)) return;
            var a = data.ToArray();
            var key = name;
            if (c.Map is not null) a = c.Map(a);
            if (key.EndsWith("_rows")) key = key[..^5];
            Compare.Close(name, a, r[key].Span, c.Tol);
            Seen.Add(name);
        }
    }

    [TestMethod]
    [DynamicData(nameof(Cases))]
    public void TextSide_MatchesReference(string name)
    {
        var r = Fixtures.Model(name);
        var ids = Ints(r["ids"]);
        var tags = Ints(r["tags"]);
        var style = r["style"].Data;
        float speed = r["speed"].Data[0];
        int n = ids.Length;
        var checks = new Dictionary<string, (double, Func<float[], float[]>?)>
        {
            ["text.x0"] = (1e-6, null), ["text.conv0"] = (1e-5, null), ["text.conv1"] = (1e-5, null), ["text.wid"] = (0, null),
            ["text.words"] = (1e-5, null), ["text.word_attn0"] = (1e-5, null), ["text.word_attn1"] = (1e-5, null),
            ["text.word_attn2"] = (1e-5, null), ["text.word_attn3"] = (1e-5, null), ["text.x_words"] = (1e-5, null),
            ["text.phone_attn0"] = (1e-5, null), ["text.phone_attn1"] = (1e-5, null),
            ["text.feat_rows"] = (1e-5, a => Fixtures.Transpose(a, n, 512)), ["text.logdur"] = (1e-5, null),
            ["pros.lines"] = (1e-5, null), ["pros.frac"] = (1e-6, null), ["pros.f0_line"] = (1e-5, null), ["pros.N_line"] = (1e-5, null),
            ["pros.fin"] = (1e-5, null), ["pros.frames0"] = (1e-5, null), ["pros.frames1"] = (1e-5, null),
            ["pros.f0"] = (1e-5, null), ["pros.N"] = (1e-5, null),
        };
        var tc = new TraceCheck(r, checks);
        var sPro = style.AsSpan(128);
        using var enc = Model.Text.Encode(ids, tags, sPro, speed, tc.On);
        CollectionAssert.AreEqual(Ints(r["text.dur"]), enc.Durations.Span.ToArray(), "durations");
        using var pros = Model.Text.Prosody(enc, sPro, tc.On);
        CollectionAssert.AreEquivalent(checks.Keys.ToArray(), tc.Seen.ToArray(), "every traced layer was checked");
    }

    [TestMethod]
    [DynamicData(nameof(Cases))]
    public void Mapper_MatchesReference(string name)
    {
        var r = Fixtures.Model(name);
        var asr = r["pros.asr"]; // [512, T]
        int T = asr.Dim(1), F = 2 * T;
        var rows = Fixtures.Transpose(asr.Span, 512, T);
        var map = Enumerable.Range(0, F).Select(f => f >> 1).ToArray();
        var outp = new float[F * 512];
        var checks = new Dictionary<string, (double, Func<float[], float[]>?)>
        {
            ["map.inp"] = (1e-5, a => Fixtures.Transpose(a, F, 128)),
            ["map.out_rows"] = (1e-4, a => Fixtures.Transpose(a, F, 512)),
        };
        for (int i = 0; i < 6; i++) checks[$"map.block{i}"] = (1e-4, a => Fixtures.Transpose(a, F, 128));
        var tc = new TraceCheck(r, checks);
        Model.Mapper.Forward(rows, T, map, r["pros.f0"].Span, r["pros.N"].Span, r["style"].Span[..128], outp, tc.On);
        Assert.AreEqual(checks.Count, tc.Seen.Count);
    }

    [TestMethod]
    [DynamicData(nameof(Cases))]
    public void Renderer_Bend_MatchesReference(string name)
    {
        var r = Fixtures.Model(name);
        int F = r["pros.f0"].Length;
        var m = Fixtures.Transpose(r["map.out"].Span, 512, F);
        var bent = new float[F];
        Model.Renderer.Bend(m, r["pros.f0"].Span, bent);
        Compare.Close("ren.F0", bent, r["ren.F0"].Span, 1e-6);
    }

    [TestMethod]
    [DynamicData(nameof(Cases))]
    public void Renderer_Excitation_MatchesReference(string name)
    {
        var r = Fixtures.Model(name);
        int L = r["ren.pulse"].Length;
        var up = new float[L];
        Renderer.Upsample(r["ren.F0"].Span, up);
        Compare.Close("ren.f0_up", up, r["ren.f0_up"].Span, 1e-7);
        float[] pulse = new float[L], noise = new float[L], creak = new float[L];
        Model.Renderer.Excitation(r["ren.F0"].Span, (ulong)r["seed"].Data[0], pulse, noise, creak);
        Compare.Close("ren.noise", noise, r["ren.noise"].Span, 1e-6);
        var jitter = new float[L];
        Renderer.CreakJitter(jitter);
        Compare.Close("ren.jitter", jitter, r["ren.jitter"].Span, 1e-5);
        // the pulse peaks magnify last-bit differences of the float32 phase (sin((K + 0.5) θ), K up to 240)
        Compare.Close("ren.pulse", pulse, r["ren.pulse"].Span, 1e-4, minSnrDb: 80);
        Compare.Close("ren.creak", creak, r["ren.creak"].Span, 1e-3, minSnrDb: 60);
    }

    [TestMethod]
    [DynamicData(nameof(Cases))]
    public void Renderer_Stft_MatchesReference(string name)
    {
        var r = Fixtures.Model(name);
        var R = Model.Renderer;
        int L = r["ren.pulse"].Length, T = R.Harmonic.Frames(L), Q = R.Noise.Frames(L);
        void Check(Stft s, string sig, string re, string im, float scale, int frames)
        {
            int b = s.Bins;
            float[] a = new float[frames * b], c = new float[frames * b];
            s.Forward(r[sig].Span, a, c, scale);
            Compare.Close(re, Fixtures.Transpose(a, frames, b), r[re].Span, 2e-4, minSnrDb: 70);
            Compare.Close(im, Fixtures.Transpose(c, frames, b), r[im].Span, 2e-4, minSnrDb: 70);
        }
        Check(R.Harmonic, "ren.pulse", "ren.Hr", "ren.Hi", 1f, T);
        Check(R.Harmonic, "ren.creak", "ren.Cr", "ren.Ci", 1f, T);
        Check(R.Noise, "ren.noise", "ren.Nr", "ren.Ni", 0.1f, Q);

        var hr = Fixtures.Transpose(r["ren.Hr"].Span, R.Harmonic.Bins, T);
        var hi = Fixtures.Transpose(r["ren.Hi"].Span, R.Harmonic.Bins, T);
        var lm = new float[hr.Length];
        R.LogMagnitude(hr, hi, lm);
        Compare.Close("ren.logmag", Fixtures.Transpose(lm, T, R.Harmonic.Bins), r["ren.logmag"].Span, 1e-5);
    }

    [TestMethod]
    [DynamicData(nameof(Cases))]
    public void Renderer_Network_MatchesReference(string name)
    {
        var r = Fixtures.Model(name);
        var R = Model.Renderer;
        int F = r["pros.f0"].Length, T = R.StftFrames(F), hb = R.Harmonic.Bins;
        var m = Fixtures.Transpose(r["map.out"].Span, 512, F);
        var lm = Fixtures.Transpose(r["ren.logmag"].Span, hb, T);
        var head = new float[T * R.HeadDim];
        var checks = new Dictionary<string, (double, Func<float[], float[]>?)>
        {
            ["ren.inp"] = (1e-5, a => Fixtures.Transpose(a, T, 128)),
            ["ren.head_rows"] = (1e-4, a => Fixtures.Transpose(a, T, R.HeadDim)),
        };
        for (int i = 0; i < 4; i++) checks[$"ren.block{i}"] = (1e-4, a => Fixtures.Transpose(a, T, 128));
        var tc = new TraceCheck(r, checks);
        R.Network(m, r["ren.F0"].Span, r["pros.N"].Span, lm, r["style"].Span[..128], head, tc.On);
        Assert.AreEqual(checks.Count, tc.Seen.Count);
    }

    [TestMethod]
    [DynamicData(nameof(Cases))]
    public void Renderer_Synthesis_MatchesReference(string name)
    {
        var r = Fixtures.Model(name);
        var R = Model.Renderer;
        int F = r["pros.f0"].Length, T = R.StftFrames(F), hb = R.Harmonic.Bins, nb = R.Noise.Bins, L = F * 300, Q = R.Noise.Frames(L);
        var head = Fixtures.Transpose(r["ren.head"].Span, R.HeadDim, T);
        float[] Tr(string k, int b, int frames) => Fixtures.Transpose(r[k].Span, b, frames);
        var hr = Tr("ren.Hr", hb, T); var hi = Tr("ren.Hi", hb, T);
        var cr = Tr("ren.Cr", hb, T); var ci = Tr("ren.Ci", hb, T);
        for (int i = 0; i < hr.Length; i++) { hr[i] += cr[i]; hi[i] += ci[i]; }
        var nr = Tr("ren.Nr", nb, Q); var ni = Tr("ren.Ni", nb, Q);
        var audio = new float[L];
        var checks = new Dictionary<string, (double, Func<float[], float[]>?)>
        {
            ["ren.g"] = (1e-4, a => Fixtures.Transpose(a, Q, nb)),
            ["ren.harm"] = (1e-4, null),
        };
        var tc = new TraceCheck(r, checks);
        R.Synthesize(head, hr, hi, nr, ni, F, audio, tc.On);
        Compare.Close("ren.out", audio, r["ren.out"].Span, 2e-4, minSnrDb: 70);
        Assert.AreEqual(checks.Count, tc.Seen.Count);
    }

    [TestMethod]
    [DynamicData(nameof(Cases))]
    public void EndToEnd_MatchesReference(string name)
    {
        var r = Fixtures.Model(name);
        var w = new ArrayBufferWriter<float>();
        Model.Synthesize(Ints(r["ids"]), Ints(r["tags"]), r["style"].Span, w, r["speed"].Data[0], (ulong)r["seed"].Data[0]);
        // whole chain: small float differences pass through the network and the pulse peaks; the ONNX export of the
        // reference is documented as "within 0.003 of PyTorch's" - hold the port to the same bound
        Compare.Close("audio", w.WrittenSpan, r["audio"].Span, 0.01, minSnrDb: 40);
        var max = Compare.Of(w.WrittenSpan, r["audio"].Span).MaxAbs;
        Assert.IsTrue(max < 3e-3, $"max abs diff {max}");
    }
}
