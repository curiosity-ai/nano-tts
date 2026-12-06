using System.Numerics.Tensors;
using NanoTts.Numerics;

namespace NanoTts.Model;

/// <summary>The per-phoneme output of <see cref="TextSide.Encode"/>, in pooled buffers (dispose to return them).</summary>
internal struct TextEncoding : IDisposable
{
    public int Phonemes;
    public Pooled<float> Hidden;    // [n, dim]
    public Pooled<float> Features;  // [n, feat_dim]
    public Pooled<int> Durations;   // [n] frames at 40/s

    public void Dispose()
    {
        Hidden.Dispose();
        Features.Dispose();
        Durations.Dispose();
    }
}

/// <summary>The per-frame (80/s) output of <see cref="TextSide.Prosody"/>.</summary>
internal struct TextProsody : IDisposable
{
    public int Frames;               // 2 x the 40/s frames
    public Pooled<float> F0;         // [Frames] Hz
    public Pooled<float> Energy;     // [Frames]
    public Pooled<int> Phoneme;      // [Frames] the phoneme each frame belongs to

    public void Dispose()
    {
        F0.Dispose();
        Energy.Dispose();
        Phoneme.Dispose();
    }
}

/// <summary>
/// Phonemes + their words' part-of-speech tags + the voice → per-phoneme features and durations, then F0 and energy at
/// 80 frames/s. Two convolutions, one attention block run 4x over words then 2x over phonemes, and a small frame network
/// over per-phoneme pitch and energy lines.
/// </summary>
internal sealed class TextSide
{
    public const int Space = 16;
    private static readonly int[] Punct = [1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15];

    private readonly int _dim, _featDim, _frameDim, _wordReps, _phoneReps;
    private readonly float[] _emb, _tag;
    private readonly Linear _style, _fstyle, _wordIn, _wordOut, _feat, _dur, _lines, _finH, _fout;
    private readonly float[] _finExtra; // [frame_dim, 3]: the f0, N and frac columns of fin
    private readonly ConvBlock[] _convs, _frames;
    private readonly AttentionBlock _attn;

    public TextSide(Weights w, ModelConfig.TextConfig c)
    {
        _dim = c.Dim;
        _featDim = c.FeatDim;
        _frameDim = c.FrameDim;
        _wordReps = c.WordReps;
        _phoneReps = c.PhoneReps;
        _emb = w["text.emb.weight"].Data;
        _tag = w["text.tag.weight"].Data;
        _style = w.Linear("text.style");
        _fstyle = w.Linear("text.fstyle");
        _convs = Enumerable.Range(0, c.Convs).Select(i => new ConvBlock(w, $"text.convs.{i}.", _dim, 5,
            new ModulatedNorm(w[$"text.convs.{i}.norm.a"].Data, w[$"text.convs.{i}.norm.b"].Data))).ToArray();
        _attn = new AttentionBlock(w, "text.attn.", _dim);
        _wordIn = w.Linear("text.word_in");
        _wordOut = w.Linear("text.word_out");
        _feat = w.Linear("text.feat");
        _dur = w.Linear("text.dur");
        _lines = w.Linear("text.lines");
        var fin = w["text.fin.weight"];
        _finH = new Linear(fin.Span, w["text.fin.bias"].Span, _frameDim, _dim, _dim + 3, 0);
        _finExtra = new float[_frameDim * 3];
        for (int o = 0; o < _frameDim; o++)
            for (int j = 0; j < 3; j++) _finExtra[o * 3 + j] = fin.Data[o * (_dim + 3) + _dim + j];
        _frames = Enumerable.Range(0, c.FrameDepth).Select(i => new ConvBlock(w, $"text.frames.{i}.", _frameDim, 9,
            new ModulatedNorm(w[$"text.frames.{i}.norm.a"].Data, w[$"text.frames.{i}.norm.b"].Data))).ToArray();
        _fout = w.Linear("text.fout");
    }

    public int FeatureDim => _featDim;

    private static bool IsBoundary(int id) => id == Space || Array.IndexOf(Punct, id) >= 0;

    /// <param name="ids">Phoneme ids with the 0 boundary at both ends.</param>
    /// <param name="tags">One tag id per phoneme.</param>
    /// <param name="style">The voice's prosody half (128).</param>
    public TextEncoding Encode(ReadOnlySpan<int> ids, ReadOnlySpan<int> tags, ReadOnlySpan<float> style, float speed, Tracer? trace = null)
    {
        int n = ids.Length, d = _dim;
        if (tags.Length != n) throw new ArgumentException("ids and tags differ in length");
        var enc = new TextEncoding
        {
            Phonemes = n,
            Hidden = new Pooled<float>(n * d),
            Features = new Pooled<float>(n * _featDim),
            Durations = new Pooled<int>(n),
        };
        // the style projection shared by every norm: (g, b), then each site's own 1 + a g, b_param + b
        Span<float> st = stackalloc float[2 * d];
        _style.Forward(style, st, 1);
        trace?.Invoke("text.st", st);
        int normCount = _convs.Length + 2;
        using var norms = new Pooled<float>(normCount * 2 * d);
        for (int i = 0; i < _convs.Length; i++) _convs[i].Norm.Prepare(st, norms.Span.Slice(i * 2 * d, 2 * d));
        var n1 = norms.Span.Slice(_convs.Length * 2 * d, 2 * d);
        var n2 = norms.Span.Slice((_convs.Length + 1) * 2 * d, 2 * d);
        _attn.N1.Prepare(st, n1);
        _attn.N2.Prepare(st, n2);

        var x = enc.Hidden.Span;
        for (int t = 0; t < n; t++)
        {
            if ((uint)ids[t] >= (uint)(_emb.Length / d) || (uint)tags[t] >= (uint)(_tag.Length / d))
                throw new ArgumentOutOfRangeException(nameof(ids), "phoneme or tag id out of range");
            TensorPrimitives.Add(_emb.AsSpan(ids[t] * d, d), _tag.AsSpan(tags[t] * d, d), x.Slice(t * d, d));
        }
        trace?.Invoke("text.x0", x);
        for (int i = 0; i < _convs.Length; i++)
        {
            _convs[i].Forward(x, n, norms.Span.Slice(i * 2 * d, 2 * d));
            trace?.Invoke($"text.conv{i}", x);
        }

        // words: each boundary (space, punctuation) is its own word; phonemes between boundaries share one
        using var wid = new Pooled<int>(n);
        using var slot = new Pooled<int>(2 * n, clear: true); // word slot -> compact word index + 1
        int c1 = 0, c2 = 0;
        for (int t = 0; t < n; t++)
        {
            bool b = IsBoundary(ids[t]);
            if (b) c1++;
            if (t > 0 && IsBoundary(ids[t - 1])) c2++;
            wid[t] = c1 + c2;
            slot[wid[t]] = 1;
        }
        int words = 0;
        for (int s = 0; s < 2 * n; s++) if (slot[s] != 0) slot[s] = ++words;
        if (trace is not null)
        {
            Span<float> wf = n <= 1024 ? stackalloc float[n] : new float[n];
            for (int t = 0; t < n; t++) wf[t] = wid[t];
            trace("text.wid", wf);
        }

        using var wordIn = new Pooled<float>(n * d);
        using var w = new Pooled<float>(words * d, clear: true);
        using var count = new Pooled<int>(words, clear: true);
        _wordIn.Forward(x, wordIn.Span, n);
        for (int t = 0; t < n; t++)
        {
            int k = slot[wid[t]] - 1;
            TensorPrimitives.Add(w.Span.Slice(k * d, d), wordIn.Span.Slice(t * d, d), w.Span.Slice(k * d, d));
            count[k]++;
        }
        for (int k = 0; k < words; k++) TensorPrimitives.Divide(w.Span.Slice(k * d, d), (float)count[k], w.Span.Slice(k * d, d));
        trace?.Invoke("text.words", w.Span);
        for (int i = 0; i < _wordReps; i++)
        {
            _attn.Forward(w.Span, words, i, n1, n2);
            trace?.Invoke($"text.word_attn{i}", w.Span);
        }
        _wordOut.Forward(w.Span, wordIn.Span, words); // reuse: word_out per word, then laid on its phonemes
        for (int t = 0; t < n; t++)
        {
            int k = slot[wid[t]] - 1;
            TensorPrimitives.Add(x.Slice(t * d, d), wordIn.Span.Slice(k * d, d), x.Slice(t * d, d));
        }
        trace?.Invoke("text.x_words", x);
        for (int i = 0; i < _phoneReps; i++)
        {
            _attn.Forward(x, n, _wordReps + i, n1, n2);
            trace?.Invoke($"text.phone_attn{i}", x);
        }
        _feat.Forward(x, enc.Features.Span, n);
        trace?.Invoke("text.feat_rows", enc.Features.Span);
        using var logDur = new Pooled<float>(n);
        _dur.Forward(x, logDur.Span, n);
        trace?.Invoke("text.logdur", logDur.Span);
        for (int t = 0; t < n; t++)
        {
            float v = MathF.Round(MathF.Exp(logDur[t]) / speed, MidpointRounding.ToEven);
            enc.Durations[t] = v < 1 || float.IsNaN(v) ? 1 : (int)Math.Min(v, 10_000f);
        }
        return enc;
    }

    /// <summary>Pitch (Hz) and energy at 80 frames/s from the encoding.</summary>
    public TextProsody Prosody(in TextEncoding enc, ReadOnlySpan<float> style, Tracer? trace = null)
    {
        int n = enc.Phonemes, d = _dim, fd = _frameDim;
        var dur = enc.Durations.Span;
        int T = 0;
        for (int i = 0; i < n; i++) T += dur[i];
        int F = 2 * T;
        var pros = new TextProsody
        {
            Frames = F,
            F0 = new Pooled<float>(F),
            Energy = new Pooled<float>(F),
            Phoneme = new Pooled<int>(F),
        };
        using var begin = new Pooled<int>(n);
        for (int i = 0, e = 0; i < n; i++) { begin[i] = e; e += dur[i]; }
        for (int i = 0, f = 0; i < n; i++)
            for (int j = 0; j < 2 * dur[i]; j++) pros.Phoneme[f++] = i;

        using var lines = new Pooled<float>(n * 4);
        _lines.Forward(enc.Hidden.Span, lines.Span, n);
        trace?.Invoke("pros.lines", lines.Span);
        using var hp = new Pooled<float>(n * fd);
        _finH.Forward(enc.Hidden.Span, hp.Span, n);

        using var frac = new Pooled<float>(F);
        using var xf = new Pooled<float>(F * fd);
        var f0 = pros.F0.Span;
        var en = pros.Energy.Span;
        for (int f = 0; f < F; f++)
        {
            int p = pros.Phoneme[f];
            float start = 2 * begin[p], length = 2 * dur[p];
            float fr = Math.Clamp((f + 0.5f - start) / Math.Max(length, 1f), 0f, 1f);
            frac[f] = fr;
            var l = lines.Span.Slice(p * 4, 4);
            f0[f] = l[0] + (l[1] - l[0]) * fr;
            en[f] = l[2] + (l[3] - l[2]) * fr;
            var row = xf.Span.Slice(f * fd, fd);
            hp.Span.Slice(p * fd, fd).CopyTo(row);
            for (int o = 0; o < fd; o++)
                row[o] += _finExtra[o * 3] * f0[f] + _finExtra[o * 3 + 1] * en[f] + _finExtra[o * 3 + 2] * fr;
        }
        trace?.Invoke("pros.frac", frac.Span);
        trace?.Invoke("pros.f0_line", f0);
        trace?.Invoke("pros.N_line", en);
        trace?.Invoke("pros.fin", xf.Span);

        Span<float> st = stackalloc float[2 * fd];
        _fstyle.Forward(style, st, 1);
        Span<float> np = stackalloc float[2 * fd];
        for (int i = 0; i < _frames.Length; i++)
        {
            _frames[i].Norm.Prepare(st, np);
            _frames[i].Forward(xf.Span, F, np);
            trace?.Invoke($"pros.frames{i}", xf.Span);
        }
        using var r = new Pooled<float>(F * 2);
        _fout.Forward(xf.Span, r.Span, F);
        for (int f = 0; f < F; f++)
        {
            f0[f] = (f0[f] + r[2 * f]) * 100;
            en[f] = en[f] + r[2 * f + 1];
        }
        trace?.Invoke("pros.f0", f0);
        trace?.Invoke("pros.N", en);
        return pros;
    }
}
