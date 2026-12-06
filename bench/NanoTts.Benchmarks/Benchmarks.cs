using System.Buffers;
using BenchmarkDotNet.Attributes;
using NanoTts.English;
using NanoTts.Model;
using NanoTts.Numerics;
using NanoTts.Text;

namespace NanoTts.Benchmarks;

/// <summary>Shared inputs: one sentence of ~2.3 s of audio and one paragraph of ~12 s.</summary>
public abstract class TtsBenchmark
{
    public const string Sentence = "Hello from a very small model.";
    public const string Paragraph = "The quick brown fox jumps over the lazy dog. A small model can still speak clearly, " +
        "with natural pauses, questions and numbers like 42 or 3.14. It runs on a single CPU core in pure C#, " +
        "without native libraries.";

    protected static readonly TextToSpeech Tts = new(AmericanEnglish.Language);
    protected static readonly Voice Heart = Tts.GetVoice("af_heart");

    protected static ModelInput Input(string text) => Tts.Prepare(text).First().Input;
}

/// <summary>The model alone (phonemes → audio) and its three parts.</summary>
[MemoryDiagnoser]
public class ModelBenchmarks : TtsBenchmark
{
    private ModelInput _input = null!;
    private float[] _style = null!;
    private readonly ArrayBufferWriter<float> _out = new(1 << 20);

    [Params(Sentence, Paragraph)]
    public string Text { get; set; } = Sentence;

    [GlobalSetup]
    public void Setup()
    {
        _input = Input(Text);
        _style = Heart.StyleFor(_input.Ids.Length).ToArray();
        Synthesize();
    }

    /// <summary>Phoneme ids → audio, output into a reused buffer: allocation free once warm.</summary>
    [Benchmark]
    public int Synthesize()
    {
        _out.ResetWrittenCount();
        return Tts.Model.Synthesize(_input.Ids, _input.Tags, _style, _out);
    }

    [Benchmark]
    public int TextSide()
    {
        var m = Tts.Model;
        using var enc = m.Text.Encode(_input.Ids, _input.Tags, _style.AsSpan(128), 1f);
        using var pros = m.Text.Prosody(enc, _style.AsSpan(128));
        return pros.Frames;
    }
}

/// <summary>Text → phoneme chunks and model input.</summary>
[MemoryDiagnoser]
public class FrontendBenchmarks : TtsBenchmark
{
    [Params(Sentence, Paragraph)]
    public string Text { get; set; } = Sentence;

    [GlobalSetup]
    public void Setup() => Phonemize();

    [Benchmark]
    public int Phonemize()
    {
        int n = 0;
        foreach (var (_, input) in Tts.Prepare(Text)) n += input.Ids.Length;
        return n;
    }
}

/// <summary>Text → audio, everything included.</summary>
[MemoryDiagnoser]
public class EndToEndBenchmarks : TtsBenchmark
{
    private readonly ArrayBufferWriter<float> _out = new(1 << 20);

    [Params(Sentence, Paragraph)]
    public string Text { get; set; } = Sentence;

    [GlobalSetup]
    public void Setup() => Speak();

    [Benchmark]
    public int Speak()
    {
        _out.ResetWrittenCount();
        return Tts.Speak(Text, _out, Heart);
    }
}

/// <summary>The FFT sizes the renderer uses.</summary>
[MemoryDiagnoser]
public class FftBenchmarks
{
    private float[] _x = null!, _spectrum = null!, _scratch = null!;
    private RealFft<float> _fft = null!;

    [Params(120, 600, 96000)]
    public int N { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        _fft = RealFft<float>.Get(N);
        _x = Enumerable.Range(0, N).Select(i => MathF.Sin(i * 0.1f)).ToArray();
        _spectrum = new float[2 * _fft.Bins];
        _scratch = new float[_fft.ScratchLength];
    }

    [Benchmark]
    public void Forward() => _fft.Forward(_x, _spectrum, _scratch);
}
