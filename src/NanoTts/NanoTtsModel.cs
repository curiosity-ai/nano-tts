using System.IO.Compression;
using System.Buffers;
using System.Reflection;
using NanoTts.Model;
using NanoTts.Numerics;

namespace NanoTts;

/// <summary>
/// The nano-edge-tts-standalone network (3.27M parameters): phoneme ids, their words' tags and a voice → 24 kHz audio.
/// Immutable after loading and safe to use from several threads at once. Scratch memory comes from the shared array
/// pool, so repeated calls allocate nothing but their output (none with the <see cref="IBufferWriter{T}"/> overload).
/// </summary>
public sealed class NanoTtsModel
{
    private readonly TextSide _text;
    private readonly Mapper _mapper;
    private readonly Renderer _renderer;

    public ModelConfig Config { get; }
    public int SampleRate => Config.SampleRate;
    /// <summary>Length of a voice style row: the decoder half then the prosody half.</summary>
    public int StyleDim => Config.Mapper.StyleDim + Config.Text.StyleDim;

    internal TextSide Text => _text;
    internal Mapper Mapper => _mapper;
    internal Renderer Renderer => _renderer;

    private NanoTtsModel(ModelConfig config, Dictionary<string, TensorData> weights)
    {
        Config = config;
        var w = new Weights(weights);
        _text = new TextSide(w, config.Text);
        _mapper = new Mapper(w, config.Mapper);
        _renderer = new Renderer(w, config.Renderer);
    }

    private static readonly Lazy<NanoTtsModel> Embedded = new(() =>
    {
        var asm = typeof(NanoTtsModel).Assembly;
        using var cfg = Open(asm, "NanoTts.config.json");
        using var weights = Open(asm, "NanoTts.nano-tts.safetensors.br");
        return Load(weights, cfg);
    });

    /// <summary>The weights shipped in this package (loaded once, then shared).</summary>
    public static NanoTtsModel Load() => Embedded.Value;

    /// <summary>Weights and config from streams (nano-tts.safetensors and config.json of the upstream repository).</summary>
    public static NanoTtsModel Load(Stream weights, Stream config) => new(ModelConfig.Parse(config), SafeTensors.Load(weights));

    /// <summary>Weights and config from a folder holding nano-tts.safetensors and config.json.</summary>
    public static NanoTtsModel LoadFromFolder(string folder)
    {
        using var w = File.OpenRead(Path.Combine(folder, "nano-tts.safetensors"));
        using var c = File.OpenRead(Path.Combine(folder, "config.json"));
        return Load(w, c);
    }

    /// <summary>An embedded resource; one whose name ends in .br is decompressed (Brotli) as it is read.</summary>
    internal static Stream Open(Assembly asm, string name)
    {
        var s = asm.GetManifestResourceStream(name) ?? throw new FileNotFoundException($"Embedded resource '{name}' not found in {asm.GetName().Name}.");
        return name.EndsWith(".br", StringComparison.Ordinal) ? new BrotliStream(s, CompressionMode.Decompress) : s;
    }

    /// <summary>Phoneme ids (with the 0 boundary at both ends), one tag id per phoneme, and a style row of
    /// <see cref="StyleDim"/> floats → float32 audio at <see cref="SampleRate"/>.</summary>
    /// <param name="seed">Seed of the breath noise, as torch.manual_seed: the same seed gives the reference's audio.</param>
    public float[] Synthesize(ReadOnlySpan<int> ids, ReadOnlySpan<int> tags, ReadOnlySpan<float> style, float speed = 1f, ulong seed = 0)
    {
        var writer = new ArrayBufferWriter<float>();
        Synthesize(ids, tags, style, writer, speed, seed);
        return writer.WrittenSpan.ToArray();
    }

    /// <summary>As <see cref="Synthesize(ReadOnlySpan{int}, ReadOnlySpan{int}, ReadOnlySpan{float}, float, ulong)"/>,
    /// appending the samples to <paramref name="output"/>. Returns the number of samples written.</summary>
    public int Synthesize(ReadOnlySpan<int> ids, ReadOnlySpan<int> tags, ReadOnlySpan<float> style, IBufferWriter<float> output, float speed = 1f, ulong seed = 0)
        => Synthesize(ids, tags, style, output, speed, seed, null);

    /// <summary>Starts rendering a chunk in blocks (the first after <paramref name="firstFrames"/> frames at 80/s, then
    /// <paramref name="blockFrames"/> each): audio can play before the chunk is finished. The blocks joined equal
    /// Synthesize's output within float rounding. Dispose the stream when done.</summary>
    public SynthesisStream StartStream(ReadOnlySpan<int> ids, ReadOnlySpan<int> tags, ReadOnlySpan<float> style, float speed = 1f, ulong seed = 0,
        int firstFrames = 16, int blockFrames = 96)
    {
        if (style.Length != StyleDim) throw new ArgumentException($"A style row has {StyleDim} values.", nameof(style));
        if (ids.Length < 2) throw new ArgumentException("ids need at least the two boundary tokens.", nameof(ids));
        if (!(speed > 0)) throw new ArgumentOutOfRangeException(nameof(speed));
        return new SynthesisStream(this, ids, tags, style, speed, seed, firstFrames, blockFrames);
    }

    internal int Synthesize(ReadOnlySpan<int> ids, ReadOnlySpan<int> tags, ReadOnlySpan<float> style, IBufferWriter<float> output, float speed, ulong seed, Tracer? trace)
    {
        if (style.Length != StyleDim) throw new ArgumentException($"A style row has {StyleDim} values.", nameof(style));
        if (ids.Length < 2) throw new ArgumentException("ids need at least the two boundary tokens.", nameof(ids));
        if (!(speed > 0)) throw new ArgumentOutOfRangeException(nameof(speed));
        var sDec = style[..Config.Mapper.StyleDim];
        var sPro = style[Config.Mapper.StyleDim..];
        using var enc = _text.Encode(ids, tags, sPro, speed, trace);
        using var pros = _text.Prosody(enc, sPro, trace);
        int F = pros.Frames, L = F * Renderer.SamplesPerFrame;
        using var m = new Pooled<float>(F * _mapper.OutDim);
        _mapper.Forward(enc.Features.Span, enc.Phonemes, pros.Phoneme.Span, pros.F0.Span, pros.Energy.Span, sDec, m.Span, trace);
        var dest = output.GetSpan(L)[..L];
        _renderer.Forward(m.Span, pros.F0.Span, pros.Energy.Span, sDec, seed, dest, trace);
        output.Advance(L);
        return L;
    }
}
