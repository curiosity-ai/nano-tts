using System.Buffers;
using NanoTts.Model;
using NanoTts.Numerics;

namespace NanoTts;

/// <summary>
/// One chunk's audio rendered in blocks, so playback can start before the chunk is finished: the first block holds
/// <c>firstFrames</c> frames (80 per second; 16 = 0.2 s), the next ones <c>blockFrames</c> each (96 = 1.2 s). Port of
/// the reference's Renderer.stream: the text side, the mapper, the noise and the conditioning run once for the whole
/// chunk, and each block is rendered with <see cref="Margin"/> frames of context on each side, so the blocks joined
/// equal <see cref="NanoTtsModel.Synthesize(ReadOnlySpan{int}, ReadOnlySpan{int}, ReadOnlySpan{float}, float, ulong)"/>'s
/// output within float rounding. Not thread-safe; dispose to return its buffers to the pool.
/// </summary>
public sealed class SynthesisStream : IDisposable
{
    /// <summary>Frames of context rendered on each side of a block (they cover the renderer's reach).</summary>
    public const int Margin = 10;

    private readonly Renderer _renderer;
    private readonly float[] _style;
    private readonly int _first, _block;
    private Pooled<float> _feat, _pros, _piece;
    private Excitation _excitation;
    private bool _disposed;
    private int _next;

    internal SynthesisStream(NanoTtsModel model, ReadOnlySpan<int> ids, ReadOnlySpan<int> tags, ReadOnlySpan<float> style,
        float speed, ulong seed, int firstFrames, int blockFrames)
    {
        if (firstFrames < 1) throw new ArgumentOutOfRangeException(nameof(firstFrames));
        if (blockFrames < 1) throw new ArgumentOutOfRangeException(nameof(blockFrames));
        _renderer = model.Renderer;
        _first = firstFrames;
        _block = blockFrames;
        int sd = model.Config.Mapper.StyleDim;
        _style = style[..sd].ToArray();
        var sPro = style[sd..];
        using var enc = model.Text.Encode(ids, tags, sPro, speed);
        using var pros = model.Text.Prosody(enc, sPro);
        int F = pros.Frames, T = _renderer.StftFrames(F), d = model.Renderer.Dim;
        Frames = F;
        using var m = new Pooled<float>(F * model.Mapper.OutDim);
        model.Mapper.Forward(enc.Features.Span, enc.Phonemes, pros.Phoneme.Span, pros.F0.Span, pros.Energy.Span, _style, m.Span);
        using var f0b = new Pooled<float>(F);
        _renderer.Bend(m.Span, pros.F0.Span, f0b.Span);
        _excitation = _renderer.BeginExcitation(f0b.Span, seed);
        _feat = new Pooled<float>(T * d);
        _pros = new Pooled<float>(T * 3);
        _renderer.Conditioning(m.Span, f0b.Span, pros.Energy.Span, _feat.Span, _pros.Span);
        _piece = new Pooled<float>((Math.Min(F, Math.Max(firstFrames, blockFrames) + 2 * Margin)) * Renderer.SamplesPerFrame);
    }

    /// <summary>The chunk's length in frames (80 per second).</summary>
    public int Frames { get; }
    /// <summary>The chunk's length in samples.</summary>
    public int TotalSamples => Frames * Renderer.SamplesPerFrame;
    /// <summary>Samples rendered so far.</summary>
    public int Position => _next * Renderer.SamplesPerFrame;
    public bool IsCompleted => _next >= Frames;

    /// <summary>Samples the next <see cref="Read(Span{float})"/> writes (0 when completed).</summary>
    public int NextBlockLength => (BlockEnd() - _next) * Renderer.SamplesPerFrame;

    private int BlockEnd() => Math.Min(Frames, _next + (_next == 0 ? _first : _block));

    /// <summary>Renders the next block into <paramref name="destination"/> (at least <see cref="NextBlockLength"/> long).
    /// Returns the samples written, 0 once the chunk is complete.</summary>
    public int Read(Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (IsCompleted) return 0;
        int a = _next, b = BlockEnd();
        int sa = Math.Max(0, a - Margin), sb = Math.Min(Frames, b + Margin);
        int n = (b - a) * Renderer.SamplesPerFrame;
        if (destination.Length < n) throw new ArgumentException($"The block needs {n} samples.", nameof(destination));
        var piece = _piece.Span[..((sb - sa) * Renderer.SamplesPerFrame)];
        _renderer.RenderPiece(ref _excitation, _feat.Span, _pros.Span, _style, sa, sb, piece);
        piece.Slice((a - sa) * Renderer.SamplesPerFrame, n).CopyTo(destination);
        _next = b;
        return n;
    }

    /// <summary>Renders the next block and appends it to <paramref name="output"/>. Returns the samples written.</summary>
    public int Read(IBufferWriter<float> output)
    {
        int n = NextBlockLength;
        if (n == 0) return 0;
        int written = Read(output.GetSpan(n));
        output.Advance(written);
        return written;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _excitation.Dispose();
        _feat.Dispose(); _pros.Dispose(); _piece.Dispose();
    }
}
