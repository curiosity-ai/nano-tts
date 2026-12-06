using System.Buffers;
using System.Runtime.CompilerServices;

namespace NanoTts.Numerics;

/// <summary>A buffer rented from <see cref="ArrayPool{T}.Shared"/>, returned on dispose. Exactly <see cref="Length"/>
/// elements are exposed; the rented array may be longer.</summary>
internal struct Pooled<T> : IDisposable where T : unmanaged
{
    private T[]? _array;

    public Pooled(int length, bool clear = false)
    {
        Length = length;
        _array = length == 0 ? [] : ArrayPool<T>.Shared.Rent(length);
        if (clear) System.Array.Clear(_array, 0, length);
    }

    public int Length { get; }
    public readonly T[] Array => _array!;
    public readonly Span<T> Span => _array.AsSpan(0, Length);
    public readonly Memory<T> Memory => _array.AsMemory(0, Length);
    public readonly ref T this[int i]
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => ref _array![i];
    }

    public void Dispose()
    {
        var a = _array;
        _array = null;
        if (a is not null && a.Length > 0) ArrayPool<T>.Shared.Return(a);
    }
}
