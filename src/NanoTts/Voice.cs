using NanoTts.Numerics;

namespace NanoTts;

/// <summary>
/// A Kokoro-82M voice: a table of style rows [510, 256], one per input length (the row for a chunk is picked by its
/// phoneme count, as Kokoro does). The first 128 values of a row condition the decoder, the last 128 the text side.
/// </summary>
public sealed class Voice
{
    public Voice(string name, float[] table, int styleDim = 256)
    {
        if (table.Length == 0 || table.Length % styleDim != 0) throw new ArgumentException("bad voice table", nameof(table));
        Name = name;
        Table = table;
        StyleDim = styleDim;
    }

    public string Name { get; }
    public int StyleDim { get; }
    public int Rows => Table.Length / StyleDim;
    internal float[] Table { get; }

    /// <summary>Kokoro's language code: the first letter of the name ('a' American English, 'b' British English, ...).</summary>
    public char LanguageCode => Name.Length > 0 ? Name[0] : '\0';

    /// <summary>The style row for an input of <paramref name="idsLength"/> ids (boundary tokens included).</summary>
    public ReadOnlySpan<float> StyleFor(int idsLength)
    {
        int row = Math.Min(idsLength - 3, Rows - 1);
        if (row < 0) row = Math.Max(row + Rows, 0); // Kokoro indexes pack[len(ids) - 3]: negative counts from the end
        return Table.AsSpan(row * StyleDim, StyleDim);
    }

    /// <summary>Every voice in a safetensors file of [rows, 256] tables (such as the upstream voices.safetensors).</summary>
    public static IReadOnlyDictionary<string, Voice> LoadAll(Stream safetensors)
    {
        var t = SafeTensors.Load(safetensors);
        return t.ToDictionary(p => p.Key, p => new Voice(p.Key, p.Value.Data, p.Value.Dim(-1)), StringComparer.Ordinal);
    }
}
