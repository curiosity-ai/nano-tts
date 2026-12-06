using System.Text.Json;

namespace NanoTts.Model;

/// <summary>config.json of nano-edge-tts-standalone: the layer sizes, the phoneme vocabulary and the tag set.</summary>
public sealed class ModelConfig
{
    public required TextConfig Text { get; init; }
    public required MapperConfig Mapper { get; init; }
    public required RendererConfig Renderer { get; init; }
    /// <summary>Phoneme (one Unicode character, as a string) → id.</summary>
    public required IReadOnlyDictionary<string, int> Vocab { get; init; }
    /// <summary>Part-of-speech tag → id ('&lt;pad&gt;' 0, '&lt;sp&gt;' the space after a word).</summary>
    public required IReadOnlyDictionary<string, int> Tags { get; init; }
    public int SampleRate { get; init; } = 24000;

    public sealed record TextConfig(int NToken, int NTag, int Dim, int Convs, int WordReps, int PhoneReps, int FrameDim, int FrameDepth, int StyleDim, int FeatDim);
    public sealed record MapperConfig(int Dim, int Depth, int Kernel, int FeatDim, int OutDim, int StyleDim);
    public sealed record RendererConfig(int NFft, int Hop, int Dim, int Depth, int FeatDim, int StyleDim, int NoiseNFft, float Creak, float CreakHi,
        int HarmFSmooth, float[]? NoiseSharpen, bool F0Bend);

    public static ModelConfig Parse(Stream json)
    {
        using var doc = JsonDocument.Parse(json);
        var r = doc.RootElement;
        int I(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        var t = r.GetProperty("text");
        var m = r.GetProperty("mapper");
        var re = r.GetProperty("renderer");
        float[]? sharpen = re.TryGetProperty("noise_sharpen", out var ns) && ns.ValueKind == JsonValueKind.Array
            ? ns.EnumerateArray().Select(x => x.GetSingle()).ToArray() : null;
        return new ModelConfig
        {
            Text = new TextConfig(I(t, "n_token"), I(t, "n_tag"), I(t, "dim"), I(t, "convs"), I(t, "word_reps"), I(t, "phone_reps"),
                I(t, "frame_dim"), I(t, "frame_depth"), I(t, "style_dim"), I(t, "feat_dim")),
            Mapper = new MapperConfig(I(m, "dim"), I(m, "depth"), I(m, "kernel"), I(m, "feat_dim"), I(m, "out_dim"), I(m, "style_dim")),
            Renderer = new RendererConfig(I(re, "n_fft"), I(re, "hop"), I(re, "dim"), I(re, "depth"), I(re, "feat_dim"), I(re, "style_dim"),
                I(re, "noise_nfft"), re.GetProperty("creak").GetSingle(), re.GetProperty("creak_hi").GetSingle(), I(re, "harm_fsmooth"),
                sharpen, re.TryGetProperty("f0_bend", out var fb) && fb.ValueKind == JsonValueKind.True),
            Vocab = r.GetProperty("vocab").EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetInt32(), StringComparer.Ordinal),
            Tags = r.GetProperty("tags").EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetInt32(), StringComparer.Ordinal),
            SampleRate = r.TryGetProperty("sampling_rate", out var sr) ? sr.GetInt32() : 24000,
        };
    }
}
