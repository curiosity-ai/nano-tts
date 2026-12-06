namespace NanoTts;

/// <summary>Writes mono 16-bit PCM WAV files.</summary>
public static class Wav
{
    public static void Write(Stream stream, ReadOnlySpan<float> samples, int sampleRate = 24000)
    {
        using var encoder = new Audio.WavEncoder(sampleRate, samples.Length);
        encoder.EncodeAll(samples, stream);
    }

    public static void Write(string path, ReadOnlySpan<float> samples, int sampleRate = 24000)
    {
        using var f = File.Create(path);
        Write(f, samples, sampleRate);
    }
}
