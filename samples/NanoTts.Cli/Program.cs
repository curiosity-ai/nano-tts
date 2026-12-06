using System.Diagnostics;
using NanoTts;
using NanoTts.Audio;
using NanoTts.English;
using NanoTts.Text;

// nanotts "Hello world." [-v af_heart] [-o out.wav] [-s 1.0] [--seed 0] [--phonemes] [--voices] [--stream]
string? text = null, voice = null, output = "out.wav";
float speed = 1f;
ulong seed = 0;
bool phonemesOnly = false, listVoices = false, stream = false;
for (int i = 0; i < args.Length; i++)
{
    switch (args[i])
    {
        case "-v" or "--voice": voice = args[++i]; break;
        case "-o" or "--out": output = args[++i]; break;
        case "-s" or "--speed": speed = float.Parse(args[++i], System.Globalization.CultureInfo.InvariantCulture); break;
        case "--seed": seed = ulong.Parse(args[++i]); break;
        case "--phonemes": phonemesOnly = true; break;
        case "--stream": stream = true; break;
        case "--voices": listVoices = true; break;
        case "-h" or "--help": text = null; i = args.Length; break;
        case "-": text = Console.In.ReadToEnd(); break;
        default: text = text is null ? args[i] : text + " " + args[i]; break;
    }
}

if (listVoices)
{
    Console.WriteLine("American English: " + string.Join(", ", AmericanEnglish.Language.Voices.Keys));
    Console.WriteLine("British English:  " + string.Join(", ", BritishEnglish.Language.Voices.Keys));
    return 0;
}
if (string.IsNullOrWhiteSpace(text))
{
    Console.Error.WriteLine("usage: nanotts \"text\" [-v voice] [-o out.wav] [-s speed] [--seed n] [--phonemes] [--voices] [--stream]  (text '-' reads stdin)");
    return 1;
}

ILanguage language = voice is not null && voice.StartsWith('b') ? BritishEnglish.Language : AmericanEnglish.Language;
var tts = new TextToSpeech(language);
if (phonemesOnly)
{
    foreach (var chunk in language.Phonemize(text)) Console.WriteLine(chunk.Phonemes);
    return 0;
}

var sw = Stopwatch.StartNew();
float[] audio;
if (stream)
{
    // blocks as they are rendered (a player would start on the first)
    var all = new List<float>();
    foreach (var block in tts.StreamBlocks(text, voice, speed, seed))
    {
        if (all.Count == 0) Console.WriteLine($"first block ({block.Length} samples) after {sw.Elapsed.TotalMilliseconds:F0} ms");
        all.AddRange(block.Span);
    }
    audio = all.ToArray();
}
else audio = tts.Speak(text, voice, speed, seed);
sw.Stop();
// the format follows the extension: .wav, .opus/.ogg (Ogg Opus) or .pcm (raw 16-bit)
using (var encoder = AudioEncoder.Create(Path.GetExtension(output).TrimStart('.') switch { "" => "wav", var e => e }, tts.SampleRate))
using (var file = File.Create(output))
    encoder.EncodeAll(audio, file);
double seconds = (double)audio.Length / tts.SampleRate;
Console.WriteLine($"{output}: {seconds:F2} s of audio in {sw.Elapsed.TotalSeconds:F2} s ({seconds / sw.Elapsed.TotalSeconds:F0}x real time, first call includes loading)");
return 0;
