using System.Buffers;
using System.Diagnostics;
using BenchmarkDotNet.Running;
using NanoTts.Benchmarks;

// dotnet run -c Release -- --filter '*'          BenchmarkDotNet
// dotnet run -c Release -- profile [seconds]      a quick per-stage timing loop (for profilers and quick checks)
if (args.Length > 0 && args[0] == "profile")
{
    double seconds = args.Length > 1 ? double.Parse(args[1]) : 5;
    Profile.Run(seconds);
    return;
}
if (args.Length > 0 && args[0] == "frontend") { FrontendProfile.Run(); return; }
if (args.Length > 0 && args[0] == "codecs")
{
    var audio = new NanoTts.TextToSpeech(NanoTts.English.AmericanEnglish.Language).Speak(TtsBenchmark.Paragraph);
    if (Environment.GetEnvironmentVariable("NANOTTS_CODEC_DIR") is { } d0) NanoTts.Wav.Write(Path.Combine(d0, "ref.wav"), audio);
    var outBuf = new System.Buffers.ArrayBufferWriter<byte>(1 << 20);
    foreach (var (name, make) in new (string, Func<NanoTts.Audio.AudioEncoder>)[] {
        ("pcm", () => new NanoTts.Audio.Pcm16Encoder()), ("wav", () => new NanoTts.Audio.WavEncoder()),
        ("opus (default, complexity 3)", () => new NanoTts.Audio.OggOpusEncoder()),
        ("opus complexity 5", () => new NanoTts.Audio.OggOpusEncoder(complexity: 5)) })
    {
        long bytes = 0;
        Micro.Time($"{name} ({audio.Length / 24000.0:F1} s)", () =>
        {
            outBuf.ResetWrittenCount();
            using var e = make();
            e.WriteHeader(outBuf);
            for (int i = 0; i < audio.Length; i += 96 * 300) e.Encode(audio.AsSpan(i, Math.Min(96 * 300, audio.Length - i)), outBuf);
            e.Complete(outBuf);
            bytes = outBuf.WrittenCount;
        }, 10);
        Console.WriteLine($"      {bytes} bytes");
        var dir = Environment.GetEnvironmentVariable("NANOTTS_CODEC_DIR");
        if (dir is not null) File.WriteAllBytes(Path.Combine(dir, name.Replace(' ', '_') + ".opus"), outBuf.WrittenSpan.ToArray());
    }
    return;
}
if (args.Length > 0 && args[0] == "micro")
{
    foreach (int F in new[] { 186, 1272, 1277 })
    {
        var x = new float[F * 300];
        Micro.Time($"randn {F}", () => new NanoTts.Numerics.TorchRandom(1).Normal(x));
        Micro.Time($"jitter {F}", () => NanoTts.Model.Renderer.CreakJitter(x));
    }
    return;
}
BenchmarkSwitcher.FromAssembly(typeof(TtsBenchmark).Assembly).Run(args);

internal sealed class Profile : TtsBenchmark
{
    public static void Run(double seconds)
    {
        foreach (var text in new[] { Sentence, Paragraph })
        {
            var input = Input(text);
            var style = Heart.StyleFor(input.Ids.Length).ToArray();
            var w = new ArrayBufferWriter<float>(1 << 20);
            var m = Tts.Model;
            for (int i = 0; i < 20; i++) { w.ResetWrittenCount(); m.Synthesize(input.Ids, input.Tags, style, w); }
            var times = new Dictionary<string, double>();
            var sw = Stopwatch.StartNew();
            int runs = 0;
            long alloc0 = GC.GetAllocatedBytesForCurrentThread();
            while (sw.Elapsed.TotalSeconds < seconds)
            {
                w.ResetWrittenCount();
                long t0 = Stopwatch.GetTimestamp();
                m.Synthesize(input.Ids, input.Tags, style, w);
                times["synthesize"] = times.GetValueOrDefault("synthesize") + Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                runs++;
            }
            long alloc = GC.GetAllocatedBytesForCurrentThread() - alloc0;
            double audio = (double)w.WrittenCount / m.SampleRate;
            double ms = times["synthesize"] / runs;
            Console.WriteLine($"{input.Ids.Length,4} phonemes, {audio:F2} s audio: {ms:F2} ms/run ({audio * 1000 / ms:F0}x real time), {alloc / runs} B allocated/run");
            // time between consecutive trace points (a rough per-stage breakdown)
            var stages = new Dictionary<string, double>();
            long last = 0;
            for (int r = 0; r < 20; r++)
            {
                w.ResetWrittenCount();
                last = Stopwatch.GetTimestamp();
                m.Synthesize(input.Ids, input.Tags, style, w, 1f, 0, (name, _) =>
                {
                    long now = Stopwatch.GetTimestamp();
                    stages[name] = stages.GetValueOrDefault(name) + Stopwatch.GetElapsedTime(last, now).TotalMilliseconds / 20;
                    last = Stopwatch.GetTimestamp();
                });
            }
            foreach (var (k, v) in stages.Where(p => p.Value > ms * 0.01).OrderByDescending(p => p.Value))
                Console.WriteLine($"    {k,-28} {v,8:F2} ms");
            // streaming: time to the first block, and the whole chunk in blocks
            var block = new float[96 * 300];
            for (int i = 0; i < 5; i++) { using var s0 = m.StartStream(input.Ids, input.Tags, style); while (s0.Read(block) > 0) { } }
            double first = 0, all = 0;
            long sa0 = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < 20; i++)
            {
                long t0 = Stopwatch.GetTimestamp();
                using var st = m.StartStream(input.Ids, input.Tags, style);
                st.Read(block);
                first += Stopwatch.GetElapsedTime(t0).TotalMilliseconds / 20;
                while (st.Read(block) > 0) { }
                all += Stopwatch.GetElapsedTime(t0).TotalMilliseconds / 20;
            }
            Console.WriteLine($"    stream: first 0.2 s block after {first:F2} ms, whole chunk {all:F2} ms, {(GC.GetAllocatedBytesForCurrentThread() - sa0) / 20} B allocated/run");
            if (Environment.GetEnvironmentVariable("NANOTTS_ALLOC") == "1")
            {
                var allocs = new List<(string, long)>();
                long lastA = 0;
                w.ResetWrittenCount();
                lastA = GC.GetAllocatedBytesForCurrentThread();
                m.Synthesize(input.Ids, input.Tags, style, w, 1f, 0, (name, _) =>
                {
                    long now = GC.GetAllocatedBytesForCurrentThread();
                    allocs.Add((name, now - lastA));
                    lastA = GC.GetAllocatedBytesForCurrentThread();
                });
                foreach (var (k, v) in allocs.Where(a => a.Item2 > 0)) Console.WriteLine($"    alloc {k,-22} {v,8} B");
            }
        }
    }
}

internal static class Micro
{
    public static void Time(string name, Action a, int reps = 200)
    {
        for (int i = 0; i < 10; i++) a();
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < reps; i++) a();
        Console.WriteLine($"    {name,-28} {sw.Elapsed.TotalMilliseconds / reps,8:F3} ms");
    }
}

internal sealed class FrontendProfile : TtsBenchmark
{
    public static void Run()
    {
        foreach (var text in new[] { Sentence, Paragraph })
        {
            for (int i = 0; i < 20; i++) Tts.Prepare(text).Count();
            long a0 = GC.GetAllocatedBytesForCurrentThread();
            var sw = Stopwatch.StartNew();
            int runs = 0;
            while (sw.Elapsed.TotalSeconds < 2) { Tts.Prepare(text).Count(); runs++; }
            Console.WriteLine($"frontend {text.Length,4} chars: {sw.Elapsed.TotalMilliseconds / runs:F3} ms/run, {(GC.GetAllocatedBytesForCurrentThread() - a0) / runs} B/run");
        }
    }
}
