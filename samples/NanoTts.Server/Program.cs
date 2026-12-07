using NanoTts;
using NanoTts.Audio;
using NanoTts.Server;

// A streaming text-to-speech server: GET /api/speak streams Ogg Opus (or WAV / raw PCM) as it is rendered, for an
// <audio> element; /ws streams raw 16-bit PCM with chunk events, for a Web Audio player (wwwroot/index.html).
var builder = WebApplication.CreateBuilder(args);
builder.Services.AddSingleton<Speech>();
var app = builder.Build();
app.Services.GetRequiredService<Speech>().WarmUp();

app.UseDefaultFiles();
app.UseStaticFiles();
app.UseWebSockets(new WebSocketOptions { KeepAliveInterval = TimeSpan.FromSeconds(30) });

app.MapGet("/api/voices", (Speech speech) => speech.Voices);

// GET /api/speak?text=...&voice=af_heart&speed=1&format=opus|wav|pcm&seed=0
// Each rendered block (0.2 s first, then 1.2 s) is encoded and flushed at once, so playback starts after the first.
app.MapGet("/api/speak", async (HttpContext ctx, Speech speech, string text, string? voice, float? speed, string? format, ulong? seed) =>
{
    voice ??= "af_heart";
    if (string.IsNullOrWhiteSpace(text) || text.Length > 20_000) return Results.BadRequest("text: 1 to 20000 characters");
    if (speech.For(voice) is not { } tts) return Results.BadRequest($"unknown voice '{voice}'");
    AudioEncoder encoder;
    try { encoder = AudioEncoder.Create(format ?? "opus", tts.SampleRate); }
    catch (ArgumentException e) { return Results.BadRequest(e.Message); }

    var ct = ctx.RequestAborted;
    using (encoder)
    {
        await speech.Gate.WaitAsync(ct);
        try
        {
            ctx.Response.ContentType = encoder.ContentType;
            ctx.Response.Headers.CacheControl = "no-store";
            ctx.Response.Headers["X-Accel-Buffering"] = "no"; // nginx: do not buffer the stream
            var body = ctx.Response.BodyWriter;
            encoder.WriteHeader(body);
            await body.FlushAsync(ct);
            foreach (var block in tts.StreamBlocks(text, voice, speed ?? 1f, seed ?? 0))
            {
                encoder.Encode(block.Span, body);
                await body.FlushAsync(ct); // stops rendering when the client goes away
            }
            encoder.Complete(body);
            await body.FlushAsync(ct);
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested) { }
        finally { speech.Gate.Release(); }
    }
    return Results.Empty;
});

// WebSocket /ws. Client → server (text): {"type":"speak","id":1,"text":"...","voice":"af_heart","speed":1}
// or {"type":"cancel"}. Server → client: {"type":"start","id","sampleRate"}, then per chunk {"type":"chunk","id",
// "index","text","phonemes","sample"} followed by its audio as binary messages of 16-bit little-endian PCM, then
// {"type":"end","id","samples"} (or {"type":"error","message"}). A new "speak" cancels the one in progress.
app.Map("/ws", async (HttpContext ctx, Speech speech) =>
{
    if (!ctx.WebSockets.IsWebSocketRequest) { ctx.Response.StatusCode = 400; return; }
    using var ws = await ctx.WebSockets.AcceptWebSocketAsync();
    var session = new SpeechSocket(ws, speech);
    await session.RunAsync(ctx.RequestAborted);
});

app.Run();
