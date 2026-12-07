using System.Buffers;
using System.Net.WebSockets;
using System.Text.Json;
using NanoTts.Audio;

namespace NanoTts.Server;

/// <summary>One WebSocket client: reads requests, streams each as chunk events and PCM blocks, cancels on request.</summary>
public sealed class SpeechSocket(WebSocket ws, Speech speech)
{
    private readonly SemaphoreSlim _send = new(1);
    private CancellationTokenSource? _current;
    private Task _speaking = Task.CompletedTask;

    public async Task RunAsync(CancellationToken aborted)
    {
        var buffer = new byte[64 * 1024];
        try
        {
            while (ws.State == WebSocketState.Open)
            {
                int n = 0;
                ValueWebSocketReceiveResult r;
                do
                {
                    r = await ws.ReceiveAsync(buffer.AsMemory(n), aborted);
                    if (r.MessageType == WebSocketMessageType.Close) return;
                    n += r.Count;
                    if (n == buffer.Length) { await CloseAsync(WebSocketCloseStatus.MessageTooBig, "message too big"); return; }
                } while (!r.EndOfMessage);
                if (r.MessageType != WebSocketMessageType.Text) continue;
                Request? req;
                try { req = JsonSerializer.Deserialize(buffer.AsSpan(0, n), ServerJson.Default.Request); }
                catch (JsonException e) { await SendJsonAsync(new Event("error", Message: e.Message), aborted); continue; }
                if (req is null) continue;
                // a new request (or a cancel) stops the one in progress
                _current?.Cancel();
                await _speaking;
                if (req.Type == "speak")
                {
                    _current = CancellationTokenSource.CreateLinkedTokenSource(aborted);
                    var token = _current.Token;
                    _speaking = Task.Run(() => SpeakAsync(req, token), CancellationToken.None);
                }
            }
        }
        catch (OperationCanceledException) { }
        catch (WebSocketException) { }
        finally
        {
            _current?.Cancel();
            await _speaking;
        }
    }

    private async Task SpeakAsync(Request req, CancellationToken ct)
    {
        string voice = req.Voice ?? "af_heart";
        if (string.IsNullOrWhiteSpace(req.Text) || req.Text.Length > 20_000) { await SendJsonAsync(new Event("error", req.Id, Message: "text: 1 to 20000 characters"), ct); return; }
        if (speech.For(voice) is not { } tts) { await SendJsonAsync(new Event("error", req.Id, Message: $"unknown voice '{voice}'"), ct); return; }
        var v = tts.GetVoice(voice);
        var pcm = new ArrayBufferWriter<byte>(96 * 300 * 2);
        var samples = new float[96 * 300];
        var encoder = new Pcm16Encoder(tts.SampleRate);
        try
        {
            await speech.Gate.WaitAsync(ct);
            try
            {
                await SendJsonAsync(new Event("start", req.Id, SampleRate: tts.SampleRate), ct);
                long position = 0;
                int index = 0;
                foreach (var (chunk, input) in tts.Prepare(req.Text))
                {
                    await SendJsonAsync(new Event("chunk", req.Id, Index: index++, Text: chunk.Graphemes, Phonemes: chunk.Phonemes, Sample: position), ct);
                    using var stream = tts.StartStream(input, v, req.Speed ?? 1f, req.Seed ?? 0);
                    int n;
                    while ((n = stream.Read(samples)) > 0)
                    {
                        ct.ThrowIfCancellationRequested();
                        pcm.ResetWrittenCount();
                        encoder.Encode(samples.AsSpan(0, n), pcm);
                        await SendAsync(pcm.WrittenMemory, WebSocketMessageType.Binary, ct);
                        position += n;
                    }
                }
                await SendJsonAsync(new Event("end", req.Id, Samples: position), ct);
            }
            finally { speech.Gate.Release(); }
        }
        catch (OperationCanceledException) { }
        catch (WebSocketException) { }
    }

    private Task SendJsonAsync(Event e, CancellationToken ct) =>
        SendAsync(JsonSerializer.SerializeToUtf8Bytes(e, ServerJson.Default.Event), WebSocketMessageType.Text, ct);

    private async Task SendAsync(ReadOnlyMemory<byte> data, WebSocketMessageType type, CancellationToken ct)
    {
        await _send.WaitAsync(ct);
        try { await ws.SendAsync(data, type, true, ct); }
        finally { _send.Release(); }
    }

    private async Task CloseAsync(WebSocketCloseStatus status, string reason)
    {
        try { await ws.CloseAsync(status, reason, CancellationToken.None); } catch (WebSocketException) { }
    }
}

public sealed record Request(string Type, int Id = 0, string? Text = null, string? Voice = null, float? Speed = null, ulong? Seed = null);

public sealed record Event(string Type, int Id = 0, int? SampleRate = null, int? Index = null, string? Text = null, string? Phonemes = null,
    long? Sample = null, long? Samples = null, string? Message = null);

[System.Text.Json.Serialization.JsonSourceGenerationOptions(PropertyNamingPolicy = System.Text.Json.Serialization.JsonKnownNamingPolicy.CamelCase,
    DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull, PropertyNameCaseInsensitive = true)]
[System.Text.Json.Serialization.JsonSerializable(typeof(Request))]
[System.Text.Json.Serialization.JsonSerializable(typeof(Event))]
internal sealed partial class ServerJson : System.Text.Json.Serialization.JsonSerializerContext;
