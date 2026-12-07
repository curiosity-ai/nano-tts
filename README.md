# NanoTts

A pure C# port of [nano-edge-tts-standalone](https://huggingface.co/drmhse/nano-edge-tts-standalone): text to speech in
3.27M parameters, distilled from [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), with Kokoro's English front end
(misaki, spaCy's tokenizer and tagger, espeak-ng's pronunciations, g2p_en) ported along with it.

- **No native dependencies.** No ONNX Runtime, no espeak-ng, no Python: managed code on .NET 11, SIMD through
  `System.Numerics.Vector`, `System.Runtime.Intrinsics` and `System.Numerics.Tensors`.
- **The reference's output.** Every layer is tested against PyTorch: the network to ~1e-6, the audio to 72–80 dB SNR,
  and the front end's phonemes, ids and tags identical on a 142-sentence corpus in both accents.
- **Fast and allocation free.** About 110× real time on one CPU core (twice the PyTorch reference), and phonemes → audio
  allocates nothing once warm.
- **Self-contained packages.** Weights, voices and front-end data are embedded; nothing is downloaded at run time.
  Weights and voices are stored as float16 (half the size) and widened to float32 when loaded; everything large is
  Brotli-compressed in layouts that compress well.

## Packages

| Package | Contents |
|---|---|
| `NanoTts` | The model (weights embedded), its signal processing, `TextToSpeech`, `Voice`, `Wav` and the language interfaces. |
| `NanoTts.English` | The English front end shared by both accents: spaCy's tokenizer and tagger, misaki's G2P, numbers, the g2p_en guesser. |
| `NanoTts.English.US` | American English: misaki's US lexicon, espeak-ng's US pronunciations, the 20 American voices (`af_*`, `am_*`). |
| `NanoTts.English.GB` | British English: misaki's GB lexicon, espeak-ng's GB pronunciations, the 8 British voices (`bf_*`, `bm_*`). |

```
dotnet add package NanoTts.English.US     # or NanoTts.English.GB, or both
```

The packages are 5.6 MB (NanoTts), 4.2 MB (NanoTts.English), 4.9 MB (US) and 4.5 MB (GB), almost all of it embedded data:
one accent comes to about 15 MB with its dependencies.

## Usage

```csharp
using NanoTts;
using NanoTts.English;

var tts = new TextToSpeech(AmericanEnglish.Language);          // BritishEnglish.Language for the GB voices
float[] audio = tts.Speak("Hello from a very small model.", "af_heart");
Wav.Write("hello.wav", audio, tts.SampleRate);                // 24 kHz mono
```

`Speak` takes a voice name (`null` for the language's default), a speed (1.2 = 20 % faster) and the seed of the breath
noise (the same seed gives the same audio as the Python reference). `TextToSpeech` is thread-safe.

**Streaming.** Audio comes in blocks as soon as each is rendered, as the reference's `stream()`: the first after 0.2 s
of audio (16 frames), then 1.2 s blocks (96 frames), chunk after chunk. Each block is rendered with 10 frames of context
on both sides, so the blocks joined equal `Speak`'s output (within float rounding):

```csharp
foreach (float[] block in tts.Stream(longText, "bm_george"))
    player.Enqueue(block);

// or without a new array per block (each block is valid until the loop moves on)
foreach (ReadOnlyMemory<float> block in tts.StreamBlocks(longText, "bm_george", firstFrames: 8, blockFrames: 48))
    player.Write(block.Span);
```

For one chunk, `tts.StartStream(input, voice)` (or `NanoTtsModel.StartStream(ids, tags, style)`) returns a
`SynthesisStream`: `Read(span)` / `Read(bufferWriter)` renders the next block, `NextBlockLength` says how long it is.
On the paragraph below, the first 0.2 s of a 15.9 s chunk is ready after ~58 ms instead of ~133 ms (the text side,
mapper and noise still run over the whole chunk first, as in the reference).

**No allocations.** Write into your own buffer with any `IBufferWriter<float>`:

```csharp
var buffer = new ArrayBufferWriter<float>(1 << 20);
foreach (var (chunk, input) in tts.Prepare(text))      // phonemes, model ids and tags
{
    buffer.ResetWrittenCount();
    tts.Synthesize(input, tts.GetVoice("af_bella"), buffer);
    Consume(buffer.WrittenSpan);
}
```

**Phonemes only.** `AmericanEnglish.Language.Phonemize(text)` yields Kokoro's chunks (graphemes, phonemes and the tokens
with their part-of-speech tags) without running the model; `ToPhonemes(text)` joins them into one string.

**Lower level.** `NanoTtsModel.Load()` gives the network alone (`Synthesize(ids, tags, style, ...)`), and
`NanoTtsModel.LoadFromFolder` / `Load(Stream, Stream)` load other weights of the same architecture. New languages plug in
by implementing `ILanguage` (`Phonemize`, `Voices`, `Code`).

A command-line sample is in [`samples/NanoTts.Cli`](samples/NanoTts.Cli):

```
dotnet run -c Release --project samples/NanoTts.Cli -- "It cost $3.50 on March 3rd." -v bf_emma -o out.wav
dotnet run -c Release --project samples/NanoTts.Cli -- --phonemes "Dr. Smith's 2nd appointment is at 10:30am."
```

### Voices

American (`NanoTts.English.US`): af_heart (default), af_alloy, af_aoede, af_bella, af_jessica, af_kore, af_nicole, af_nova,
af_river, af_sarah, af_sky, am_adam, am_echo, am_eric, am_fenrir, am_liam, am_michael, am_onyx, am_puck, am_santa.

British (`NanoTts.English.GB`): bf_emma (default), bf_alice, bf_isabella, bf_lily, bm_daniel, bm_fable, bm_george, bm_lewis.

## Audio formats

`NanoTts.Audio` encodes float samples into an `IBufferWriter<byte>` (an `ArrayBufferWriter`, or ASP.NET Core's
`Response.BodyWriter`) one block at a time, so audio can be sent while it is still being rendered:

| Encoder | Content type | Notes |
|---|---|---|
| `Pcm16Encoder` | `application/octet-stream` | raw 16-bit little-endian samples (SIMD conversion); what Web Audio wants |
| `WavEncoder` | `audio/wav` | PCM16 WAV; with no length given, the header's sizes are 0xFFFFFFFF, which players read as "until the end of the stream" |
| `OggOpusEncoder` | `audio/ogg; codecs=opus` | Ogg Opus (RFC 7845) in pure C# through [Concentus](https://github.com/lostromb/concentus); 32 kbit/s by default, ~12× smaller than PCM; one Ogg page per `Encode` call so each block can be flushed at once |

```csharp
using NanoTts.Audio;

using var encoder = AudioEncoder.Create("opus", tts.SampleRate);   // "wav", "pcm" or "opus"
encoder.WriteHeader(output);
foreach (var block in tts.StreamBlocks(text, "af_heart"))
    encoder.Encode(block.Span, output);                             // then flush output
encoder.Complete(output);

encoder.EncodeAll(audio, fileStream);                              // a whole clip at once
```

Opus costs CPU: on 15.9 s of speech, encoding at the default complexity 3 takes ~115 ms, about as long as rendering it
(complexity 10: ~280 ms; 0: ~35 ms, audibly worse). PCM16 and WAV take well under a millisecond. Use Opus when the
bandwidth matters (the internet, mobile), PCM on a LAN. `Wav.Write` and the CLI's output extension (`.wav`, `.opus`,
`.pcm`) use the same encoders.

## Streaming to a browser

There is no single "audio streaming standard" for this; the two usual shapes, both in
[`samples/NanoTts.Server`](samples/NanoTts.Server) (ASP.NET Core, minimal API, with a test page):

* **Progressive HTTP** — `GET /api/speak?text=…&voice=af_heart&speed=1&format=opus|wav|pcm` returns the audio as a
  chunked response, flushed after every block. Point an `<audio>` element at the URL and the browser decodes and buffers
  it; nothing else is needed on the client, and it caches, seeks and works through any proxy (send
  `X-Accel-Buffering: no` / disable response buffering on the way). The server sends the first Opus page ~75 ms after the
  request, but the media element itself waits for half a second or so of audio before it starts playing.
* **WebSocket + AudioWorklet** — `/ws` takes `{"type":"speak","id":1,"text":"…","voice":"…","speed":1}` and answers
  `{"type":"start","sampleRate":24000}`, then for each chunk `{"type":"chunk","index","text","phonemes","sample"}`
  followed by binary messages of 16-bit PCM, then `{"type":"end","samples"}`. A new `speak` or `{"type":"cancel"}`
  stops the current one. The page's `pcm-player.js` worklet queues the blocks in an `AudioContext` created at 24 kHz,
  so playback starts as soon as the first block lands (~130 ms after the click on a warm server, for a 510-phoneme first
  chunk), and the chunk events give live captions. Use this for conversational and low-latency uses.

```
dotnet run -c Release --project samples/NanoTts.Server     # then open the printed URL
```

The server renders on request threads behind a semaphore of one stream per core (synthesis is CPU-bound), stops
rendering when the client disconnects (`RequestAborted`), and warms the model up at start-up. Browsers only start
audio after a user gesture, hence the page's Speak buttons.

## Performance

One thread of an Intel Xeon at 2.3 GHz (AVX-512), .NET 11, BenchmarkDotNet
(`bench/NanoTts.Benchmarks`):

| | Text | Audio | Time | Real time | Allocated |
|---|---|---:|---:|---:|---:|
| Text → audio (`Speak`) | "Hello from a very small model." | 2.3 s | 20.5 ms | 114× | 16 KB |
| Phonemes → audio (`Synthesize`) | same | 2.3 s | 19.7 ms | 118× | 0 B |
| Text → phonemes (`Prepare`) | same | | 0.24 ms | | 16 KB |
| Text → audio (`Speak`) | a 210-character paragraph | 15.9 s | 143 ms | 111× | 99 KB |
| Phonemes → audio (`Synthesize`) | same | 15.9 s | 133 ms | 119× | 0 B |
| Text → phonemes (`Prepare`) | same | | 0.89 ms | | 99 KB |

The PyTorch reference takes ~45 ms for the sentence on the same machine. Where the time goes, and how it was cut:

- The STFTs run one frame per SIMD lane (`BatchFft`: Stockham radix 2/3/4/5, generic and Bluestein on 5-smooth
  lengths, real and imaginary planes so butterflies are plain vector arithmetic), two real frames per complex transform,
  skipping frames that are all zero.
- The creak jitter's 25 Hz low-pass of a whole utterance's noise keeps only L/960 bins, so it is computed exactly as
  short batched transforms over the frames (length chosen by cost) instead of two transforms of the utterance's length.
- PyTorch's generator (MT19937 and `randn`'s Box–Muller) lives on the stack, tempering and Box–Muller vectorized.
- Linear layers use a packed GEMM with a 4 × 2-vector FMA micro-kernel (AVX-512 or AVX2); the pulse trains, gains and
  phase rotations use vectorized `Exp`/`Log`/`SinCos`; scratch comes from `ArrayPool`, `stackalloc` and inline arrays.

`dotnet run -c Release --project bench/NanoTts.Benchmarks -- profile` prints a per-stage breakdown.

## Validation

`tests/NanoTts.Tests` checks the port against fixtures written by the reference implementation
([`tools/reference`](tools/reference)) running on the same float16 weights as the packages (widened to float32, as the
C# loader does), so the comparisons stay as tight as with the original weights:

- **Every layer** of both test sentences: the text side (embedding, convolutions, each attention repeat, durations,
  prosody), the mapper's blocks, the renderer's F0 bend, pulse train, noise, creak, STFTs, network blocks, gains and
  audio.
- **The front end**: spaCy tokens and tags, the g2p_en guesser, number words, and for 142 sentences in both accents
  every chunk's graphemes, phonemes, model ids and tags.
- **Text to audio** through the public API, and unit tests of the FFTs (against a naive DFT), the generator
  (against `torch.randn`) and the STFT round trip.
- **The packaged data**: every word table decodes to the upstream TSV (its SHA-256 is in the table), and the safetensors
  layouts decode exactly.

**float16 against the original float32 weights.** On 16 sentences across 8 voices, the audio differs from that of the
float32 weights by 1.3 dB of log-mel distance on average, about half of what changing the breath-noise seed does
(2.4 dB). Most of it comes from the model weights; the voices alone account for 0.6 dB. In one sentence of the 16 a
rounded phoneme duration flipped, making it 2 frames (25 ms) shorter. The front end's tags and phonemes are identical
on the whole 142-sentence corpus.

## Building

```
dotnet build NanoTts.slnx -c Release
dotnet test tests/NanoTts.Tests -c Release
```

The data the packages embed is in [`data/`](data) (19 MB): nothing is downloaded during the build.
[`tools/data/build_data.py`](tools/data/build_data.py) made it from a pinned revision of the upstream repository: it
downloads the files, checks their SHA-256, converts them, decodes each result again to check it against its source,
and records the source and its hash in each file. Run it again only to move to another revision. The formats, all
compressed with Brotli (`.br`, read with .NET's built-in `BrotliStream`, no new dependency):

| Data | Stored as | Upstream (gzip / raw) → here |
|---|---|---|
| Weights (model, tagger, g2p) | safetensors, float16, each tensor's high bytes then its low bytes | 13.1 / 6.3 / 3.3 MB → 5.5 / 2.7 / 1.4 MB |
| Voices | the same, each of a table's 510 rows stored as its difference from the previous one | 14.6 MB → 1.1 (US) + 0.4 (GB) MB |
| Lexicons, espeak-ng pronunciations | `.ntw`: entries front-coded (shared prefix with the previous word and pronunciation), phoneme symbols one byte each | 1.4–6.1 MB → 0.7–3.3 MB |
| tokenizer.json, Unicode tables | as they are | 285 / 88 KB → 49 / 41 KB |

The byte split and the row differences are recorded in the safetensors header (`"nanotts.layout"`) and undone by
`SafeTensors.Load`; the `.ntw` format is described in `build_data.py`. MessagePack was tried and came out larger than
these after compression. The cost is at load: the first synthesis in a process takes ~130 ms longer (~630 ms instead of
~490 ms, all data loaded), mostly decompression; later calls are unaffected. `EnglishLanguage` still accepts upstream's
`.tsv.gz` files and plain safetensors.

`.devops/build-nuget.yml` is the Azure DevOps pipeline that builds and publishes the four packages with a CalVer
version; it does not run the tests.

## License

Apache-2.0, as the model and Kokoro. The packages embed data under other licences (spaCy: MIT; espeak-ng-computed
pronunciations; Unicode data), and NanoTts depends on Concentus (BSD 3-clause, libopus): see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
