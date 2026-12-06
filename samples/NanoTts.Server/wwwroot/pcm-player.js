// AudioWorklet that plays 16-bit PCM pushed from the page, through a growing queue of blocks.
// Messages in: ArrayBuffer (s16le samples at the context's rate) | {type: "clear"} | {type: "end"}.
// Messages out: {type: "started"} on the first sample played, {type: "played", samples} every ~100 ms,
// {type: "drained"} once "end" was sent and the queue ran dry.
class PcmPlayer extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];      // Float32Array blocks
    this.offset = 0;      // read position in queue[0]
    this.played = 0;
    this.ended = false;
    this.started = false;
    this.lastReport = 0;
    this.port.onmessage = (e) => {
      const d = e.data;
      if (d instanceof ArrayBuffer) {
        const pcm = new Int16Array(d);
        const f = new Float32Array(pcm.length);
        for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;
        this.queue.push(f);
      } else if (d.type === "clear") {
        this.queue = []; this.offset = 0; this.played = 0; this.ended = false; this.started = false;
      } else if (d.type === "end") {
        this.ended = true;
      }
    };
  }

  process(inputs, outputs) {
    const out = outputs[0][0];
    let i = 0;
    while (i < out.length && this.queue.length) {
      const block = this.queue[0];
      const n = Math.min(out.length - i, block.length - this.offset);
      out.set(block.subarray(this.offset, this.offset + n), i);
      i += n; this.offset += n;
      if (this.offset === block.length) { this.queue.shift(); this.offset = 0; }
    }
    out.fill(0, i);
    if (i > 0 && !this.started) { this.started = true; this.port.postMessage({ type: "started" }); }
    this.played += i;
    if (this.played - this.lastReport >= sampleRate / 10) {
      this.lastReport = this.played;
      this.port.postMessage({ type: "played", samples: this.played });
    }
    if (this.ended && !this.queue.length) {
      this.ended = false;
      this.port.postMessage({ type: "played", samples: this.played });
      this.port.postMessage({ type: "drained" });
    }
    return true;
  }
}
registerProcessor("pcm-player", PcmPlayer);
