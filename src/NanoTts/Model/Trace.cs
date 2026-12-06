namespace NanoTts.Model;

/// <summary>Receives named intermediate tensors (for layer-by-layer checks against the reference). Null in normal use.</summary>
internal delegate void Tracer(string name, ReadOnlySpan<float> data);
