using NanoTts.Model;
namespace NanoTts.Text;

/// <summary>
/// A chunk as the model reads it: phoneme ids and one tag id per phoneme (the word's part-of-speech tag, &lt;sp&gt; for the
/// space after a word), each with a 0 at both ends. Port of nano_frontend.model_input.
/// </summary>
public sealed class ModelInput
{
    public ModelInput(int[] ids, int[] tags)
    {
        if (ids.Length != tags.Length) throw new ArgumentException("ids and tags differ in length");
        Ids = ids;
        Tags = tags;
    }

    public int[] Ids { get; }
    public int[] Tags { get; }

    /// <summary>The model input for a chunk, or null for a chunk without phonemes.</summary>
    public static ModelInput? From(PhonemeChunk chunk, ModelConfig config)
    {
        if (chunk.Phonemes.Length == 0) return null;
        var vocab = config.Vocab;
        var tagset = config.Tags;
        var ids = new List<int>(chunk.Phonemes.Length + 2) { 0 };
        foreach (var r in chunk.Phonemes.EnumerateRunes())
            if (vocab.TryGetValue(r.ToString(), out int id)) ids.Add(id);
        ids.Add(0);
        int sp = tagset["<sp>"];
        var tags = new List<int>(ids.Count) { 0 };
        foreach (var t in chunk.Tokens)
        {
            int tag = tagset.GetValueOrDefault(string.IsNullOrEmpty(t.Tag) ? "<none>" : t.Tag, 0);
            foreach (var r in t.Phonemes.EnumerateRunes())
                if (vocab.ContainsKey(r.ToString())) tags.Add(tag);
            if (t.Whitespace) tags.Add(sp);
        }
        while (tags.Count > 1 && tags[^1] == sp) tags.RemoveAt(tags.Count - 1);
        tags.Add(0);
        return new ModelInput(ids.ToArray(), tags.Count == ids.Count ? tags.ToArray() : new int[ids.Count]);
    }
}
