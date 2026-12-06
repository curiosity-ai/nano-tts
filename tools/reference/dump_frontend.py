"""Reference outputs of the packaged front end (nano_frontend.py) for the C# port's tests:

    python dump_frontend.py <folder with nano_frontend.py, config.json, frontend/> <out.json>

For each sentence of CORPUS and both accents: spaCy-style tokens (text, trailing space), their tags, and the model input
of every chunk (graphemes, phonemes, ids, tags). Also the g2p network's guesses for made-up words and number reading.
"""
import json
import os
import sys

folder, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, folder)
import nano_frontend as nf  # noqa: E402

cfg = json.load(open(os.path.join(folder, 'config.json'), encoding='utf-8'))
data = os.path.join(folder, 'frontend')

CORPUS = [
    "Hello from a very small model.",
    "Hello there!",
    "Is it nine?",
    "The quick brown fox jumps over the lazy dog.",
    "She sells seashells by the seashore, doesn't she?",
    "I can't believe it's already 2024; time flies.",
    "Dr. Smith arrived at 3:30 p.m. on Jan. 5th, 1999.",
    "The U.S.A. and the U.K. signed the treaty in 1945.",
    "It costs $4.99, or £3.50, or €12 — your choice.",
    "We sold 1,234,567 units, a 12.5% increase over last year.",
    "Call me at 555-0123 or email john.doe@example.com.",
    "Visit https://www.example.com/path?query=1 for details.",
    "He said, \"I'll be back,\" and left.",
    "“Curly quotes” and ‘single ones’ work too.",
    "Wait... what?! Really…",
    "The 1st, 2nd, 3rd and 4th place winners got 100 points each.",
    "In the 1990s, CDs were popular; in the 2000s, MP3s.",
    "NASA's mission to Mars launched in July.",
    "James's car and the dogs' bowls were outside.",
    "They're going to the store, aren't they?",
    "Y'all should've seen it; it was rock 'n' roll.",
    "O'Brien met McBride and D'Angelo at McDonald's.",
    "The café served crème brûlée to the naïve tourists.",
    "Edmond Dantès escaped from the Château d'If.",
    "Blorptastic zyxomorphs quibbled vrandishly.",
    "The frobnicator glimbled the snarkwidget.",
    "A well-known, state-of-the-art, double-blind study.",
    "He read the book; she will read it tomorrow.",
    "I live near the river, but I don't live in it.",
    "The wind was too strong to wind the sail.",
    "Please present the present to the president.",
    "Use the [Kokoro](/kˈOkəɹO/) model for this.",
    "Temperatures hit 40°C, roughly 104 °F.",
    "Rock & roll + jazz = fun @ home.",
    "The ratio was 3/4, not 2/3.",
    "Version 2.0.1 was released on 2023-11-24.",
    "It's -5 degrees outside and 0.5 inches of snow fell.",
    "He scored 7 out of 10, i.e. seventy percent.",
    "e.g. apples, oranges, etc. are fruits.",
    "Mr. and Mrs. Jones live on Elm St. near Mt. Vernon.",
    "The CEO of IBM met the FBI and the CIA.",
    "iPhone, YouTube and JavaScript are camelCase words.",
    "OK, so what's the ETA on that PDF?",
    "Who? What? When? Where? Why? How?",
    "To be, or not to be: that is the question.",
    "Four score and seven years ago our fathers brought forth on this continent a new nation.",
    "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness.",
    "Call me Ishmael.",
    "The year 1066 changed England; so did 1215 and 1688.",
    "Room 101 is on floor 3, next to rooms 102 and 1003.",
    "My PIN is 0042 and my zip code is 90210.",
    "The answer is 42.",
    "Pi is approximately 3.14159.",
    "She ran 26.2 miles in 3 hours and 2 minutes.",
    "He bought 2 apples, 3 pears, and 12 eggs.",
    "In 2008, 70% of voters chose option B.",
    "The meeting is at 10am, not 10pm.",
    "I've got 99 problems.",
    "Shakespeare wrote 37 plays and 154 sonnets.",
    "The 21st century began in 2001.",
    "We're number 1!",
    "Read chapters 1-3 before Monday.",
    "The score was 3-2 in overtime.",
    "Turn left, then right, then left again.",
    "Hmm, uh, well... I'm not sure.",
    "Ouch! That hurt!",
    "Can you hear me now?",
    "The boy's toys made noise; the noisy boys enjoyed it.",
    "Voices and vices: pairs like these are easy to confuse.",
    "Strengths, twelfths and sixths are hard to say.",
    "The thesaurus had synonyms for rhythm.",
    "Colonel Kernel ate a quinoa quiche.",
    "Worcestershire sauce and Leicester Square.",
    "Antidisestablishmentarianism is a long word.",
    "Supercalifragilisticexpialidocious!",
    "The archaeologist examined the hieroglyphs.",
    "I read that she read the read receipts.",
    "Lead the way to the lead mine.",
    "They refuse to remove the refuse.",
    "The bandage was wound around the wound.",
    "The farm was used to produce produce.",
    "We must polish the Polish furniture.",
    "He could lead if he would get the lead out.",
    "Since there is no time like the present, he thought it was time to present the present.",
    "A minute is a minute amount of time.",
    "Does he have does?",
    "Used to it, he used the tool.",
    "An hour, an honest man, a unicorn, a European.",
    "The apple and the orange.",
    "Go to the end; go to it.",
    "I am here; am I?",
    "By and by, he walked by.",
    "In and out, in it goes.",
    "THE END.",
    "HELLO WORLD, THIS IS A TEST.",
    "Hello World This Is Title Case.",
    "the lowercase sentence without punctuation",
    "Tabs\tand  double  spaces.",
    "Line one.\nLine two.\n\nLine four.",
    "Parentheses (like these) and brackets [like those].",
    "Semicolons; colons: dashes – and em dashes — all here.",
    "Ellipsis... and more ellipsis…",
    "Emoji 😀 and symbols ★ should not crash.",
    "Ünïcödé façade résumé coöperate.",
    "Zoë and Chloë met Björk in Reykjavík.",
    "Tchaikovsky, Dvořák and Smetana composed music.",
    "Nguyen, Xiaoming and Siobhan are names.",
    "Brexit, Covid and selfie are newer words.",
    "#hashtag and @mention in a tweet.",
    "C++ and C# are programming languages.",
    "The R2-D2 and C-3PO droids.",
    "Area 51, Route 66 and Catch-22.",
    "UTF-8, MP4 and H264 are formats.",
    "x86, ARM64 and RISC-V CPUs.",
    "3D, 4K and 5G technologies.",
    "Their 2nd-quarter earnings rose 15%.",
    "Mid-1990s and late-2010s trends.",
    "He was 6'2\" tall and weighed 180lbs.",
    "It's 9:00 AM on Tuesday, March 3rd.",
    "The 'quoted' word and the \"double quoted\" word.",
    "Isn't it odd? Yes, it is; no, it isn't.",
    "Sir Arthur Conan Doyle wrote about Sherlock Holmes.",
    "The Thames flows through London.",
    "Aluminium or aluminum, colour or color.",
    "Schedule, tomato, and either are said differently.",
    "Mr. Brown's 3 cats ate 2.5 cans of tuna.",
    "St. Louis is in Missouri.",
    "Vs. or versus: Ali vs. Frazier.",
    "A.M. and P.M.",
    "a b c d e f g",
    "Hi.",
    "No.",
    "Yes!",
    "Ok",
    "1",
    "123",
    "$5",
    "50%",
    ".",
    "Quoth the Raven, 'Nevermore.'",
    "The dog barked; the cat meowed; the bird sang.",
    ("This is a much longer paragraph intended to test chunking, because the front end splits text into chunks of at "
     "most five hundred and ten phonemes, preferring to break at sentence punctuation first, then at colons and "
     "semicolons, and only then at commas and dashes. It keeps going for a while, with many words, clauses, and "
     "phrases; it talks about nothing in particular, but it does so at length. Eventually it should exceed the limit, "
     "and the chunker will have to decide where to cut it, which is exactly what we want to verify here, carefully."),
]
WORDS = ['blorptastic', 'zyxomorph', 'quibbled', 'vrandishly', 'snarkwidget', 'glimbled', 'frobnicator', 'xylophonist',
         'kubernetes', 'tensorsharp', 'huggingface', 'pytorch', 'nanotts', 'curiosity', 'dantes', 'zzz', 'a', 'brrr']
NUMBERS = [0, 1, 7, 13, 21, 42, 100, 101, 110, 999, 1000, 1001, 1066, 1999, 2000, 2001, 2024, 12345, 1000000, 1234567, -3]


def tok_dump(fe, text):
    g = fe.g2p
    pre, _, _ = nf.G2P.preprocess(text)
    doc = g.tokenizer(pre)
    tags = g.tagger(doc)
    return [[t.text, t.whitespace] for t in doc], tags


result = {'corpus': [], 'guesser': {}, 'numbers': {}}
fes = {lang: nf.Frontend(lang, data) for lang in 'ab'}
for text in CORPUS:
    entry = {'text': text}
    for lang, fe in fes.items():
        chunks = []
        for c in fe(text):
            mi = nf.model_input(c, cfg['vocab'], cfg['tags'])
            chunks.append({'graphemes': c.graphemes, 'phonemes': c.phonemes,
                           'ids': mi[0] if mi else None, 'tags': mi[1] if mi else None})
        entry[lang] = chunks
    # tokenizer and tagger on each line, as the front end runs them
    lines = [l for l in __import__('re').split(r'\n+', text.strip()) if l.strip()]
    entry['tokens'] = []
    entry['pos'] = []
    for l in lines:
        toks, tags = tok_dump(fes['a'], l)
        entry['tokens'].append(toks)
        entry['pos'].append(tags)
    result['corpus'].append(entry)
guesser = fes['a']._shared[data][2] if hasattr(fes['a'], '_shared') else nf.Frontend._shared[data][2]
for w in WORDS:
    result['guesser'][w] = [guesser.arpabet(w), guesser(w)]
for n in NUMBERS:
    result['numbers'][str(n)] = {'cardinal': nf.cardinal(n), 'ordinal': nf.ordinal(n) if n >= 0 else None, 'year': nf.year(n)}
json.dump(result, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
print(len(result['corpus']), 'sentences')
