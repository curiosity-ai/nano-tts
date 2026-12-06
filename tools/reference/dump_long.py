"""Writes tests/NanoTts.Tests/Fixtures/frontend/long.json: a paragraph over 510 phonemes and the chunks nano_frontend.py
splits it into, for both accents.

    python dump_long.py <folder with nano_frontend.py and frontend/> <text file> <out.json>
"""
import json
import sys

sys.path.insert(0, sys.argv[1])
import nano_frontend as fe  # noqa: E402

text = open(sys.argv[2], encoding='utf-8').read()
out = {'text': text}
for lang in 'ab':
    out[lang] = [c.phonemes for c in fe.Frontend(lang, sys.argv[1] + '/frontend')(text)]
json.dump(out, open(sys.argv[3], 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
