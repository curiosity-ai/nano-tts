# Third-party notices

The NanoTts packages are a C# port of other people's work and embed their data. Their licences and credits follow.

## nano-edge-tts-standalone (model weights, configuration, voices, packaged front end)

<https://huggingface.co/drmhse/nano-edge-tts-standalone>, revision `74ec0d16e3271ff5db552502651ce0b98c6fe6a1`, by Mike
Chumba. Apache License 2.0. The NanoTts package embeds `nano-tts.safetensors` (converted to float16) and `config.json`;
the English packages embed the files of its `frontend/` folder (`tagger.safetensors` and `g2p.safetensors` converted to
float16) and the accent's voices of `voices.safetensors` (float16). The converted files are in this repository's `data/`
folder. This port follows `nano_tts.py` and
`nano_frontend.py` of that repository.

## Kokoro-82M and misaki

<https://huggingface.co/hexgrad/Kokoro-82M> and <https://github.com/hexgrad/misaki>, by hexgrad. Apache License 2.0. The
voices, the phoneme vocabulary, misaki's lexicons (`lexicon-us.tsv.gz`, `lexicon-gb.tsv.gz`) and the G2P rules ported in
NanoTts.English (Lexicon.cs, MisakiG2P.cs, the chunking in EnglishFrontend.cs) come from them.

## spaCy (en_core_web_sm)

<https://github.com/explosion/spaCy>, Explosion AI. MIT License. The tokenizer rules (`tokenizer.json`) and the
part-of-speech tagger's weights (`tagger.json`, `tagger.safetensors`) are data exported from `en_core_web_sm`; the
tokenizer and the thinc tagger are ported in SpacyTokenizer.cs and SpacyTagger.cs.

```
The MIT License (MIT)

Copyright (C) 2016-2024 ExplosionAI GmbH, 2016 spaCy GmbH, 2015 Matthew Honnibal

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## g2p_en

<https://github.com/Kyubyong/g2p>, Kyubyong Park & Jongseok Kim. Apache License 2.0 (`frontend/g2p.LICENSE` upstream).
The grapheme-to-phoneme network's weights (`g2p.safetensors`) and its decoder (Guesser.cs).

## num2words

<https://github.com/savoirfairelinux/num2words>. LGPL-2.1. NumberWords.cs reimplements the English cardinal, ordinal and
year readings misaki obtains from num2words; no num2words code is included.

## espeak-ng (precomputed pronunciations)

<https://github.com/espeak-ng/espeak-ng>. `espeak-us.tsv.gz` and `espeak-gb.tsv.gz` hold pronunciations computed with
espeak-ng (GPL-3.0) for a word list drawn from CMUdict (BSD-2-Clause), US first-name and surname lists (public domain),
English Wikipedia word frequencies (IlyaSemenov/wikipedia-word-frequency, MIT) and Project Gutenberg books, as published
in nano-edge-tts-standalone. No espeak-ng code is included in these packages.

## Unicode data

`unicode-norm.txt.gz` (NFKC/NFKD decompositions and combining classes, Unicode 15.1) is derived from the Unicode
Character Database. Unicode License v3, <https://www.unicode.org/license.txt>.

## Concentus (Opus)

<https://github.com/lostromb/concentus>: a pure C# port of libopus, used by `OggOpusEncoder`. The NanoTts
package depends on the Concentus NuGet package, under this licence:

```
Copyright (c) by various holding parties, including (but not limited to): 
Skype Limited, Xiph.Org Foundation, CSIRO, Microsoft Corporation,
Jean-Marc Valin, Gregory Maxwell, Mark Borgerding, Timothy B. Terriberry,
Logan Stromberg. All rights are reserved by their respective holders.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of Internet Society, IETF or IETF Trust, nor the
   names of specific contributors, may be used to endorse or promote
   products derived from this software without specific prior written
   permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


This repository and its redistributable packages contain independently compiled
versions of the Opus C reference library, which is maintained by Xiph.org and the
Opus open-source contributors. The source code for these libraries is freely available
at https://gitlab.xiph.org/xiph/opus/-/tags/v1.5.2, and all binaries are being
redistributed to you under the same terms of the general Opus license dictated above.
```
