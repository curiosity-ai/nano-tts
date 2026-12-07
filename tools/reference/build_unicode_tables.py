"""Writes src/NanoTts.English/Data/unicode-norm.txt(.br): what the C# front end needs of Python's unicodedata for NFKD / NFKC
(string.Normalize is a no-op when .NET runs with invariant globalization, and this pins the Unicode version to Python's).

    D <cp> <cp> ...   full compatibility decomposition (NFKD) of one code point, where it differs from itself
    C <cp> <ccc>      canonical combining class, where not 0
    P <a> <b> <c>     primary composite: <a><b> composes to <c> (NFC)
"""
import sys
import unicodedata as u

out = []
for cp in range(0x110000):
    if 0xD800 <= cp < 0xE000:
        continue
    c = chr(cp)
    d = u.normalize('NFKD', c)
    if d != c:
        out.append('D %X %s' % (cp, ' '.join('%X' % ord(x) for x in d)))
    k = u.combining(c)
    if k:
        out.append('C %X %d' % (cp, k))
    nd = u.normalize('NFD', c)
    if len(nd) == 2 and u.normalize('NFC', nd) == c and nd != c:
        out.append('P %X %X %X' % (ord(nd[0]), ord(nd[1]), cp))
text = (f'# unicodedata {u.unidata_version}\n' + '\n'.join(out) + '\n').encode('ascii')
if sys.argv[1].endswith('.br'):  # as embedded: src/NanoTts.English/Data/unicode-norm.txt.br
    import brotli
    text = brotli.compress(text, quality=11, lgwin=24)
open(sys.argv[1], 'wb').write(text)
print(len(out), 'lines, unicode', u.unidata_version)
