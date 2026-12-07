"""Builds the repository's data/ folder from the pinned upstream revision of
https://huggingface.co/drmhse/nano-edge-tts-standalone. Not part of the build: run it only to move to another revision.

    python tools/data/build_data.py [--cache DIR]

Downloads each file once into the cache (default: artifacts/hf/<revision>/), checks its SHA-256, then writes data/.
Large files are compressed with Brotli (.br, which .NET reads with its built-in BrotliStream):

- safetensors: float32 stored as float16 (the loader widens them back; values are rounded to 11 significant bits). Each
  float16 tensor's bytes are split into a plane of high bytes then one of low bytes, and for the voices each row is
  stored as its difference from the previous row (as 16-bit integers, mod 2^16): the header's "nanotts.layout" metadata
  says which. It is a safetensors file again once those are undone. voices.safetensors is split by accent.
- word tables (lexicons, espeak-ng pronunciations): the .ntw format below, about half the size of the gzipped TSV.
- tokenizer.json: as it is, compressed; the small files are copied.

Every output is decoded again and checked against its source. Needs numpy and brotli (pip install numpy brotli).

The .ntw word table, before compression:

    NTW1                          magic and version
    <metadata JSON>\\n             source, source_sha256; tsv_sha256, tsv_bytes, lines (of the TSV it encodes)
    <symbols>\\n                   the characters the values are made of (UTF-8); symbol i is written as byte 32 + i
    <groups: 1 byte>
    then per group: <tag>\\n <entries: int32 LE> and per entry
        <p: 1 byte> <value suffix: symbol bytes> \\t <q: 1 byte> <key suffix: UTF-8> \\n

The value is the previous entry's first p symbols followed by the suffix, the key the previous key's first q bytes
followed by the suffix (both start empty in each group). Value bytes are at least 32 and keys hold no tab or newline,
so the separators are unambiguous. The TSV encoded has one line per entry, in file order: "tag\\tkey\\tvalue", or
"key\\tvalue" when the tag is empty.
"""
import argparse
import gzip
import hashlib
import io
import json
import os
import shutil
import struct
import sys
import urllib.request

import brotli
import numpy as np

REPO = 'drmhse/nano-edge-tts-standalone'
REVISION = '74ec0d16e3271ff5db552502651ce0b98c6fe6a1'

# upstream path -> SHA-256 of the upstream file
UPSTREAM = {
    'nano-tts.safetensors': '59116c8a59989908812531a3a20fc7922d709538f269120a27da07eaafb9158f',
    'config.json': '07a427c064a8ccec23c6b6a310a40dc39f7ad26f61e1a5653796358a670fa590',
    'voices.safetensors': '792976381ed89db1102fd8e07dd925d5225ec0689bec01ce4805b949b24c795c',
    'frontend/tokenizer.json': 'a77a7cd75d30205d793974c1f0630480d56c3f710fa43256dbb17861ea812202',
    'frontend/tagger.json': '0298b01f19d2a6b54e3c7d52a372b9d16eafcfe41a8ea1dd1f5ee84867c8376a',
    'frontend/tagger.safetensors': 'f22b72c88cb801ad28621ace4b607815e87a08f3388a62d521773ebfb472ca4a',
    'frontend/g2p.safetensors': 'a6d11170f62732f85dd5187031320973a994cc2893697bab62512f488c44cd38',
    'frontend/g2p.LICENSE': 'b40930bbcf80744c86c46a12bc9da056641d722716c378f5659b9e555ef833e1',
    'frontend/lexicon-us.tsv.gz': '654a407e7b485982807cad5f521f9313c6f24c57a322b29cfe71a12de935a4b1',
    'frontend/espeak-us.tsv.gz': '619bb09ef33f010dca599f1f1750e01fae31fc0cb5e1c275e6d6a0b6a25e334a',
    'frontend/lexicon-gb.tsv.gz': 'ba3f1be6bd99371d3bcd963d838ffe4f2b6b2d345e286127cb9d21b51acdf3e1',
    'frontend/espeak-gb.tsv.gz': '0b739a978f9982050e8f64ce7bad038710006d86b3d4f135547e31a9af4a75e2',
}

PLANAR, VOICES = ('planar',), ('rowdelta', 'planar')

# data/ path -> (upstream path, how)
OUTPUTS = {
    'model/nano-tts.safetensors.br': ('nano-tts.safetensors', PLANAR),
    'model/config.json': ('config.json', 'copy'),
    'en/tokenizer.json.br': ('frontend/tokenizer.json', 'brotli'),
    'en/tagger.json': ('frontend/tagger.json', 'copy'),
    'en/tagger.safetensors.br': ('frontend/tagger.safetensors', PLANAR),
    'en/g2p.safetensors.br': ('frontend/g2p.safetensors', PLANAR),
    'en/g2p.LICENSE': ('frontend/g2p.LICENSE', 'copy'),
    'en-us/lexicon.ntw.br': ('frontend/lexicon-us.tsv.gz', 'words'),
    'en-us/espeak.ntw.br': ('frontend/espeak-us.tsv.gz', 'words'),
    'en-us/voices.safetensors.br': ('voices.safetensors', ('af_', 'am_')),
    'en-gb/lexicon.ntw.br': ('frontend/lexicon-gb.tsv.gz', 'words'),
    'en-gb/espeak.ntw.br': ('frontend/espeak-gb.tsv.gz', 'words'),
    'en-gb/voices.safetensors.br': ('voices.safetensors', ('bf_', 'bm_')),
}

LAYOUT = 'nanotts.layout'
DTYPES = {'F32': np.float32, 'F16': np.float16, 'I32': np.int32, 'I64': np.int64}
NAMES = {np.dtype(v): k for k, v in DTYPES.items()}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fetch(cache, name):
    path = os.path.join(cache, name)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        url = f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}'
        print('downloading', url)
        with urllib.request.urlopen(url) as r, open(path + '.part', 'wb') as f:
            shutil.copyfileobj(r, f)
        os.replace(path + '.part', path)
    if sha256(path) != UPSTREAM[name]:
        sys.exit(f'{name}: SHA-256 mismatch')
    return path


def compress(b):
    return brotli.compress(b, quality=11, lgwin=24)


# ------------------------------------------------------------------------------------------------------ safetensors

def read_safetensors(path):
    """A safetensors file, or a .br one of data/ with its layout undone -> {name: array}."""
    b = open(path, 'rb').read()
    if path.endswith('.br'):
        b = brotli.decompress(b)
    n = struct.unpack('<Q', b[:8])[0]
    header = json.loads(b[8:8 + n])
    layout = header.get('__metadata__', {}).get(LAYOUT, '').split(',')
    tensors = {}
    for k, v in header.items():
        if k == '__metadata__':
            continue
        a, e = v['data_offsets']
        raw = b[8 + n + a:8 + n + e]
        if v['dtype'] == 'F16' and 'planar' in layout:
            m = len(raw) // 2
            hi = np.frombuffer(raw[:m], np.uint8).astype(np.uint16)
            raw = ((hi << 8) | np.frombuffer(raw[m:], np.uint8)).astype('<u2').tobytes()
        t = np.frombuffer(raw, dtype=DTYPES[v['dtype']]).reshape(v['shape'])
        if v['dtype'] == 'F16' and 'rowdelta' in layout and t.ndim >= 2:
            rows = t.view(np.uint16).reshape(t.shape[0], -1)
            t = np.cumsum(rows, axis=0, dtype=np.uint16).view(np.float16).reshape(t.shape)
        tensors[k] = t
    return tensors


def write_safetensors(path, tensors, metadata, layout=()):
    """Writes a safetensors file; with a layout its float16 tensors are stored so and the file is Brotli-compressed."""
    if layout:
        metadata = dict(metadata, **{LAYOUT: ','.join(layout)})
    header, offset, blobs = {'__metadata__': metadata}, 0, []
    for k in sorted(tensors):
        t = np.ascontiguousarray(tensors[k])
        blob = t.astype(t.dtype.newbyteorder('<')).tobytes()
        if t.dtype == np.float16 and layout:
            bits = t.view(np.uint16)
            if 'rowdelta' in layout and t.ndim >= 2:
                rows = bits.reshape(t.shape[0], -1)
                bits = np.concatenate([rows[:1], rows[1:] - rows[:-1]])  # uint16: mod 2^16
            bits = bits.ravel()
            blob = (bits >> 8).astype(np.uint8).tobytes() + (bits & 0xff).astype(np.uint8).tobytes()
        header[k] = {'dtype': NAMES[t.dtype], 'shape': list(t.shape), 'data_offsets': [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    h = json.dumps(header, separators=(',', ':')).encode()
    h += b' ' * (-len(h) % 8)
    data = struct.pack('<Q', len(h)) + h + b''.join(blobs)
    with open(path, 'wb') as f:
        f.write(compress(data) if layout else data)


def to_f16(tensors):
    out = {}
    for k, t in tensors.items():
        if t.dtype == np.float32:
            if np.abs(t).max() >= 65504:
                sys.exit(f'{k}: out of float16 range')
            t = t.astype(np.float16)
        out[k] = t
    return out


# ------------------------------------------------------------------------------------------------------ word tables

def common_prefix(a, b):
    k, n = 0, min(len(a), len(b), 255)
    while k < n and a[k] == b[k]:
        k += 1
    return k


def write_words(path, tsv, metadata):
    """A TSV word table ("key\\tvalue" or "tag\\tkey\\tvalue" lines, each tag's lines together) -> .ntw.br."""
    lines = tsv.decode('utf-8').split('\n')
    if lines[-1] == '':
        lines.pop()
    rows = [line.split('\t') for line in lines]
    width = len(rows[0])
    if width not in (2, 3) or any(len(r) != width for r in rows):
        sys.exit(f'{path}: not a TSV of two or three columns')
    groups = []  # (tag, [(key, value)])
    for r in rows:
        tag, key, value = ('', r[0], r[1]) if width == 2 else r
        if not groups or groups[-1][0] != tag:
            groups.append((tag, []))
        groups[-1][1].append((key, value))
    if len({g[0] for g in groups}) != len(groups) or len(groups) > 255:
        sys.exit(f'{path}: the lines of a tag are not together')
    symbols = sorted({c for _, entries in groups for _, v in entries for c in v})
    if len(symbols) > 223:
        sys.exit(f'{path}: {len(symbols)} symbols, at most 223')
    code = {c: 32 + i for i, c in enumerate(symbols)}
    out = io.BytesIO()
    out.write(b'NTW1')
    meta = dict(metadata, tsv_sha256=hashlib.sha256(tsv).hexdigest(), tsv_bytes=len(tsv), lines=len(rows))
    out.write(json.dumps(meta, separators=(',', ':')).encode() + b'\n')
    out.write(''.join(symbols).encode() + b'\n')
    out.write(bytes([len(groups)]))
    for tag, entries in groups:
        out.write(tag.encode() + b'\n')
        out.write(struct.pack('<i', len(entries)))
        pk = pv = b''
        for key, value in entries:
            k, v = key.encode(), bytes(code[c] for c in value)
            p, q = common_prefix(pv, v), common_prefix(pk, k)
            out.write(bytes([p]) + v[p:] + b'\t' + bytes([q]) + k[q:] + b'\n')
            pk, pv = k, v
    with open(path, 'wb') as f:
        f.write(compress(out.getvalue()))


def read_words(path):
    """A .ntw.br file -> the TSV it encodes."""
    b = brotli.decompress(open(path, 'rb').read())
    if b[:4] != b'NTW1':
        sys.exit(f'{path}: not a word table')
    i = b.index(b'\n', 4) + 1
    j = b.index(b'\n', i)
    symbols = [c.encode() for c in b[i:j].decode()]
    groups, i = b[j + 1], j + 2
    out = io.BytesIO()
    for _ in range(groups):
        j = b.index(b'\n', i)
        tag = b[i:j]
        count, i = struct.unpack('<i', b[j + 1:j + 5])[0], j + 5
        pk, pv = b'', b''
        for _ in range(count):
            t = b.index(b'\t', i + 1)
            pv = pv[:b[i]] + b[i + 1:t]
            e = b.index(b'\n', t + 2)
            pk = pk[:b[t + 1]] + b[t + 2:e]
            i = e + 1
            out.write((tag + b'\t' if tag else b'') + pk + b'\t' + b''.join(symbols[c - 32] for c in pv) + b'\n')
    return out.getvalue()


# ------------------------------------------------------------------------------------------------------ main

def main():
    root = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..'))
    p = argparse.ArgumentParser()
    p.add_argument('--cache', default=os.path.join(root, 'artifacts', 'hf', REVISION))
    args = p.parse_args()
    data = os.path.join(root, 'data')
    for out, (src, how) in OUTPUTS.items():
        path = fetch(args.cache, src)
        dest = os.path.join(data, out)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        meta = {'source': f'https://huggingface.co/{REPO}/blob/{REVISION}/{src}', 'source_sha256': UPSTREAM[src]}
        if how == 'copy':
            shutil.copyfile(path, dest)
        elif how == 'brotli':
            src_bytes = open(path, 'rb').read()
            with open(dest, 'wb') as f:
                f.write(compress(src_bytes))
            assert brotli.decompress(open(dest, 'rb').read()) == src_bytes, dest
        elif how == 'words':
            tsv = gzip.decompress(open(path, 'rb').read())
            write_words(dest, tsv, meta)
            assert read_words(dest) == tsv, dest
        else:  # float16 weights (a layout), or the voices of one accent (their name prefixes)
            tensors = read_safetensors(path)
            layout = how
            if how not in (PLANAR, VOICES):
                tensors, layout = {k: v for k, v in tensors.items() if k.startswith(how)}, VOICES
            tensors = to_f16(tensors)
            write_safetensors(dest, tensors, meta, layout)
            back = read_safetensors(dest)
            assert back.keys() == tensors.keys(), dest
            assert all(np.array_equal(back[k].view(np.uint16), tensors[k].view(np.uint16)) for k in tensors), dest
        print(f'{out:30s} {os.path.getsize(dest):>10,d} B')


if __name__ == '__main__':
    main()
