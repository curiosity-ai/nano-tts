"""Builds the repository's data/ folder from the pinned upstream revision of
https://huggingface.co/drmhse/nano-edge-tts-standalone. Not part of the build: run it only to move to another revision.

    python tools/data/build_data.py [--cache DIR]

Downloads each file once into the cache (default: artifacts/hf/<revision>/), checks its SHA-256, then writes data/:
float32 safetensors are stored as float16 (the loader widens them back; values are rounded to 11 significant bits) and
voices.safetensors is split by accent. Text files are copied as they are. Needs numpy only.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import urllib.request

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

# data/ path -> (upstream path, how)
OUTPUTS = {
    'model/nano-tts.safetensors': ('nano-tts.safetensors', 'f16'),
    'model/config.json': ('config.json', 'copy'),
    'en/tokenizer.json': ('frontend/tokenizer.json', 'copy'),
    'en/tagger.json': ('frontend/tagger.json', 'copy'),
    'en/tagger.safetensors': ('frontend/tagger.safetensors', 'f16'),
    'en/g2p.safetensors': ('frontend/g2p.safetensors', 'f16'),
    'en/g2p.LICENSE': ('frontend/g2p.LICENSE', 'copy'),
    'en-us/lexicon.tsv.gz': ('frontend/lexicon-us.tsv.gz', 'copy'),
    'en-us/espeak.tsv.gz': ('frontend/espeak-us.tsv.gz', 'copy'),
    'en-us/voices.safetensors': ('voices.safetensors', ('af_', 'am_')),
    'en-gb/lexicon.tsv.gz': ('frontend/lexicon-gb.tsv.gz', 'copy'),
    'en-gb/espeak.tsv.gz': ('frontend/espeak-gb.tsv.gz', 'copy'),
    'en-gb/voices.safetensors': ('voices.safetensors', ('bf_', 'bm_')),
}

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


def read_safetensors(path):
    b = open(path, 'rb').read()
    n = struct.unpack('<Q', b[:8])[0]
    header = json.loads(b[8:8 + n])
    tensors = {}
    for k, v in header.items():
        if k == '__metadata__':
            continue
        a, e = v['data_offsets']
        tensors[k] = np.frombuffer(b[8 + n + a:8 + n + e], dtype=DTYPES[v['dtype']]).reshape(v['shape'])
    return tensors


def write_safetensors(path, tensors, metadata):
    header, offset, blobs = {'__metadata__': metadata}, 0, []
    for k in sorted(tensors):
        t = np.ascontiguousarray(tensors[k])
        blob = t.astype(t.dtype.newbyteorder('<')).tobytes()
        header[k] = {'dtype': NAMES[t.dtype], 'shape': list(t.shape), 'data_offsets': [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    h = json.dumps(header, separators=(',', ':')).encode()
    h += b' ' * (-len(h) % 8)
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(h)))
        f.write(h)
        for blob in blobs:
            f.write(blob)


def to_f16(tensors):
    out = {}
    for k, t in tensors.items():
        if t.dtype == np.float32:
            if np.abs(t).max() >= 65504:
                sys.exit(f'{k}: out of float16 range')
            t = t.astype(np.float16)
        out[k] = t
    return out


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
        elif how == 'f16':
            write_safetensors(dest, to_f16(read_safetensors(path)), meta)
        else:  # voices of one accent
            voices = {k: v for k, v in read_safetensors(path).items() if k.startswith(how)}
            write_safetensors(dest, to_f16(voices), meta)
        print(f'{out:28s} {os.path.getsize(dest):>10,d} B')


if __name__ == '__main__':
    main()
