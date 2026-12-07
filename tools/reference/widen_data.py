"""Prepares a reference folder that runs the PyTorch reference on the packages' float16 weights, for dump_model.py.

    python tools/reference/widen_data.py <folder>

<folder> holds the upstream files (nano_tts.py, nano_frontend.py, config.json, frontend/...). Its nano-tts.safetensors,
voices.safetensors, frontend/tagger.safetensors and frontend/g2p.safetensors are replaced by data/'s float16 tensors
widened back to float32: the values the C# loader computes with.
"""
import os
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'data'))
from build_data import read_safetensors, write_safetensors  # noqa: E402

DATA = os.path.join(ROOT, 'data')
TARGETS = {
    'nano-tts.safetensors': ['model/nano-tts.safetensors.br'],
    'voices.safetensors': ['en-us/voices.safetensors.br', 'en-gb/voices.safetensors.br'],
    'frontend/tagger.safetensors': ['en/tagger.safetensors.br'],
    'frontend/g2p.safetensors': ['en/g2p.safetensors.br'],
}

folder = sys.argv[1]
for target, sources in TARGETS.items():
    tensors = {}
    for s in sources:
        tensors.update(read_safetensors(os.path.join(DATA, s)))
    tensors = {k: v.astype(np.float32) if v.dtype == np.float16 else v for k, v in tensors.items()}
    write_safetensors(os.path.join(folder, target), tensors, {'source': 'NanoTts data/ (float16), widened to float32'})
    print(target, len(tensors), 'tensors')
