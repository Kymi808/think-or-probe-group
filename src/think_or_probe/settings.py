import hashlib
import json
from pathlib import Path
import numpy as np

SOURCES = ('dense', 'co_visitation', 'popularity', 'category')


def load_array(path):
    # Keep the file mapping without propagating the memmap subclass into math.
    return np.asarray(np.load(path, mmap_mode='r', allow_pickle=False))


def array_hash(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str((value.shape, value.dtype.str)).encode() + value.tobytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def bundle_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Artifact path must stay inside the bundle')
    return path


def verify_bundle(root):
    manifest = read_json(Path(root) / 'manifest.json')
    if manifest['format'] != 'think-or-probe.bundle.1' or manifest['final_test_responses_included']:
        raise ValueError('Unsupported bundle')
    for name, expected in manifest['files'].items():
        if file_hash(bundle_path(root, name)) != expected:
            raise ValueError(f'Artifact checksum mismatch: {name}')
    return len(manifest['files'])
