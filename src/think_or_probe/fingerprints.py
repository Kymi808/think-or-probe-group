"""Canonical, domain-separated fingerprints; no process-dependent hash()."""
import dataclasses
import hashlib
import json
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from .validation import ContractError, finite, nonempty

def canonical(value):
    if isinstance(value, Enum):
        return canonical(value.value)
    if dataclasses.is_dataclass(value) and (not isinstance(value, type)):
        return {field.name: canonical(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        if not all((isinstance(key, str) for key in value)):
            raise ContractError('canonical mapping keys must be strings')
        return {key: canonical(item) for key, item in sorted(value.items())}
    if isinstance(value, (set, frozenset)):
        return {'$set': sorted((canonical(item) for item in value), key=_dump)}
    if isinstance(value, (tuple, list)):
        return [canonical(item) for item in value]
    if type(value) is float:
        finite(value, 'fingerprint input')
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ContractError(f'unsupported fingerprint type: {type(value).__name__}')

def _dump(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)

def canonical_json(value):
    return _dump(canonical(value))

def fingerprint(value, *, namespace):
    nonempty(namespace, 'fingerprint namespace')
    return hashlib.sha256(_dump(['v2.fingerprint.v1', namespace, _typed(value)]).encode()).hexdigest()

def _typed(value):
    """Preserve container/schema types so a set cannot alias a user dictionary."""
    if isinstance(value, Enum):
        return ['enum', type(value).__qualname__, _typed(value.value)]
    if dataclasses.is_dataclass(value) and (not isinstance(value, type)):
        return ['record', type(value).__qualname__, [[field.name, _typed(getattr(value, field.name))] for field in dataclasses.fields(value)]]
    if isinstance(value, Mapping):
        if not all((isinstance(key, str) for key in value)):
            raise ContractError('fingerprint mapping keys must be strings')
        return ['mapping', [[key, _typed(item)] for key, item in sorted(value.items())]]
    if isinstance(value, (set, frozenset)):
        return ['set', sorted((_typed(item) for item in value), key=_dump)]
    if isinstance(value, (tuple, list)):
        return ['sequence', [_typed(item) for item in value]]
    return [type(value).__name__, canonical(value)]

def file_fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()
