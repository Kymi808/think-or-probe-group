"""Validation that remains active under python -O."""
import math
from collections.abc import Mapping
from types import MappingProxyType

class ContractError(ValueError):
    """An input violates a scientific or software contract."""

def require(condition, message):
    if not condition:
        raise ContractError(message)

def nonempty(value, name):
    require(isinstance(value, str) and bool(value.strip()), f'{name} must be nonempty')

def identifier(value):
    require(type(value) is int or (isinstance(value, str) and bool(value)), 'invalid identifier')

def integer(value, name, minimum=0):
    require(type(value) is int and value >= minimum, f'invalid {name}')

def finite(value, name, minimum=None):
    require(type(value) in (int, float) and math.isfinite(value), f'nonfinite {name}')
    if minimum is not None:
        require(value >= minimum, f'negative {name}')

def frozen_mapping(value):
    require(isinstance(value, Mapping), 'expected a mapping')
    require(all((isinstance(key, str) for key in value)), 'mapping keys must be strings')
    return MappingProxyType(dict(value))
