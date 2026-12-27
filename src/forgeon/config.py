"""Strict settings: YAML files checked against dataclasses, each with a stable hash."""

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import get_type_hints

import yaml


class ConfigError(ValueError):
    """A settings file is wrong. The message names the setting."""


@dataclasses.dataclass(frozen=True)
class SmokeConfig:
    name: str
    expected_devices: int
    seed: int = 0
    matrix_size: int = 4096
    steps_per_call: int = 50
    timed_calls: int = 5

    def __post_init__(self):
        for field in ("expected_devices", "matrix_size", "steps_per_call", "timed_calls"):
            if getattr(self, field) < 1:
                raise ConfigError(f"{field} must be at least 1")


class _UniqueKeyLoader(yaml.SafeLoader):
    """PyYAML silently keeps the last of two equal keys. This loader refuses them."""


def _mapping(loader, node):
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node)
        if key in seen:
            raise ConfigError(f"setting given twice: {key}")
        seen.add(key)
    return loader.construct_mapping(node, deep=True)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _convert(value, kind, where):
    if dataclasses.is_dataclass(kind):
        return from_dict(kind, value, where)
    if kind is float and not isinstance(value, bool):
        # YAML reads 3e-4 as text, so numbers in text form are accepted for floats.
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = math.nan
        if math.isfinite(number):
            return number
    elif type(value) is kind:
        return value
    raise ConfigError(f"{where}: expected {kind.__name__}, got {value!r}")


def from_dict(cls, values, where=""):
    if not isinstance(values, dict):
        raise ConfigError(f"{where or 'config'}: expected a group of settings, got {values!r}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(str(k) for k in values if k not in fields)
    if unknown:
        raise ConfigError(
            f"unknown settings in {where or cls.__name__}: {', '.join(unknown)}. "
            f"Allowed: {', '.join(fields)}"
        )
    required = {
        n
        for n, f in fields.items()
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
    }
    missing = sorted(required - values.keys())
    if missing:
        raise ConfigError(f"missing settings in {where or cls.__name__}: {', '.join(missing)}")
    hints = get_type_hints(cls)
    prefix = f"{where}." if where else ""
    return cls(**{k: _convert(v, hints[k], prefix + k) for k, v in values.items()})


def load_config(path, cls):
    with open(path, encoding="utf-8") as handle:
        return from_dict(cls, yaml.load(handle, Loader=_UniqueKeyLoader))


def config_hash(config) -> str:
    """Hash of every setting, defaults included. Order and formatting do not matter."""
    text = json.dumps(dataclasses.asdict(config), sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]
