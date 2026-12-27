import dataclasses

import pytest

from forgeon.config import ConfigError, SmokeConfig, config_hash, from_dict, load_config, repo_root


def write(tmp_path, text):
    path = tmp_path / "c.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_unknown_setting_is_named(tmp_path):
    path = write(tmp_path, "name: a\nexpected_devices: 8\nlearning_rat: 1\n")
    with pytest.raises(ConfigError, match="learning_rat"):
        load_config(path, SmokeConfig)


@pytest.mark.parametrize(
    "text, message",
    [
        ("name: a\n", "missing.*expected_devices"),
        ("name: a\nexpected_devices: eight\n", "expected int"),
        ("name: a\nexpected_devices: true\n", "expected int"),
        ("name: a\nexpected_devices: 0\n", "at least 1"),
        ("name: a\nexpected_devices: 8\nseed: 1\nseed: 2\n", "twice: seed"),
        ("", "expected a group"),
    ],
)
def test_bad_files_are_rejected(tmp_path, text, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, text), SmokeConfig)


def test_hash_ignores_order_and_defaults_but_not_values(tmp_path):
    a = load_config(write(tmp_path, "name: a\nexpected_devices: 8\n"), SmokeConfig)
    b = load_config(write(tmp_path, "seed: 0  # same\nexpected_devices: 8\nname: a\n"), SmokeConfig)
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash(dataclasses.replace(a, seed=1))


@dataclasses.dataclass(frozen=True)
class Inner:
    rate: float


@dataclasses.dataclass(frozen=True)
class Outer:
    inner: Inner


def test_nested_settings_and_scientific_notation():
    a = from_dict(Outer, {"inner": {"rate": "3e-4"}})
    assert a.inner.rate == 3e-4
    assert config_hash(a) == config_hash(Outer(Inner(0.0003)))
    with pytest.raises(ConfigError, match="inner.rate"):
        from_dict(Outer, {"inner": {"rate": "fast"}})
    with pytest.raises(ConfigError, match="inner.*speed"):
        from_dict(Outer, {"inner": {"speed": 1.0}})


def test_shipped_config_is_valid():
    assert load_config(repo_root() / "configs/smoke.yaml", SmokeConfig).expected_devices == 8
