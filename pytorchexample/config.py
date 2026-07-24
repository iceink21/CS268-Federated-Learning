"""Runtime configuration shared by Flower entry points and local scripts."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

DEFAULTS: dict[str, Any] = {
    "num-server-rounds": 100,
    "fraction-evaluate": 0.5,
    "local-epochs": 2,
    "learning-rate": 0.05,
    "batch-size": 128,
    "save-model": True,
    "output-dir": "artifacts",
    "seed": 42,
    "device": "cpu",
    "early-stop-patience": 7,
    "early-stop-min-delta": 0.001,
    "max-train-samples": 0,
    "max-validation-samples": 0,
    "max-test-samples": 0,
}

_ENV_KEYS = {
    key: "FL_" + key.upper().replace("-", "_") for key in DEFAULTS
}


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def _coerce(value: Any, template: Any) -> Any:
    if isinstance(template, bool):
        return value if isinstance(value, bool) else _parse_bool(str(value))
    if isinstance(template, int) and not isinstance(template, bool):
        return int(value)
    if isinstance(template, float):
        return float(value)
    return str(value)


def get_config(run_config: Mapping[str, Any], key: str) -> Any:
    """Read one setting with priority: environment, Flower context, default."""

    if key not in DEFAULTS:
        raise KeyError(f"Unknown configuration key: {key}")

    template = DEFAULTS[key]
    env_value = os.getenv(_ENV_KEYS[key])
    if env_value is not None:
        return _coerce(env_value, template)
    if key in run_config:
        return _coerce(run_config[key], template)
    return template


def set_environment(overrides: Mapping[str, Any]) -> None:
    """Expose local-script overrides to ServerApp and Ray ClientApp workers."""

    for key, value in overrides.items():
        if key not in DEFAULTS:
            raise KeyError(f"Unknown configuration key: {key}")
        os.environ[_ENV_KEYS[key]] = str(value)
