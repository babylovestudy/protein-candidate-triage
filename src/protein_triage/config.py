"""Configuration loader from YAML files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load default config, optionally overridden by a user-provided config."""
    default = Path(__file__).resolve().parent.parent.parent / "configs" / "default.yaml"
    cfg = load_config(default)
    if config_path:
        override = load_config(config_path)
        _deep_merge(cfg, override)
    return cfg


def _deep_merge(base: dict, override: dict) -> None:
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
