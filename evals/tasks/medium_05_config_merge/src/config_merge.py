"""Recursive dictionary merge for layered configuration."""

from __future__ import annotations

from typing import Any


def deep_merge(defaults: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict merging override on top of defaults without mutating either input."""
    merged = dict(defaults)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            target = merged[key]
            for sub_key, sub_val in value.items():
                if sub_key in target and isinstance(target[sub_key], dict) and isinstance(
                    sub_val, dict
                ):
                    target[sub_key] = deep_merge(target[sub_key], sub_val)
                else:
                    target[sub_key] = sub_val
        else:
            merged[key] = value
    return merged
