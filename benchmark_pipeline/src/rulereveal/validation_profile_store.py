"""Persistence for the single active post-generation validation profile.

This is deliberately separate from any run's manifest.json, from
configs/*.yaml, and from the configuration-hash computation: editing
evaluation targets here can never modify a menu, a run's provenance, or a
configuration hash. See rulereveal.run_requirements for the confirmed
default targets this overrides on top of.

Only one active profile is supported for now ("Start with one editable
default validation profile; multiple named profiles can wait" -- future
work would give this module a name/slot argument).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_profile_overrides(path: Path) -> dict[str, Any]:
    """Return the saved override dict, or {} if none has been saved yet
    (or the file is corrupt -- never raises, since a corrupt/missing
    profile file should fall back to the confirmed defaults, not break
    evaluation).
    """
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def save_profile_overrides(path: Path, overrides: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(overrides, indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(path)
