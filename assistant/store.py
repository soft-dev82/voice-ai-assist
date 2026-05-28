"""Tiny persistent store for per-machine user settings (e.g. the assistant's name).

Kept in a JSON file in the project root and gitignored, so each machine can have
its own settings without syncing them through Git.
"""

import json
import os

import config

_SETTINGS_PATH = os.path.join(config.PROJECT_ROOT, "user_settings.json")


def _load() -> dict:
    try:
        with open(_SETTINGS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save(data: dict):
    with open(_SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get_assistant_name() -> str | None:
    return _load().get("assistant_name")


def set_assistant_name(name: str):
    data = _load()
    data["assistant_name"] = name.strip()
    _save(data)
