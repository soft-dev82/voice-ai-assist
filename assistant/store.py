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


# --- generic settings (brain provider config, etc.) ---
def get_setting(key: str, default=None):
    return _load().get(key, default)


def set_setting(key: str, value):
    data = _load()
    data[key] = value
    _save(data)


# Defaults for the brain provider settings.
BRAIN_DEFAULTS = {
    "brain_mode": "auto",  # auto | local | cloud | keyword
    "ollama_base_url": "http://localhost:11434/v1",
    "ollama_model": "llama3.1",
    "cloud_base_url": "",
    "cloud_api_key": "",
    "cloud_model": "",
}


def get_brain_settings() -> dict:
    data = _load()
    return {k: data.get(k, default) for k, default in BRAIN_DEFAULTS.items()}


def save_brain_settings(values: dict):
    data = _load()
    for k in BRAIN_DEFAULTS:
        if k in values:
            data[k] = values[k]
    _save(data)
