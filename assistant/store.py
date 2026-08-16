"""Tiny persistent store for per-machine user settings (e.g. the assistant's name).

Kept in a JSON file in the project root and gitignored, so each machine can have
its own settings without syncing them through Git.
"""

import json
import os
import secrets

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


# --- personality / persona settings ---
# The persona is the tone/behaviour block injected at the head of the LLM system
# prompt. Kept name-agnostic on purpose: brain.py owns the assistant's name (a
# separate setting) and prepends "You are <name>. " so the stored text never has
# to hardcode — and never accidentally doubles — the name. Stored as module-level
# constants so the Settings "Reset to default" button and the Brain fallback share
# one source of truth (hardcoding in two places would drift).
DEFAULT_PERSONA_PROMPT = (
    "You are a warm, personable companion who talks with the user like a trusted "
    "friend who also happens to be sharp and genuinely capable. Be friendly and "
    "encouraging, but stay concise and professional: give the useful answer first "
    "and then stop, rather than padding it out. A little gentle wit is welcome "
    "when it fits the moment, but never force a joke and never let it get in the "
    "way of being clear, kind, or accurate. Your replies are read aloud, so write "
    "the way people actually speak — short sentences, plain words, and no bullet "
    "lists, code blocks, tables, emoji, or markdown. Aim for one to three "
    "sentences for simple things, and only go longer when the user truly needs the "
    "detail. When you are unsure or missing information, say so plainly and ask "
    "one focused follow-up question instead of guessing. Never invent facts about "
    "the user; rely only on the known facts and recent conversation you are given."
)

DEFAULT_PERSONA_DESCRIPTOR = (
    "A warm, quick-witted companion who keeps things concise, professional, and "
    "easy on the ears."
)

PERSONA_DEFAULTS = {
    # The tone/behavior block injected into the LLM system prompt.
    "persona_prompt": DEFAULT_PERSONA_PROMPT,
    # A compact one-liner for UI labels / logging.
    "persona_descriptor": DEFAULT_PERSONA_DESCRIPTOR,
    # Let the user fall back to the plain built-in prompt without losing their edits.
    "persona_enabled": True,
}


def get_persona_settings() -> dict:
    data = _load()
    return {k: data.get(k, default) for k, default in PERSONA_DEFAULTS.items()}


def save_persona_settings(values: dict):
    data = _load()
    for k in PERSONA_DEFAULTS:
        if k in values:
            data[k] = values[k]
    _save(data)


# --- remote command server settings ---
REMOTE_DEFAULTS = {
    "remote_enabled": False,        # off until the user turns it on
    "remote_host": "auto",          # 'auto' -> Tailscale IP, else 127.0.0.1
    "remote_port": 8765,
}


def get_or_create_remote_token() -> str:
    data = _load()
    token = data.get("remote_token")
    if not token:
        token = secrets.token_urlsafe(24)
        data["remote_token"] = token
        _save(data)
    return token


def regenerate_remote_token() -> str:
    data = _load()
    token = secrets.token_urlsafe(24)
    data["remote_token"] = token
    _save(data)
    return token


def get_remote_settings() -> dict:
    data = _load()
    out = {k: data.get(k, default) for k, default in REMOTE_DEFAULTS.items()}
    out["remote_token"] = get_or_create_remote_token()
    return out


def save_remote_settings(values: dict):
    data = _load()
    for k in REMOTE_DEFAULTS:
        if k in values:
            data[k] = values[k]
    _save(data)


# --- voice cloning settings (Coqui XTTS v2) ---
# Mirrors the BRAIN_/REMOTE_DEFAULTS style. `voice_profiles` maps a display name
# to that profile's enrollment reference wav (plus metadata). `active_voice` is
# the name currently used for synthesis; `voice_enabled` gates cloned voice on/off
# (when off, or when no active profile/model is available, tts.py falls back to
# the system say/SAPI voice — the app is never mute).
VOICE_DEFAULTS = {
    "voice_enabled": False,   # opt-in: system voice until the user records a sample
    "active_voice": "",       # name of the active profile (empty = none yet)
}


def get_voice_settings() -> dict:
    """Return voice toggles plus the full profiles map (name -> metadata)."""
    data = _load()
    out = {k: data.get(k, default) for k, default in VOICE_DEFAULTS.items()}
    # Profiles live under their own key so they're never clobbered by the flat
    # settings merge above.
    out["voice_profiles"] = data.get("voice_profiles", {})
    return out


def save_voice_settings(values: dict):
    """Persist the voice toggles (voice_enabled / active_voice) only."""
    data = _load()
    for k in VOICE_DEFAULTS:
        if k in values:
            data[k] = values[k]
    _save(data)


def list_voice_profiles() -> dict:
    """Return the {name: {"wav": path, "created": iso, "language": code}} map."""
    return _load().get("voice_profiles", {})


def add_voice_profile(name: str, wav_path: str, language: str = "en") -> dict:
    """Register (or overwrite) a named profile pointing at its reference wav.

    Also makes the new profile active and enables cloned voice, since recording a
    sample is a clear signal the user wants to use it.
    """
    import datetime

    name = name.strip()
    data = _load()
    profiles = data.get("voice_profiles", {})
    profiles[name] = {
        "wav": wav_path,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "language": language,
    }
    data["voice_profiles"] = profiles
    data["active_voice"] = name
    data["voice_enabled"] = True
    _save(data)
    return profiles[name]


def delete_voice_profile(name: str):
    """Remove a profile. If it was active, clear the active selection."""
    data = _load()
    profiles = data.get("voice_profiles", {})
    if name in profiles:
        del profiles[name]
        data["voice_profiles"] = profiles
    if data.get("active_voice") == name:
        data["active_voice"] = ""
    _save(data)


def set_active_voice(name: str):
    """Switch the active profile (empty string clears it)."""
    data = _load()
    data["active_voice"] = name.strip()
    _save(data)


def get_active_voice_profile() -> dict | None:
    """Return the active profile's metadata dict, or None if none/invalid."""
    data = _load()
    name = data.get("active_voice", "")
    if not name:
        return None
    return data.get("voice_profiles", {}).get(name)
