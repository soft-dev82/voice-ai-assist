"""Central configuration for the assistant.

Keep tunable settings here so the rest of the code reads from one place.
"""

import os

# --- Model cache ---
# Keep downloaded models inside the project (gitignored) rather than ~/.cache,
# which can end up owned by root and unreadable. Set before huggingface_hub is
# ever imported so its token/cache paths point here. Cross-platform.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODEL_DIR, exist_ok=True)
os.environ.setdefault("HF_HOME", MODEL_DIR)

# --- Speech-to-text (Whisper) ---
# Model size trades accuracy for speed/size: tiny < base < small < medium < large.
# "base" is a good starting point on a laptop.
WHISPER_MODEL = "base"

# If the chosen Whisper model is already cached, force offline so STT never
# touches the network (faster startup, and fully usable with no internet). A
# fresh machine without the cache skips this and downloads normally on first use.
_whisper_cache = os.path.join(MODEL_DIR, f"models--Systran--faster-whisper-{WHISPER_MODEL}")
if os.path.isdir(_whisper_cache):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
# "cpu" works everywhere. On capable machines you can try "cuda" (NVIDIA) later.
WHISPER_DEVICE = "cpu"
# int8 keeps memory/CPU low; fine for "base".
WHISPER_COMPUTE_TYPE = "int8"

# --- Audio capture ---
SAMPLE_RATE = 16000  # Whisper expects 16 kHz mono
CHANNELS = 1

# --- Auto-stop on silence ---
# After speech is detected, if the input stays quieter than SILENCE_RMS for
# SILENCE_HANG_MS continuously, recording auto-stops and the task runs.
SILENCE_RMS = 0.02          # ambient ~0.009, speech is much louder
SILENCE_HANG_MS = 2500      # ~2.5 s of quiet ends the turn

# --- Text-to-speech ---
TTS_RATE = 175       # words per minute (pyttsx3)
TTS_VOICE = None     # None = system default; set a voice id later if desired

# --- Voice cloning (Coqui XTTS v2) ---
# Local, offline neural voice cloning. We use the maintained `coqui-tts` fork
# (import path `TTS`), NOT the archived `TTS`/coqui-ai package which blocks 3.12.
#
# Two env vars MUST be set BEFORE the model is ever constructed/loaded:
#   COQUI_TOS_AGREED=1 — auto-accepts the XTTS v2 CPML license so first load
#       doesn't block on an interactive prompt (which would freeze the app).
#       NOTE: XTTS v2 is licensed under the Coqui Public Model License, which is
#       NON-COMMERCIAL. That's fine for this personal single-user app; do NOT
#       ship it in a commercial product.
#   TTS_HOME — keeps the ~1.8GB model inside the project's models/ dir instead
#       of ~/Library caches (same root-owned-cache reasoning as HF_HOME above).
# Both use setdefault so an explicit override from the environment still wins.
os.environ.setdefault("COQUI_TOS_AGREED", "1")
os.environ.setdefault("TTS_HOME", MODEL_DIR)

# The XTTS v2 model identifier passed to TTS(...). First use downloads ~1.8GB
# into MODEL_DIR/tts/…; afterwards it loads from disk with no network needed.
XTTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"

# Device for synthesis. "cpu" is the reliable default and is plenty fast on
# M-series (a sentence in a few seconds). "mps" (Apple GPU) is a KNOWN TRAP:
# XTTS v2 hangs on mps, so we do NOT use it. "cuda" (NVIDIA) could be added on
# Windows/Linux later. If someone forces "mps", PYTORCH_ENABLE_MPS_FALLBACK is
# set defensively so ops missing on MPS fall back to CPU instead of erroring.
XTTS_DEVICE = "cpu"
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# XTTS conditions on a reference clip; the recorded sample language.
XTTS_LANGUAGE = "en"

# Where recorded voice-profile reference wavs live. Kept in the project root
# (gitignored) so a personal voice sample is never committed/synced.
VOICES_DIR = os.path.join(PROJECT_ROOT, "voices")
os.makedirs(VOICES_DIR, exist_ok=True)

# Enrollment sample length target for the in-app record flow. XTTS needs >=6s of
# clean speech; ~15s gives it comfortable headroom for a stable clone.
VOICE_SAMPLE_SECONDS = 15

# --- App ---
APP_NAME = "Assistant"
