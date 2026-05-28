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

# --- App ---
APP_NAME = "Assistant"
