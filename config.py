"""Central configuration for the assistant.

Keep tunable settings here so the rest of the code reads from one place.
"""

# --- Speech-to-text (Whisper) ---
# Model size trades accuracy for speed/size: tiny < base < small < medium < large.
# "base" is a good starting point on a laptop.
WHISPER_MODEL = "base"
# "cpu" works everywhere. On capable machines you can try "cuda" (NVIDIA) later.
WHISPER_DEVICE = "cpu"
# int8 keeps memory/CPU low; fine for "base".
WHISPER_COMPUTE_TYPE = "int8"

# --- Audio capture ---
SAMPLE_RATE = 16000  # Whisper expects 16 kHz mono
CHANNELS = 1

# --- Text-to-speech ---
TTS_RATE = 175       # words per minute (pyttsx3)
TTS_VOICE = None     # None = system default; set a voice id later if desired

# --- App ---
APP_NAME = "Assistant"
