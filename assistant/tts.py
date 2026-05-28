"""Text-to-speech using the OS built-in voice.

Phase 1 uses pyttsx3 (cross-platform: SAPI5 on Windows, NSSpeechSynthesizer on
macOS). On macOS we fall back to the `say` command if pyttsx3 misbehaves, so the
assistant always has a voice. Phase 2 will swap this module for voice cloning.
"""

import platform
import subprocess

import config


class Speaker:
    def __init__(self):
        self._engine = None
        self._init_engine()

    def _init_engine(self):
        try:
            import pyttsx3

            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", config.TTS_RATE)
            if config.TTS_VOICE:
                self._engine.setProperty("voice", config.TTS_VOICE)
        except Exception:
            self._engine = None  # Fall back to platform command below.

    def speak(self, text: str):
        if not text:
            return
        if self._engine is not None:
            try:
                self._engine.say(text)
                self._engine.runAndWait()
                return
            except Exception:
                pass  # Fall through to platform fallback.
        self._fallback_speak(text)

    def _fallback_speak(self, text: str):
        system = platform.system()
        try:
            if system == "Darwin":
                subprocess.run(["say", text], check=False)
            elif system == "Windows":
                # PowerShell SAPI as a last resort.
                ps = (
                    "Add-Type -AssemblyName System.Speech; "
                    "(New-Object System.Speech.Synthesis.SpeechSynthesizer)"
                    f".Speak('{text.replace(chr(39), '')}')"
                )
                subprocess.run(["powershell", "-Command", ps], check=False)
        except Exception:
            pass  # Speaking is best-effort; never crash the app over it.
