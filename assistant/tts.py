"""Text-to-speech using the OS built-in voice.

We call the platform's native speech command (macOS `say`, Windows PowerShell
SAPI) rather than pyttsx3. Reason: pyttsx3's engine, reused across threads,
reliably speaks only once and doesn't block until audio finishes — which both
silenced later replies and made continuous mode record the assistant's own voice.
A subprocess is repeatable and blocks until speech truly ends, so the continuous
loop knows exactly when it's safe to listen again. Phase 2 swaps this for voice
cloning. (pyttsx3 remains the fallback on other platforms.)
"""

import platform
import subprocess

import config
from assistant.log import log


class Speaker:
    def __init__(self):
        self._system = platform.system()

    def speak(self, text: str):
        """Speak `text`, blocking until the audio has finished playing."""
        if not text:
            return
        log(f"tts.speak: begin ({len(text)} chars)")
        try:
            if self._system == "Darwin":
                subprocess.run(["say", "-r", str(config.TTS_RATE), text],
                               check=False, timeout=120)
            elif self._system == "Windows":
                escaped = text.replace("'", "''")  # PowerShell single-quote escaping
                ps = (
                    "Add-Type -AssemblyName System.Speech; "
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    f"$s.Speak('{escaped}')"
                )
                subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                               check=False, timeout=120)
            else:
                self._speak_pyttsx3(text)
        except Exception as exc:
            log(f"tts.speak: error {exc}")
        log("tts.speak: end")

    def _speak_pyttsx3(self, text: str):
        import pyttsx3

        engine = pyttsx3.init()  # fresh engine each call avoids the reuse bug
        engine.setProperty("rate", config.TTS_RATE)
        engine.say(text)
        engine.runAndWait()
