"""Text-to-speech.

Two layers, in preference order:
  1. Cloned voice (Coqui XTTS v2, LOCAL) — used when the user has enabled it and
     recorded a voice profile, and the model/package are actually available.
  2. System voice (macOS `say`, Windows PowerShell SAPI, else pyttsx3) — the
     mandated failsafe. We call the platform's native speech command rather than
     pyttsx3 because pyttsx3's engine, reused across threads, reliably speaks only
     once and doesn't block until audio finishes — which both silenced later
     replies and made continuous mode record the assistant's own voice. A
     subprocess is repeatable and blocks until speech truly ends.

The cloned path is wrapped so ANY failure (package/torch missing, model download
failure, no reference wav, synthesis or playback error) logs and falls through to
the system voice. That keeps the offline path unbroken and the app never mute.

speak() MUST block until audio finishes: main_window's continuous-listen loop
re-opens the mic only after speak() returns; non-blocking playback would make it
record the assistant's own voice.
"""

import platform
import subprocess

import config
from assistant import store
from assistant.log import log


class Speaker:
    def __init__(self):
        self._system = platform.system()
        # Lazily constructed on first cloned-voice use; kept so the heavy XTTS
        # model loads once and is reused across utterances.
        self._cloner = None

    def speak(self, text: str):
        """Speak `text`, blocking until the audio has finished playing."""
        if not text:
            return
        log(f"tts.speak: begin ({len(text)} chars)")

        # Prefer the cloned voice when the user has turned it on and picked an
        # active profile. Every failure mode degrades to the system voice.
        if self._try_cloned_voice(text):
            log("tts.speak: end (cloned)")
            return

        self._speak_system(text)
        log("tts.speak: end (system)")

    def _try_cloned_voice(self, text: str) -> bool:
        """Attempt cloned-voice synthesis. Return True iff it fully succeeded.

        Returns False (so the caller falls back to the system voice) on any of:
        cloned voice disabled, no active profile, missing reference wav, package
        or model unavailable, or a synthesis/playback error.
        """
        vs = store.get_voice_settings()
        if not vs.get("voice_enabled"):
            return False

        profile = store.get_active_voice_profile()
        if not profile or not profile.get("wav"):
            log("tts.speak: cloned voice enabled but no active profile; using system voice")
            return False

        try:
            # Import lazily so a machine without coqui-tts installed still runs.
            from assistant.voice_clone import VoiceCloner, VoiceCloneUnavailable
        except Exception as exc:
            log(f"tts.speak: voice_clone import failed, using system voice: {exc}")
            return False

        if self._cloner is None:
            self._cloner = VoiceCloner()

        try:
            self._cloner.synth(
                text,
                profile["wav"],
                language=profile.get("language", config.XTTS_LANGUAGE),
            )
            return True
        except VoiceCloneUnavailable as exc:
            log(f"tts.speak: XTTS unavailable, falling back to system voice: {exc}")
            return False
        except Exception as exc:  # never let TTS crash the reply
            log(f"tts.speak: XTTS unexpected error, falling back to system voice: {exc}")
            return False

    def _speak_system(self, text: str):
        """The original, always-available system voice path (unchanged behavior)."""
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
            log(f"tts.speak: system voice error {exc}")

    def _speak_pyttsx3(self, text: str):
        import pyttsx3

        engine = pyttsx3.init()  # fresh engine each call avoids the reuse bug
        engine.setProperty("rate", config.TTS_RATE)
        engine.say(text)
        engine.runAndWait()
