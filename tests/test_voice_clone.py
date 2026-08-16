"""Plain runnable tests for P2 voice cloning (assistant/voice_clone.py).

Run with the project venv:
    QT_QPA_PLATFORM=offscreen .venv/bin/python tests/test_voice_clone.py

The real XTTS v2 model is ~1.8GB and needs audio hardware, so every test here
FAKES the heavy pieces:
  - the Xtts model is a stub injected as cloner._model (so _ensure_model is a
    no-op and no download/load happens),
  - torch is real (used for the on-disk latent cache round-trip),
  - sounddevice.play/wait are monkeypatched so nothing touches speakers.

What we assert is the module's *contract*, which is what tts.Speaker relies on:
  1. empty text is a cheap no-op (never loads the model),
  2. a missing reference wav raises VoiceCloneUnavailable (not a crash),
  3. the happy path encodes the reference, caches latents in-memory AND on disk,
     reuses the cache on the second call, runs inference, and plays blocking,
  4. inference / playback errors both surface as VoiceCloneUnavailable,
  5. tts.Speaker degrades to the system voice on VoiceCloneUnavailable and never
     goes mute (the mandated failsafe).
"""

import os
import sys
import tempfile

# Make the project importable regardless of cwd.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import soundfile as sf
import torch

import config
from assistant import voice_clone
from assistant.voice_clone import VoiceCloner, VoiceCloneUnavailable


PASSED = []
FAILED = []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


class FakeModel:
    """Stands in for the loaded Xtts model. Records how it was called."""

    def __init__(self):
        self.encoded_paths = []
        self.inference_calls = []

    def get_conditioning_latents(self, audio_path=None):
        self.encoded_paths.append(audio_path)
        # XTTS returns two tensors; shapes here are arbitrary but real tensors so
        # the torch.save/torch.load disk-cache round-trip is genuinely exercised.
        return torch.zeros(1, 4), torch.ones(1, 3)

    def inference(self, text, language, gpt_cond_latent, speaker_embedding, **kw):
        self.inference_calls.append((text, language, kw))
        # 0.1s of silence at 24kHz — the shape synth() expects under out["wav"].
        return {"wav": np.zeros(2400, dtype=np.float32)}


def make_ref_wav(path):
    """Write a tiny real wav so os.path.isfile(reference) checks pass."""
    sf.write(path, np.zeros(1600, dtype=np.float32), config.SAMPLE_RATE)


def patch_sounddevice():
    """Neutralize audio playback; return a dict recording play/wait calls."""
    import sounddevice as sd

    calls = {"play": 0, "wait": 0}

    def fake_play(data, samplerate=None, **kw):
        calls["play"] += 1
        calls["samplerate"] = samplerate

    def fake_wait(*a, **k):
        calls["wait"] += 1

    sd.play = fake_play
    sd.wait = fake_wait
    return calls


def test_is_available():
    # Boolean, and cheap: must not raise regardless of whether TTS is installed.
    val = voice_clone.is_available()
    check("is_available returns bool", isinstance(val, bool), f"got {val!r}")


def test_empty_text_is_noop():
    c = VoiceCloner()
    # No model injected: if synth touched the model it would try to load XTTS and
    # blow up. Returning cleanly proves empty text short-circuits first.
    c.synth("", "/nonexistent/ref.wav")
    check("empty text is a no-op (no model load)", c._model is None)


def test_missing_reference_wav_raises():
    c = VoiceCloner()
    c._model = FakeModel()  # skip _ensure_model
    try:
        c._latents_for("/definitely/not/here.wav")
        check("missing reference wav raises", False, "no exception raised")
    except VoiceCloneUnavailable as exc:
        check("missing reference wav raises VoiceCloneUnavailable", True, str(exc))
    except Exception as exc:  # wrong type = contract violation (would crash tts)
        check("missing reference wav raises VoiceCloneUnavailable", False,
              f"wrong type {type(exc).__name__}: {exc}")


def test_happy_path_and_caching():
    calls = patch_sounddevice()
    with tempfile.TemporaryDirectory() as d:
        ref = os.path.join(d, "profile.wav")
        make_ref_wav(ref)

        c = VoiceCloner()
        model = FakeModel()
        c._model = model  # _ensure_model becomes a no-op

        c.synth("hello there", ref, language="en")

        check("inference ran once", len(model.inference_calls) == 1,
              f"{len(model.inference_calls)} calls")
        check("reference encoded once", len(model.encoded_paths) == 1)
        check("playback invoked (play+wait)", calls["play"] == 1 and calls["wait"] == 1)
        check("played at 24kHz", calls.get("samplerate") == 24000,
              f"got {calls.get('samplerate')}")
        check("disk latent cache written", os.path.isfile(ref + ".latents.pt"))
        check("in-memory latent cache populated", ref in c._latent_cache)

        # Second utterance must REUSE cached latents (no re-encode of the ref).
        c.synth("again", ref, language="en")
        check("second synth reuses latents (no re-encode)",
              len(model.encoded_paths) == 1, f"{len(model.encoded_paths)} encodes")
        check("second synth still runs inference", len(model.inference_calls) == 2)

        # A brand-new cloner should load latents from the DISK cache instead of
        # re-encoding — proves the persisted cache is real and reloadable.
        c2 = VoiceCloner()
        model2 = FakeModel()
        c2._model = model2
        c2.synth("cold start", ref, language="en")
        check("disk cache reloaded on fresh instance (no encode)",
              len(model2.encoded_paths) == 0, f"{len(model2.encoded_paths)} encodes")
        check("fresh instance still synthesizes", len(model2.inference_calls) == 1)


def test_inference_error_becomes_unavailable():
    calls = patch_sounddevice()
    with tempfile.TemporaryDirectory() as d:
        ref = os.path.join(d, "p.wav")
        make_ref_wav(ref)
        c = VoiceCloner()

        class Boom(FakeModel):
            def inference(self, *a, **k):
                raise RuntimeError("cuda exploded")

        c._model = Boom()
        try:
            c.synth("hi", ref)
            check("inference error -> VoiceCloneUnavailable", False, "no raise")
        except VoiceCloneUnavailable:
            check("inference error -> VoiceCloneUnavailable", True)
        except Exception as exc:
            check("inference error -> VoiceCloneUnavailable", False,
                  f"wrong type {type(exc).__name__}")
        check("no playback after inference failure", calls["play"] == 0)


def test_playback_error_becomes_unavailable():
    import sounddevice as sd
    with tempfile.TemporaryDirectory() as d:
        ref = os.path.join(d, "p.wav")
        make_ref_wav(ref)
        c = VoiceCloner()
        c._model = FakeModel()

        def boom_play(*a, **k):
            raise RuntimeError("no audio device")

        sd.play = boom_play
        sd.wait = lambda *a, **k: None
        try:
            c.synth("hi", ref)
            check("playback error -> VoiceCloneUnavailable", False, "no raise")
        except VoiceCloneUnavailable:
            check("playback error -> VoiceCloneUnavailable", True)
        except Exception as exc:
            check("playback error -> VoiceCloneUnavailable", False,
                  f"wrong type {type(exc).__name__}")


def test_speaker_falls_back_to_system_voice():
    """The mandated failsafe: Speaker must never go mute on a cloned-voice error."""
    from assistant import tts, store

    spk = tts.Speaker()
    events = {"system": 0}
    spk._speak_system = lambda text: events.__setitem__("system", events["system"] + 1)

    # Force the "cloned voice enabled + active profile present" branch.
    orig_get_vs = store.get_voice_settings
    orig_get_profile = store.get_active_voice_profile
    store.get_voice_settings = lambda: {"voice_enabled": True}
    store.get_active_voice_profile = lambda: {"wav": "/some/ref.wav", "language": "en"}

    # Make the cloner surface the typed "unavailable" signal.
    class FailCloner:
        def synth(self, *a, **k):
            raise VoiceCloneUnavailable("model missing")

    try:
        spk._cloner = FailCloner()
        # Pre-set so _try_cloned_voice doesn't construct a real VoiceCloner.
        import assistant.voice_clone as vcmod
        orig_ctor = vcmod.VoiceCloner
        vcmod.VoiceCloner = lambda: FailCloner()
        try:
            spk.speak("say something")
        finally:
            vcmod.VoiceCloner = orig_ctor
        check("Speaker fell back to system voice on VoiceCloneUnavailable",
              events["system"] == 1, f"system calls={events['system']}")
    finally:
        store.get_voice_settings = orig_get_vs
        store.get_active_voice_profile = orig_get_profile


def main():
    test_is_available()
    test_empty_text_is_noop()
    test_missing_reference_wav_raises()
    test_happy_path_and_caching()
    test_inference_error_becomes_unavailable()
    test_playback_error_becomes_unavailable()
    test_speaker_falls_back_to_system_voice()

    print("\n==== SUMMARY ====")
    print(f"passed: {len(PASSED)}  failed: {len(FAILED)}")
    if FAILED:
        print("FAILED:", ", ".join(FAILED))
        sys.exit(1)
    print("ALL GREEN")


if __name__ == "__main__":
    main()
