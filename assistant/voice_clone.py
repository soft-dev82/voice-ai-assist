"""Local neural voice cloning with Coqui XTTS v2.

Why this exists: Phase 2 replaces the plain system `say`/SAPI voice with a
cloned voice the user enrolls from a ~15s sample. Everything here is LOCAL and
offline-after-first-download — no cloud API — matching the project's privacy
posture (same reasoning as keeping Whisper models in-project).

Design rules honored here:
  - LAZY: the ~1.8GB model is downloaded/loaded on first synth, never at import
    or app startup (mirrors stt.Transcriber._ensure_model). Importing this module
    must be cheap and must NOT require torch/TTS to be installed.
  - GRACEFUL DEGRADATION: if the package, model download, or inference is
    unavailable for ANY reason, we raise VoiceCloneUnavailable — a clear, typed
    signal — instead of crashing. tts.Speaker catches it and uses the system
    voice, so the app is never mute.
  - BLOCKING: synth() renders and plays audio, returning only once playback has
    finished. The continuous-listen loop re-opens the mic after speak() returns,
    so non-blocking playback would make it record the assistant's own voice.
  - MULTI-PROFILE: each named profile is just a reference wav. We cache the
    per-profile conditioning latents (both in-memory and on disk) so repeat
    utterances skip re-encoding the reference clip and re-launches are fast.

License note: XTTS v2 ships under the Coqui Public Model License (CPML), which
is NON-COMMERCIAL. Acceptable for this personal single-user app only — do not
ship commercially. config.py sets COQUI_TOS_AGREED=1 so the license prompt
doesn't freeze first load.
"""

import os

import config
from assistant.log import log


class VoiceCloneUnavailable(Exception):
    """Raised when cloned-voice synthesis can't run (missing pkg/model/input).

    Callers (tts.Speaker) treat this as "fall back to the system voice", never
    as a fatal error.
    """


def is_available() -> bool:
    """Cheap check: is the coqui-tts package importable at all?

    Does NOT load the model (that's the expensive lazy step). Used by the UI to
    decide whether to offer the cloned-voice toggle without paying for a load.
    """
    import importlib.util

    return importlib.util.find_spec("TTS") is not None


class VoiceCloner:
    """Lazy-loading XTTS v2 wrapper that synthesizes and plays cloned speech.

    A single instance is cached on the Speaker; the heavy model is loaded once on
    first use and reused. Conditioning latents are cached per reference wav.
    """

    def __init__(self):
        # Loaded lazily; None until first successful synth.
        self._model = None
        self._config = None
        # reference-wav path -> (gpt_cond_latent, speaker_embedding) tensors.
        self._latent_cache = {}

    # --- model loading -----------------------------------------------------
    def _model_dir(self) -> str:
        """Filesystem path where TTS caches the downloaded XTTS v2 model.

        TTS_HOME (set in config) points at MODEL_DIR; the model manager lays the
        files out under <TTS_HOME>/tts/<slug>/ where slug is the model id with
        '/' -> '--'.
        """
        slug = config.XTTS_MODEL.replace("/", "--")
        return os.path.join(config.MODEL_DIR, "tts", slug)

    def _ensure_model(self):
        """Load XTTS v2 once. Raises VoiceCloneUnavailable on any failure.

        We use the low-level Xtts model (not the high-level TTS.api wrapper) so we
        can precompute and cache conditioning latents per profile — the wrapper
        re-encodes the reference wav on every call, which is the dominant cost.
        """
        if self._model is not None:
            return

        # Import lazily and defensively: torch/TTS may not be installed. Any
        # ImportError becomes the graceful "unavailable" signal.
        try:
            import torch  # noqa: F401  (imported for side effects / availability)
            from TTS.tts.configs.xtts_config import XttsConfig
            from TTS.tts.models.xtts import Xtts
            from TTS.utils.manage import ModelManager
        except Exception as exc:  # ImportError and friends
            raise VoiceCloneUnavailable(f"coqui-tts/torch not available: {exc}") from exc

        model_dir = self._model_dir()
        cfg_path = os.path.join(model_dir, "config.json")

        # Download on first use if not present. Offline-after-first-download:
        # once the dir exists we skip the network entirely (mirrors Whisper).
        if not os.path.isfile(cfg_path):
            log("voice_clone: model not cached; downloading XTTS v2 (~1.8GB, one time)")
            try:
                ModelManager().download_model(config.XTTS_MODEL)
            except Exception as exc:
                raise VoiceCloneUnavailable(f"model download failed: {exc}") from exc
            if not os.path.isfile(cfg_path):
                raise VoiceCloneUnavailable(
                    f"model missing after download at {model_dir}")

        try:
            xcfg = XttsConfig()
            xcfg.load_json(cfg_path)
            model = Xtts.init_from_config(xcfg)
            # use_deepspeed off (not installed); weights_only handled by TTS.
            model.load_checkpoint(xcfg, checkpoint_dir=model_dir, eval=True)
            # "cpu" is the reliable device; mps hangs (see config comment).
            model.to(config.XTTS_DEVICE)
        except Exception as exc:
            raise VoiceCloneUnavailable(f"model load failed: {exc}") from exc

        self._model = model
        self._config = xcfg
        log(f"voice_clone: XTTS v2 loaded on {config.XTTS_DEVICE}")

    # --- conditioning latents ---------------------------------------------
    def _latents_for(self, wav_path: str):
        """Return (gpt_cond_latent, speaker_embedding) for a reference wav.

        Cached in-memory for the session and on disk (<wav>.latents.pt) so a
        re-launch is instant. The disk cache is keyed by the wav path; if the
        user re-records a profile under the same name the cache is rebuilt when
        the file's stored path changes (record flow writes a fresh path/name).
        """
        if wav_path in self._latent_cache:
            return self._latent_cache[wav_path]

        import torch

        disk_path = wav_path + ".latents.pt"
        if os.path.isfile(disk_path):
            try:
                data = torch.load(disk_path, map_location=config.XTTS_DEVICE)
                pair = (data["gpt_cond_latent"], data["speaker_embedding"])
                self._latent_cache[wav_path] = pair
                return pair
            except Exception as exc:
                # Corrupt/stale cache is non-fatal; recompute below.
                log(f"voice_clone: latent cache reload failed ({exc}); recomputing")

        if not os.path.isfile(wav_path):
            raise VoiceCloneUnavailable(f"reference wav missing: {wav_path}")

        try:
            gpt_cond_latent, speaker_embedding = self._model.get_conditioning_latents(
                audio_path=[wav_path])
        except Exception as exc:
            raise VoiceCloneUnavailable(
                f"failed to encode reference wav {wav_path}: {exc}") from exc

        try:
            torch.save(
                {"gpt_cond_latent": gpt_cond_latent,
                 "speaker_embedding": speaker_embedding},
                disk_path,
            )
        except Exception as exc:  # caching is best-effort
            log(f"voice_clone: could not persist latents ({exc})")

        self._latent_cache[wav_path] = (gpt_cond_latent, speaker_embedding)
        return self._latent_cache[wav_path]

    # --- synthesis ---------------------------------------------------------
    def synth(self, text: str, wav_path: str, language: str = None):
        """Synthesize `text` in the cloned voice from `wav_path` and PLAY it.

        Blocks until playback finishes. Raises VoiceCloneUnavailable on any
        failure so the caller can fall back to the system voice.
        """
        if not text:
            return
        language = language or config.XTTS_LANGUAGE

        self._ensure_model()
        gpt_cond_latent, speaker_embedding = self._latents_for(wav_path)

        log(f"voice_clone.synth: begin ({len(text)} chars)")
        try:
            out = self._model.inference(
                text,
                language,
                gpt_cond_latent,
                speaker_embedding,
                temperature=0.7,  # a natural, not over-flat, delivery
            )
        except Exception as exc:
            raise VoiceCloneUnavailable(f"synthesis failed: {exc}") from exc

        # XTTS emits 24kHz mono float; play it blocking on a separate OUTPUT
        # stream (the mic uses a separate INPUT stream, so no PortAudio conflict).
        try:
            import numpy as np
            import sounddevice as sd

            wav = np.asarray(out["wav"], dtype=np.float32)
            sd.play(wav, samplerate=24000)
            sd.wait()  # block until audio finishes — the listen loop depends on it
        except Exception as exc:
            raise VoiceCloneUnavailable(f"playback failed: {exc}") from exc
        log("voice_clone.synth: end")
