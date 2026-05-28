"""Speech-to-text: record from the microphone and transcribe with Whisper.

Two pieces, kept separate so each can be swapped independently:
  - Recorder: captures mic audio between start() and stop().
  - Transcriber: turns recorded audio into text via faster-whisper.
"""

import numpy as np
import sounddevice as sd

import config
from assistant.log import log


class Recorder:
    """Records mono audio at the configured sample rate until stopped."""

    def __init__(self):
        self._frames = []
        self._stream = None
        self._level = 0.0  # RMS of the most recent block, for silence detection

    def start(self):
        log("stt.Recorder.start: opening InputStream")
        self._frames = []
        self._level = 0.0

        def callback(indata, frames, time_info, status):
            # Copy because sounddevice reuses the buffer.
            self._frames.append(indata.copy())
            self._level = float(np.sqrt(np.mean(indata.astype(np.float32) ** 2)))

        self._stream = sd.InputStream(
            samplerate=config.SAMPLE_RATE,
            channels=config.CHANNELS,
            dtype="float32",
            callback=callback,
        )
        self._stream.start()
        log("stt.Recorder.start: stream started")

    def stop(self) -> np.ndarray:
        """Stop recording and return the captured audio as a 1-D float32 array."""
        log("stt.Recorder.stop: stopping stream")
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass  # Audio driver glitches shouldn't take down the app.
            self._stream = None
        log("stt.Recorder.stop: stream closed")
        if not self._frames:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(self._frames, axis=0).flatten()
        self._frames = []
        return audio

    def level(self) -> float:
        """RMS amplitude of the most recent audio block."""
        return self._level


class Transcriber:
    """Lazy-loads a Whisper model and transcribes audio arrays to text."""

    def __init__(self):
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            # Imported lazily so app startup isn't blocked by the heavy import.
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                config.WHISPER_MODEL,
                device=config.WHISPER_DEVICE,
                compute_type=config.WHISPER_COMPUTE_TYPE,
                download_root=config.MODEL_DIR,
            )

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size == 0:
            return ""
        log(f"stt.Transcriber.transcribe: begin ({audio.size} samples)")
        self._ensure_model()
        segments, _ = self._model.transcribe(audio, language="en")
        text = " ".join(seg.text.strip() for seg in segments).strip()
        log(f"stt.Transcriber.transcribe: done -> {text!r}")
        return text
