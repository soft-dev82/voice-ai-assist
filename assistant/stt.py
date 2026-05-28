"""Speech-to-text: record from the microphone and transcribe with Whisper.

Two pieces, kept separate so each can be swapped independently:
  - Recorder: captures mic audio between start() and stop().
  - Transcriber: turns recorded audio into text via faster-whisper.

The Recorder opens ONE long-lived InputStream and merely toggles whether it is
collecting frames. Opening/closing a PortAudio stream every turn deadlocks
CoreAudio on macOS (the app froze on stream.stop()), so the stream is closed
exactly once — at shutdown, via close().
"""

import numpy as np
import sounddevice as sd

import config
from assistant.log import log


class Recorder:
    """Captures mic audio while 'collecting', backed by one persistent stream."""

    def __init__(self):
        self._frames = []
        self._stream = None
        self._collecting = False
        self._level = 0.0  # RMS of the most recent block, for silence detection

    def _ensure_stream(self):
        if self._stream is not None:
            return
        log("stt.Recorder: opening persistent InputStream")

        def callback(indata, frames, time_info, status):
            block = indata.copy()  # sounddevice reuses the buffer
            self._level = float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))
            if self._collecting:
                self._frames.append(block)

        self._stream = sd.InputStream(
            samplerate=config.SAMPLE_RATE,
            channels=config.CHANNELS,
            dtype="float32",
            callback=callback,
        )
        self._stream.start()
        log("stt.Recorder: persistent stream started")

    def start(self):
        log("stt.Recorder.start: begin collecting")
        self._ensure_stream()
        self._frames = []
        self._collecting = True

    def stop(self) -> np.ndarray:
        """Stop collecting and return the captured audio as a 1-D float32 array."""
        self._collecting = False
        if not self._frames:
            log("stt.Recorder.stop: collected 0 samples")
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(self._frames, axis=0).flatten()
        self._frames = []
        log(f"stt.Recorder.stop: collected {audio.size} samples")
        return audio

    def level(self) -> float:
        """RMS amplitude of the most recent audio block."""
        return self._level

    def close(self):
        """Close the audio stream. Call once, on app shutdown only."""
        if self._stream is not None:
            log("stt.Recorder.close: closing persistent stream")
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None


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
