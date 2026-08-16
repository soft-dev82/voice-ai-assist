"""Record a voice-enrollment sample to a wav file.

Used by the Settings "Voice" section to capture a ~15s clip the XTTS cloner
conditions on. Kept separate from stt.Recorder on purpose: stt.Recorder owns one
long-lived InputStream shared with the continuous-listen loop, and reaching into
that from a modal dialog risks fighting the loop over the same stream. This is a
short-lived, self-contained capture that opens its own stream for the duration of
the recording and closes it when done — the dialog is modal and the listen loop
is not running while the user records.

Audio is captured as 16kHz mono float32 (same as stt), which XTTS accepts as a
reference clip. XTTS wants >=6s of clean speech; the ~15s target gives headroom.
"""

import numpy as np
import sounddevice as sd
import soundfile as sf

import config
from assistant.log import log


class SampleRecorder:
    """Start/stop capture with a live level readout, then write a wav file."""

    def __init__(self):
        self._frames = []
        self._stream = None
        self._level = 0.0

    def start(self):
        """Open a fresh input stream and begin collecting frames."""
        if self._stream is not None:
            return
        log("voice_record: opening capture stream")
        self._frames = []

        def callback(indata, frames, time_info, status):
            block = indata.copy()  # sounddevice reuses the buffer
            self._level = float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))
            self._frames.append(block)

        self._stream = sd.InputStream(
            samplerate=config.SAMPLE_RATE,
            channels=config.CHANNELS,
            dtype="float32",
            callback=callback,
        )
        self._stream.start()

    def level(self) -> float:
        """RMS amplitude of the most recent block (drives the UI meter)."""
        return self._level

    def seconds(self) -> float:
        """Approximate seconds captured so far."""
        n = sum(len(f) for f in self._frames)
        return n / float(config.SAMPLE_RATE)

    def stop_and_save(self, wav_path: str) -> float:
        """Stop capture, write the clip to `wav_path`, and return its duration.

        Returns 0.0 if nothing was captured (caller can warn the user).
        """
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        if not self._frames:
            log("voice_record: no audio captured")
            return 0.0

        audio = np.concatenate(self._frames, axis=0).flatten().astype(np.float32)
        self._frames = []
        sf.write(wav_path, audio, config.SAMPLE_RATE)
        dur = len(audio) / float(config.SAMPLE_RATE)
        log(f"voice_record: saved {wav_path} ({dur:.1f}s)")
        return dur

    def cancel(self):
        """Abort a recording without saving."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self._frames = []
