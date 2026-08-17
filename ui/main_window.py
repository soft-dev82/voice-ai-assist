"""PySide6 main window.

Flow for every input (typed or spoken):
    input -> spiral "thinking" animation -> reveal + speak the reply
Heavy work (transcription, speaking) runs in worker threads so the UI never
freezes. A text box offers the same loop without using your voice.
"""

import threading

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

import config
from assistant import db, remote, store
from assistant.brain import Brain
from assistant.log import log
from assistant.stt import Recorder, Transcriber
from assistant.tts import Speaker
from ui.settings_dialog import SettingsDialog
from ui.spiral_view import SpiralView


class BrainWorker(QThread):
    done = Signal(str)

    def __init__(self, brain, text):
        super().__init__()
        self._brain = brain
        self._text = text

    def run(self):
        try:
            self.done.emit(self._brain.respond(self._text))
        except Exception as exc:  # brain already falls back, but never crash
            log(f"BrainWorker error: {exc}")
            self.done.emit("Sorry, something went wrong while thinking.")


class TranscribeWorker(QThread):
    finished = Signal(str)
    failed = Signal(str)

    def __init__(self, transcriber, audio):
        super().__init__()
        self._transcriber = transcriber
        self._audio = audio

    def run(self):
        try:
            self.finished.emit(self._transcriber.transcribe(self._audio))
        except Exception as exc:  # surface failures instead of dying silently
            self.failed.emit(str(exc))


class SpeakWorker(QThread):
    def __init__(self, speaker, text):
        super().__init__()
        self._speaker = speaker
        self._text = text

    def run(self):
        self._speaker.speak(self._text)


class MainWindow(QMainWindow):
    # Emitted from the remote server's background thread; delivered to the UI
    # thread via Qt's queued connection so it's safe to touch widgets.
    remote_command = Signal(str)
    # Emitted from a remote /ask request thread to speak the reply aloud on the
    # Mac. Separate from remote_command so TTS runs off the request thread (the
    # HTTP response returns immediately with the text, without waiting on audio).
    remote_speak = Signal(str)

    def __init__(self):
        super().__init__()
        db.init()
        self._name = self._resolve_name()
        self.setWindowTitle(self._name)
        self.resize(600, 700)

        self._recorder = Recorder()
        self._transcriber = Transcriber()
        self._brain = Brain(self._name)
        self._speaker = Speaker()
        self._recording = False
        self._speak_enabled = True   # voice output on by default
        self._continuous = False     # hands-free listen-respond loop
        self._speaking = False       # don't open the mic while talking
        self._workers = []  # keep references so threads aren't garbage-collected

        # Reveal coordination: the reply (computed off-thread) is shown only once
        # BOTH the thinking animation has finished and the reply has arrived.
        self._reply = None
        self._thinking_done = False
        self._revealed = False

        # Silence detection: poll the mic level while recording and auto-stop.
        self._silence_ms = 0
        self._speech_seen = False
        self._silence_timer = QTimer(self)
        self._silence_timer.setInterval(100)
        self._silence_timer.timeout.connect(self._check_silence)

        self._remote = None
        # Serializes Brain.respond() calls so a remote /ask and a local mic turn
        # can't race on memory/history writes (db opens a fresh connection per
        # call, so reads are safe, but there's no write serialization otherwise).
        self._brain_lock = threading.Lock()
        self.remote_command.connect(self._on_remote_command)
        self.remote_speak.connect(self._on_remote_speak)

        self._build_ui()
        self._build_menu()
        self._start_remote_if_enabled()

    def _build_menu(self):
        file_menu = self.menuBar().addMenu("File")

        settings_action = QAction("Settings…", self)
        settings_action.setShortcut(QKeySequence("Ctrl+,"))  # Cmd+, on macOS
        settings_action.triggered.connect(self._open_settings)
        file_menu.addAction(settings_action)

        quit_action = QAction("Quit", self)
        quit_action.setShortcut(QKeySequence.Quit)  # Cmd+Q on macOS, Ctrl+Q elsewhere
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

    def _open_settings(self):
        SettingsDialog(self).exec()
        # Re-apply remote settings (may have been enabled/disabled or port changed).
        self._stop_remote()
        self._start_remote_if_enabled()

    # --- remote command server ---
    def _start_remote_if_enabled(self):
        rs = store.get_remote_settings()
        if not rs["remote_enabled"]:
            return
        host = remote.resolve_host(rs["remote_host"])
        try:
            self._remote = remote.RemoteServer(
                host=host,
                port=int(rs["remote_port"]),
                token=rs["remote_token"],
                on_command=self.remote_command.emit,  # thread-safe via signal
                on_ask=self._handle_remote_ask,       # synchronous; returns the reply
            )
            self._remote.start()
            self.status.setText(f"Remote ON at {host}:{rs['remote_port']}")
        except Exception as exc:
            log(f"remote: failed to start ({exc})")
            self.status.setText(f"Remote failed: {exc}")
            self._remote = None

    def _stop_remote(self):
        if self._remote is not None:
            self._remote.stop()
            self._remote = None

    def _on_remote_command(self, cmd):
        # Runs on the UI thread; just surface what arrived (the server executes it).
        self.status.setText(f"Remote ran: {cmd[:60]}")

    def _handle_remote_ask(self, text: str):
        """Answer a remote /ask by routing through the same Brain as the mic.

        Runs on the remote server's request thread (NOT the UI thread), so it must
        NOT touch Qt widgets directly — it returns the reply for the HTTP body and
        hands any speaking off to the UI thread via the remote_speak signal.

        We call Brain.respond() synchronously (the reply has to go back in the HTTP
        response) under _brain_lock so it can't interleave with a local mic turn on
        the shared memory/history store. History is logged with the exact same
        db.log_turn helper the local path uses, so memory/history stays continuous.
        Returns (reply, spoke) — `spoke` tells the phone whether the Mac played
        audio, so the phone can decide to speak the text itself instead.
        """
        db.log_turn("user", text)
        with self._brain_lock:
            reply = self._brain.respond(text)
        db.log_turn("assistant", reply)

        spoke = False
        if self._speak_enabled:
            self.remote_speak.emit(reply)  # queued to the UI thread; speaks off-thread
            spoke = True
        return reply, spoke

    def _on_remote_speak(self, reply: str):
        # UI-thread slot: speak a remote reply aloud using the same worker/voice
        # path as local replies, guarding the mic with _speaking so a continuous
        # listen loop doesn't record the assistant's own voice.
        self._speaking = True
        worker = SpeakWorker(self._speaker, reply)
        worker.finished.connect(self._resume_after_speaking)
        worker.finished.connect(self._cleanup_workers)
        self._workers.append(worker)
        worker.start()

    # --- naming ---
    def _resolve_name(self) -> str:
        name = store.get_assistant_name()
        if name:
            return name
        text, ok = QInputDialog.getText(
            self, "Name your assistant", "What would you like to name your assistant?"
        )
        name = text.strip() if ok and text.strip() else config.APP_NAME
        store.set_assistant_name(name)
        return name

    def _welcome_hint(self) -> str:
        """Greet, and offer to pick up where the user left off if there's history."""
        recent = db.recent_turns(6)
        last_user = next((c for r, c, _ in reversed(recent) if r == "user"), None)
        if last_user:
            return (f"Welcome back. I'm {self._name}.\n"
                    f"Last time you said: “{last_user}”\n\n"
                    f"Press Talk and speak, or type below.")
        return f"Hi, I'm {self._name}.\nPress Talk and speak, or type below."

    # --- voice/output toggles ---
    def _on_speak_toggled(self, on: bool):
        self._speak_enabled = on
        self.speak_toggle.setText("\U0001F50A  Speak: On" if on else "\U0001F507  Speak: Off")

    def _on_continuous_toggled(self, on: bool):
        self._continuous = on
        self.continuous_toggle.setText(
            "\U0001F501  Continuous: On" if on else "\U0001F501  Continuous: Off")
        if on and not self._recording:
            self._start_listening()

    def _build_ui(self):
        central = QWidget()
        layout = QVBoxLayout(central)

        self.stage = SpiralView()
        self.stage.set_idle_hint(self._welcome_hint())
        self.stage.thinking_finished.connect(self._on_thinking_done)
        layout.addWidget(self.stage)

        # The reply is shown in a scrollable panel (the spiral only paints the
        # idle hint + thinking animation now). Long answers used to be clipped by
        # the fixed-size painted panel with no way to scroll; this reads them fully
        # and scrolls. It fades in on reveal, replacing the stage in the same slot.
        self.response_view = QTextEdit()
        self.response_view.setReadOnly(True)
        self.response_view.setFrameStyle(0)
        self.response_view.setMinimumHeight(self.stage.minimumHeight())
        self.response_view.setStyleSheet(
            "QTextEdit { background:#08160c; color:#e6faec; border:1px solid #22563b;"
            " border-radius:16px; padding:24px; font-family:'Helvetica Neue';"
            " font-size:18px; }")
        self.response_view.hide()
        layout.addWidget(self.response_view)

        self._resp_opacity = QGraphicsOpacityEffect(self.response_view)
        self.response_view.setGraphicsEffect(self._resp_opacity)
        self._resp_fade = QPropertyAnimation(self._resp_opacity, b"opacity", self)
        self._resp_fade.setDuration(450)
        self._resp_fade.setStartValue(0.0)
        self._resp_fade.setEndValue(1.0)
        self._resp_fade.setEasingCurve(QEasingCurve.InOutCubic)

        self.status = QLabel("Ready.")
        layout.addWidget(self.status)

        # Indeterminate "busy" bar shown while the brain works (which can take a
        # while when it's scanning several websites). A moving bar makes it clear
        # the assistant is thinking, not frozen. Range (0,0) = animated barber-pole.
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.progress.hide()
        layout.addWidget(self.progress)

        controls = QHBoxLayout()
        self.speak_toggle = QPushButton("\U0001F50A  Speak: On")
        self.speak_toggle.setCheckable(True)
        self.speak_toggle.setChecked(True)
        self.speak_toggle.toggled.connect(self._on_speak_toggled)
        self.continuous_toggle = QPushButton("\U0001F501  Continuous: Off")
        self.continuous_toggle.setCheckable(True)
        self.continuous_toggle.toggled.connect(self._on_continuous_toggled)
        controls.addWidget(self.speak_toggle)
        controls.addWidget(self.continuous_toggle)
        layout.addLayout(controls)

        self.settings_button = QPushButton("⚙️  Settings")
        self.settings_button.clicked.connect(self._open_settings)
        controls.addWidget(self.settings_button)

        self.talk_button = QPushButton("\U0001F3A4  Talk")
        self.talk_button.clicked.connect(self._toggle_recording)
        layout.addWidget(self.talk_button)

        row = QHBoxLayout()
        self.text_input = QLineEdit()
        self.text_input.setPlaceholderText("Or type a message and press Enter...")
        self.text_input.returnPressed.connect(self._send_typed)
        send = QPushButton("Send")
        send.clicked.connect(self._send_typed)
        row.addWidget(self.text_input)
        row.addWidget(send)
        layout.addLayout(row)

        self.quit_button = QPushButton("Quit")
        self.quit_button.clicked.connect(self.close)
        layout.addWidget(self.quit_button)

        self.setCentralWidget(central)

    # --- voice path ---
    def _toggle_recording(self):
        if not self._recording:
            self._start_listening()
        else:
            self._finish_recording()

    def _start_listening(self):
        if self._recording or self._speaking:
            return
        log("ui: _start_listening")
        self._recorder.start()
        self._recording = True
        self._silence_ms = 0
        self._speech_seen = False
        self._silence_timer.start()
        self.talk_button.setText("⏹  Stop")
        self.status.setText("Listening...")

    def _start_listening_if_continuous(self):
        if self._continuous and not self._recording:
            self._start_listening()

    def _check_silence(self):
        """Auto-stop after a stretch of quiet, once the user has actually spoken."""
        if not self._recording:
            return
        if self._recorder.level() >= config.SILENCE_RMS:
            self._speech_seen = True
            self._silence_ms = 0
        elif self._speech_seen:
            self._silence_ms += self._silence_timer.interval()
            if self._silence_ms >= config.SILENCE_HANG_MS:
                self._finish_recording()

    def _finish_recording(self):
        log("ui: _finish_recording")
        self._silence_timer.stop()
        audio = self._recorder.stop()
        self._recording = False
        self.talk_button.setText("\U0001F3A4  Talk")
        self.status.setText("Transcribing...")
        worker = TranscribeWorker(self._transcriber, audio)
        worker.finished.connect(self._on_transcribed)
        worker.failed.connect(self._on_transcribe_failed)
        worker.finished.connect(self._cleanup_workers)
        worker.failed.connect(self._cleanup_workers)
        self._workers.append(worker)
        worker.start()

    def _on_transcribed(self, text):
        if not text.strip():
            self.status.setText("Didn't catch that. Try again.")
            # Keep the hands-free loop alive even after a silent take.
            QTimer.singleShot(400, self._start_listening_if_continuous)
            return
        self._handle(text)

    def _on_transcribe_failed(self, message):
        self.status.setText(f"Voice error: {message}")
        QTimer.singleShot(400, self._start_listening_if_continuous)

    # --- text path ---
    def _send_typed(self):
        text = self.text_input.text().strip()
        if not text:
            return
        self.text_input.clear()
        self._handle(text)

    # --- shared: animate while thinking off-thread, then reveal + speak ---
    def _handle(self, text):
        log(f"ui: _handle {text!r}")
        db.log_turn("user", text)
        self.status.setText("Thinking...")
        self.progress.show()  # busy bar until the reply is revealed

        # Swap the scrollable reply out and the animated stage back in.
        self.response_view.hide()
        self.stage.show()

        # Reset reveal coordination and start both the animation and the brain.
        self._reply = None
        self._thinking_done = False
        self._revealed = False
        self.stage.start_thinking(text)

        worker = BrainWorker(self._brain, text)
        worker.done.connect(self._on_brain_done)
        worker.done.connect(self._cleanup_workers)
        self._workers.append(worker)
        worker.start()

    def _on_brain_done(self, reply):
        log("ui: _on_brain_done (reply ready)")
        self._reply = reply
        self._maybe_reveal()

    def _on_thinking_done(self):
        log("ui: _on_thinking_done (animation finished)")
        self._thinking_done = True
        self._maybe_reveal()

    def _maybe_reveal(self):
        # Reveal only once both the animation has ended and the reply has arrived.
        if self._revealed or not self._thinking_done or self._reply is None:
            return
        self._revealed = True
        reply = self._reply
        log("ui: reveal + speak")
        db.log_turn("assistant", reply)
        # Stop the waiting animation, then show the reply in the scrollable panel.
        self.stage.show_response(reply)
        self.stage.hide()
        self.response_view.setPlainText(reply)
        self.response_view.verticalScrollBar().setValue(0)  # start at the top
        self.response_view.show()
        self._resp_fade.stop()
        self._resp_fade.start()  # gentle fade-in
        self.status.setText("Ready.")
        self.progress.hide()

        if self._speak_enabled:
            self._speaking = True
            worker = SpeakWorker(self._speaker, reply)
            # In continuous mode, listen again only after speaking finishes (the
            # speak() call blocks until audio ends), plus a short guard delay so
            # the mic doesn't catch the audio tail / echo of its own voice.
            worker.finished.connect(self._resume_after_speaking)
            worker.finished.connect(self._cleanup_workers)
            self._workers.append(worker)
            worker.start()
        elif self._continuous:
            QTimer.singleShot(600, self._start_listening_if_continuous)

    def _resume_after_speaking(self):
        log("ui: _resume_after_speaking (scheduling re-listen)")
        self._speaking = False
        QTimer.singleShot(600, self._start_listening_if_continuous)

    def _cleanup_workers(self):
        """Drop finished worker threads so the list doesn't grow without bound."""
        self._workers = [w for w in self._workers if w.isRunning()]

    def closeEvent(self, event):
        # Stop the loop and release the mic/threads cleanly on quit.
        self._continuous = False
        self._silence_timer.stop()
        self._recording = False
        self._recorder.close()  # the one and only stream close
        self._stop_remote()
        for t in self._workers:
            t.wait(2000)
        super().closeEvent(event)
