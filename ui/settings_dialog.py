"""Settings dialog for the brain provider and the remote command server.

Lets the user pick the brain mode and enter their own cloud API key / endpoint /
model (provider-agnostic, OpenAI-compatible), the local Ollama settings, and
configure the remote assistant server (enable, port, secret token) that lets an
iPhone talk to the assistant over Tailscale via POST /ask.
"""

import os

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

import config
from assistant import remote, store
from assistant.voice_record import SampleRecorder

MODES = [
    ("auto", "Auto (Ollama if running, else cloud)"),
    ("local", "Local only (Ollama)"),
    ("cloud", "Cloud only (your API)"),
    ("keyword", "Offline keyword brain (no LLM)"),
]


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Brain Settings")
        self.setMinimumWidth(460)
        s = store.get_brain_settings()

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.mode = QComboBox()
        for value, label in MODES:
            self.mode.addItem(label, value)
        idx = max(0, [m[0] for m in MODES].index(s["brain_mode"])
                  if s["brain_mode"] in [m[0] for m in MODES] else 0)
        self.mode.setCurrentIndex(idx)
        form.addRow("Mode", self.mode)

        self.ollama_base = QLineEdit(s["ollama_base_url"])
        self.ollama_model = QLineEdit(s["ollama_model"])
        form.addRow("Ollama URL", self.ollama_base)
        form.addRow("Ollama model", self.ollama_model)

        self.cloud_base = QLineEdit(s["cloud_base_url"])
        self.cloud_base.setPlaceholderText("https://api.your-provider.com/v1")
        self.cloud_key = QLineEdit(s["cloud_api_key"])
        self.cloud_key.setEchoMode(QLineEdit.Password)
        self.cloud_key.setPlaceholderText("your API key / token")
        self.cloud_model = QLineEdit(s["cloud_model"])
        self.cloud_model.setPlaceholderText("e.g. gpt-4o, mistral-large, etc.")
        form.addRow("Cloud URL", self.cloud_base)
        form.addRow("Cloud API key", self.cloud_key)
        form.addRow("Cloud model", self.cloud_model)

        layout.addLayout(form)

        note = QLabel(
            "Tip: install Ollama and run `ollama pull llama3.1` for the free local "
            "brain. For cloud, paste any OpenAI-compatible endpoint, key, and model. "
            "Your key is stored locally on this machine only."
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        # --- Personality section ---
        # Shapes how the assistant talks on the LLM path. Read/written via the same
        # grouped-defaults pattern as the brain/remote/voice settings.
        psep = QFrame()
        psep.setFrameShape(QFrame.HLine)
        layout.addWidget(psep)
        layout.addWidget(QLabel("<b>Personality</b>"))

        ps = store.get_persona_settings()
        self.persona_enabled = QCheckBox("Use custom personality")
        self.persona_enabled.setChecked(bool(ps["persona_enabled"]))
        layout.addWidget(self.persona_enabled)

        persona_form = QFormLayout()
        self.persona_prompt = QPlainTextEdit(ps["persona_prompt"])
        # ~5 visible rows; it's free-form multi-line text.
        self.persona_prompt.setFixedHeight(120)
        persona_form.addRow("Persona", self.persona_prompt)
        self.persona_descriptor = QLineEdit(ps["persona_descriptor"])
        persona_form.addRow("Short descriptor", self.persona_descriptor)
        layout.addLayout(persona_form)

        persona_btns = QHBoxLayout()
        persona_reset = QPushButton("Reset to default")
        persona_reset.clicked.connect(self._reset_persona)
        persona_btns.addStretch(1)
        persona_btns.addWidget(persona_reset)
        layout.addLayout(persona_btns)

        pnote = QLabel(
            "This shapes how your assistant talks. Answers are read aloud, so keep "
            "it speech-friendly (no bullet points or markdown). The assistant's "
            "name is added automatically, so you don't need to include it."
        )
        pnote.setWordWrap(True)
        layout.addWidget(pnote)

        # --- Remote control (iPhone) section ---
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        layout.addWidget(sep)

        rs = store.get_remote_settings()
        layout.addWidget(QLabel("<b>Remote control (iPhone) — talk to your assistant</b>"))

        remote_form = QFormLayout()
        self.remote_enabled = QCheckBox("Enable remote assistant server")
        self.remote_enabled.setChecked(rs["remote_enabled"])
        remote_form.addRow(self.remote_enabled)

        self.remote_port = QSpinBox()
        self.remote_port.setRange(1024, 65535)
        self.remote_port.setValue(int(rs["remote_port"]))
        remote_form.addRow("Port", self.remote_port)

        token_row = QHBoxLayout()
        self.remote_token = QLineEdit(rs["remote_token"])
        self.remote_token.setReadOnly(True)
        regen = QPushButton("Regenerate")
        regen.clicked.connect(self._regen_token)
        token_row.addWidget(self.remote_token)
        token_row.addWidget(regen)
        remote_form.addRow("Secret token", token_row)
        layout.addLayout(remote_form)

        self.remote_info = QLabel()
        self.remote_info.setWordWrap(True)
        self.remote_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.remote_info)
        self._refresh_remote_info()

        # --- Voice (cloned, local XTTS v2) section ---
        vsep = QFrame()
        vsep.setFrameShape(QFrame.HLine)
        layout.addWidget(vsep)
        layout.addWidget(QLabel("<b>Voice — local cloned voice (Coqui XTTS v2)</b>"))

        vs = store.get_voice_settings()
        self.voice_enabled = QCheckBox("Use my cloned voice (falls back to system voice)")
        self.voice_enabled.setChecked(bool(vs.get("voice_enabled")))
        layout.addWidget(self.voice_enabled)

        voice_form = QFormLayout()
        self.voice_profile = QComboBox()
        self._reload_profiles(select=vs.get("active_voice", ""))
        voice_form.addRow("Active profile", self.voice_profile)
        layout.addLayout(voice_form)

        vbtns = QHBoxLayout()
        add_voice = QPushButton("Record new voice…")
        add_voice.clicked.connect(self._record_voice)
        del_voice = QPushButton("Delete")
        del_voice.clicked.connect(self._delete_voice)
        vbtns.addWidget(add_voice)
        vbtns.addWidget(del_voice)
        layout.addLayout(vbtns)

        vnote = QLabel(
            "Record a ~15s clip and the assistant speaks in that voice, fully "
            "offline. First use downloads a ~1.8GB model. If the model or audio "
            "isn't available, it automatically uses the system voice instead."
        )
        vnote.setWordWrap(True)
        layout.addWidget(vnote)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    # --- voice profile helpers ---
    def _reload_profiles(self, select: str = ""):
        """Refill the profile combo from the store, selecting `select` if present."""
        self.voice_profile.clear()
        profiles = store.list_voice_profiles()
        if not profiles:
            self.voice_profile.addItem("(none — record one below)", "")
        for name in sorted(profiles):
            self.voice_profile.addItem(name, name)
        if select:
            idx = self.voice_profile.findData(select)
            if idx >= 0:
                self.voice_profile.setCurrentIndex(idx)

    def _record_voice(self):
        dlg = _RecordDialog(self)
        if dlg.exec() == QDialog.Accepted and dlg.saved_name:
            # add_voice_profile also makes it active + enables cloned voice.
            self._reload_profiles(select=dlg.saved_name)
            self.voice_enabled.setChecked(True)

    def _delete_voice(self):
        name = self.voice_profile.currentData()
        if not name:
            return
        profile = store.list_voice_profiles().get(name, {})
        store.delete_voice_profile(name)
        # Best-effort cleanup of the reference wav and any cached latents.
        wav = profile.get("wav")
        for path in ([wav, wav + ".latents.pt"] if wav else []):
            try:
                if os.path.isfile(path):
                    os.remove(path)
            except OSError:
                pass
        self._reload_profiles(select=store.get_voice_settings().get("active_voice", ""))

    def _reset_persona(self):
        # Restore the shared default constants (same source the brain falls back to).
        self.persona_prompt.setPlainText(store.DEFAULT_PERSONA_PROMPT)
        self.persona_descriptor.setText(store.DEFAULT_PERSONA_DESCRIPTOR)
        self.persona_enabled.setChecked(True)

    def _regen_token(self):
        self.remote_token.setText(store.regenerate_remote_token())
        self._refresh_remote_info()

    def _refresh_remote_info(self):
        host = remote.resolve_host("auto")
        port = self.remote_port.value()
        ts = remote.tailscale_ip()
        ts_line = (f"Tailscale IP detected: <b>{ts}</b>" if ts
                   else "Tailscale not detected yet — install it and run "
                        "<tt>tailscale up</tt> on this Mac.")
        self.remote_info.setText(
            f"{ts_line}<br>"
            f"<b>Talk to your assistant (recommended):</b> POST to "
            f"<b>http://{host}:{port}/ask</b>, header "
            f"<tt>Authorization: Bearer &lt;token above&gt;</tt>, JSON body "
            f"<tt>{{\"text\": \"what time is it\"}}</tt>. Response "
            f"<tt>{{\"reply\": \"…\", \"spoke\": true}}</tt>.<br>"
            f"<b>iPhone Shortcut:</b> Dictate Text → Get Contents of URL (POST the "
            f"URL above, add the Authorization header, JSON body key <tt>text</tt> = "
            f"the dictated text) → Get Dictionary Value <tt>reply</tt> → Speak Text. "
            f"Name it and Add to Siri to say “Hey Siri, ask my assistant.” Your iPhone "
            f"must be on the same Tailscale tailnet.<br>"
            f"<i>Legacy:</i> POST <tt>/command</tt> with <tt>{{\"cmd\": \"…\"}}</tt> "
            f"still runs a raw shell command.<br>"
            f"<i>This token gives full control of your Mac — the assistant can run "
            f"commands on your behalf — so keep it secret.</i>"
        )

    def _on_save(self):
        store.save_brain_settings({
            "brain_mode": self.mode.currentData(),
            "ollama_base_url": self.ollama_base.text().strip(),
            "ollama_model": self.ollama_model.text().strip(),
            "cloud_base_url": self.cloud_base.text().strip(),
            "cloud_api_key": self.cloud_key.text().strip(),
            "cloud_model": self.cloud_model.text().strip(),
        })
        store.save_remote_settings({
            "remote_enabled": self.remote_enabled.isChecked(),
            "remote_port": self.remote_port.value(),
        })
        store.save_voice_settings({
            "voice_enabled": self.voice_enabled.isChecked(),
            "active_voice": self.voice_profile.currentData() or "",
        })
        store.save_persona_settings({
            "persona_enabled": self.persona_enabled.isChecked(),
            "persona_prompt": self.persona_prompt.toPlainText().strip(),
            "persona_descriptor": self.persona_descriptor.text().strip(),
        })
        self.accept()


class _RecordDialog(QDialog):
    """Modal ~15s enrollment recorder with a live level meter.

    Press Record to capture; it auto-stops at config.VOICE_SAMPLE_SECONDS (or on
    Stop). On save, the clip is written to VOICES_DIR/<name>.wav and registered as
    a voice profile (which also makes it active + enables the cloned voice).
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Record a voice sample")
        self.setMinimumWidth(420)
        self.saved_name = None
        self._recorder = SampleRecorder()
        self._recording = False

        layout = QVBoxLayout(self)

        form = QFormLayout()
        self.name = QLineEdit()
        self.name.setPlaceholderText("e.g. Armand, or British accent")
        form.addRow("Profile name", self.name)
        layout.addLayout(form)

        prompt = QLabel(
            "Read this aloud at a natural pace when recording (about 15 seconds):\n\n"
            "“Hello, this is my voice. I'm recording a short sample so my "
            "assistant can learn how I sound. I'll read a couple of sentences "
            "clearly and steadily, with a natural rhythm, to give it plenty of "
            "clean audio to work from.”"
        )
        prompt.setWordWrap(True)
        layout.addWidget(prompt)

        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setTextVisible(False)
        layout.addWidget(self.meter)

        self.status = QLabel("Ready to record.")
        layout.addWidget(self.status)

        row = QHBoxLayout()
        self.rec_button = QPushButton("●  Record")
        self.rec_button.clicked.connect(self._toggle)
        row.addWidget(self.rec_button)
        layout.addLayout(row)

        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        buttons.rejected.connect(self._cancel)
        layout.addWidget(buttons)

        # Poll level + elapsed time; drives the meter and the auto-stop.
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._tick)

    def _toggle(self):
        if not self._recording:
            name = self.name.text().strip()
            if not name:
                QMessageBox.warning(self, "Name required",
                                    "Please name this voice profile first.")
                return
            self._recorder.start()
            self._recording = True
            self.rec_button.setText("■  Stop")
            self.status.setText("Recording… speak now.")
            self._timer.start()
        else:
            self._finish()

    def _tick(self):
        # Scale RMS (~0..0.3 typical) to the 0..100 meter.
        self.meter.setValue(min(100, int(self._recorder.level() * 400)))
        secs = self._recorder.seconds()
        self.status.setText(f"Recording… {secs:.0f}s / {config.VOICE_SAMPLE_SECONDS}s")
        if secs >= config.VOICE_SAMPLE_SECONDS:
            self._finish()

    def _finish(self):
        self._timer.stop()
        self._recording = False
        self.rec_button.setText("●  Record")
        name = self.name.text().strip()
        wav_path = os.path.join(config.VOICES_DIR, f"{name}.wav")
        dur = self._recorder.stop_and_save(wav_path)
        if dur < 6:
            QMessageBox.warning(
                self, "Sample too short",
                f"Captured only {dur:.0f}s. XTTS needs at least ~6 seconds of "
                "clean speech; please record again.")
            self.status.setText("Too short — try again.")
            return
        store.add_voice_profile(name, wav_path, language=config.XTTS_LANGUAGE)
        self.saved_name = name
        self.accept()

    def _cancel(self):
        self._timer.stop()
        self._recorder.cancel()
        self.reject()
