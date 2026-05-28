"""Settings dialog for the brain provider and the remote command server.

Lets the user pick the brain mode and enter their own cloud API key / endpoint /
model (provider-agnostic, OpenAI-compatible), the local Ollama settings, and
configure the iPhone remote-control server (enable, port, secret token).
"""

from PySide6.QtCore import Qt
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
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from assistant import remote, store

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
        self.cloud_model.setPlaceholderText("e.g. gpt-4o, claude-..., etc.")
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

        # --- Remote control (iPhone) section ---
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        layout.addWidget(sep)

        rs = store.get_remote_settings()
        layout.addWidget(QLabel("<b>Remote control (iPhone) — runs arbitrary shell</b>"))

        remote_form = QFormLayout()
        self.remote_enabled = QCheckBox("Enable remote command server")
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

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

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
            f"iPhone Shortcut → POST to <b>http://{host}:{port}/command</b><br>"
            f"Header <tt>Authorization: Bearer &lt;token above&gt;</tt>, "
            f"JSON body <tt>{{\"cmd\": \"your shell command\"}}</tt>.<br>"
            f"<i>Anyone with this token can run shell commands on your Mac — keep it secret.</i>"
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
        self.accept()
