"""Settings dialog for the brain provider.

Lets the user pick the brain mode and enter their own cloud API key / endpoint /
model (provider-agnostic, OpenAI-compatible), plus the local Ollama settings.
"""

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
)

from assistant import store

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

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_save(self):
        store.save_brain_settings({
            "brain_mode": self.mode.currentData(),
            "ollama_base_url": self.ollama_base.text().strip(),
            "ollama_model": self.ollama_model.text().strip(),
            "cloud_base_url": self.cloud_base.text().strip(),
            "cloud_api_key": self.cloud_key.text().strip(),
            "cloud_model": self.cloud_model.text().strip(),
        })
        self.accept()
