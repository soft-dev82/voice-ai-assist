# Assistant

A cross-platform, voice-driven AI assistant. You speak to it, it converses back
and performs tasks. Built in Python with PySide6. Runs on macOS and Windows.

## Architecture

The app is split into independent, swappable pieces:

| Piece | File | Phase 1 (now) | Phase 2 (later) |
|-------|------|---------------|-----------------|
| Speech-to-text | `assistant/stt.py` | Whisper (local) | same |
| Brain | `assistant/brain.py` | keyword matching | hybrid LLM: Ollama offline + cloud API online |
| Skills | `assistant/tasks.py` | time, date, search, open app | grows over time |
| Text-to-speech | `assistant/tts.py` | system voice (pyttsx3) | your own voice (Coqui XTTS clone) |
| UI | `ui/main_window.py` | PySide6 window | same |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The first time you talk, Whisper downloads its model (~140 MB for "base").
Grant microphone permission when macOS asks.

## Syncing between Mac and Windows

This is a Git repo. Push to GitHub from your Mac, clone/pull on Windows, and run
the same setup steps there. The source code is identical on both; only the
packaging step (PyInstaller) runs separately on each machine.
