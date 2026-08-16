# Assistant

A cross-platform, voice-driven personal AI assistant. You speak to it, it
converses back in your own cloned voice, and it can take real actions on your
machine. Built in Python with PySide6. Runs on macOS and Windows. Everything —
speech, brain, and voice — can run fully local and offline.

## Architecture

The app is split into independent, swappable pieces:

| Piece | File | What it does |
|-------|------|--------------|
| Speech-to-text | `assistant/stt.py` | Whisper (local, offline once cached) |
| Brain | `assistant/brain.py` | Hybrid: LLM with tool-calling, keyword fallback |
| LLM client | `assistant/llm.py` | Provider-agnostic (Ollama local + OpenAI-style cloud) |
| Tools / skills | `assistant/tools.py`, `assistant/tasks.py` | time, date, web search, open app, run command, memory |
| Text-to-speech | `assistant/tts.py` | Cloned voice (Coqui XTTS v2, local) → system voice failsafe |
| Voice cloning | `assistant/voice_clone.py`, `assistant/voice_record.py` | XTTS synthesis + in-app sample recorder |
| Memory / history | `assistant/db.py`, `assistant/store.py` | SQLite facts + conversation, JSON settings |
| Remote channel | `assistant/remote.py` | Token-gated, Tailscale-bound HTTP `/ask` |
| UI | `ui/main_window.py`, `ui/settings_dialog.py`, `ui/spiral_view.py` | PySide6 window + settings |

## The brain: tool-calling with a keyword safety net

`respond(text)` routes in three layers, always leaving a working reply:

1. **LLM with tools.** When an LLM provider is reachable (Ollama by default, or a
   configured cloud endpoint), the question goes to the model along with your
   stored facts and recent conversation. The model can call tools —
   `get_time`, `get_date`, `web_search`, `open_app`, `run_command`,
   `remember_fact`, `recall_fact`, `list_facts`, `search_memory` — and the brain
   loops call → run tool → feed result back until the model gives a final answer.
2. **Two tool-calling transports.** Native OpenAI-style function-calling is used
   when the model supports it (detected once and cached per base-url+model). If
   the endpoint reports it can't do native tools, the brain automatically falls
   back to a **prompted-JSON action protocol** so tool use still works.
3. **Keyword brain.** If no provider is available (or a call fails), the original
   offline keyword brain answers. This path needs no network and is never
   removed, so the app is never mute. Explicit "remember …" statements are stored
   before any of this, so memory works regardless of which brain replies.

Local actions (open app, web search, run command) auto-run with no confirmation
step — the intended behavior for a personal single-user machine.

## Voice cloning (Coqui XTTS v2, local)

Text-to-speech prefers **your own cloned voice**, synthesized locally with Coqui
XTTS v2 (the maintained `coqui-tts` fork, import path `TTS`). No cloud API is
used for voice.

- **Multiple named voice profiles.** Settings supports several profiles (e.g. one
  per voice/accent); each stores a reference wav and language. You pick the
  active one. Add more later without touching code.
- **In-app enrollment.** Record a ~15-second speech sample right in the app
  (`assistant/voice_record.py`); it's saved to the gitignored `voices/` dir and
  never committed or synced.
- **System-voice failsafe.** Any failure — cloned voice disabled, no active
  profile, package/model missing, or a synthesis/playback error — degrades
  cleanly to the platform's native voice (macOS `say`, Windows SAPI, else
  pyttsx3). The app always speaks.

### The XTTS weight (be aware)

- The XTTS v2 model is **~1.8 GB**. First use downloads it into the gitignored
  `models/tts/…` dir; afterwards it loads from disk with no network. On this
  repo it is already downloaded.
- Runs on **CPU** by default (a few seconds per sentence on Apple silicon). Apple
  `mps` is deliberately avoided — XTTS v2 hangs on it.
- XTTS v2's model license (**CPML**) is **non-commercial**. Fine for this personal
  app; do not ship it in a commercial product.
- Pins matter: `torch`/`torchaudio` 2.8 and `transformers` 4.57.x are pinned in
  `requirements.txt` for compatibility with `coqui-tts` 0.27 — see the comments
  there before upgrading.

**No fallback was taken** — voice cloning runs fully locally with XTTS v2.

## Personality

The default persona is a gentle blend of warm-personable-companion +
concise-professional + light-wit, and it's **name-agnostic** (the assistant's
name is injected at runtime, so renaming it never breaks the persona). Edit the
persona freely in Settings — changes take effect on the next utterance with no
restart. The persona only shapes the LLM path; the keyword fallback replies are
canned and untouched. Turning the persona off restores a plain, neutral system
prompt.

## Remote: talk to your assistant from your phone

`assistant/remote.py` exposes a token-authenticated HTTP server. The primary
endpoint is **`POST /ask`**: it takes natural language, routes it through the
*same* Brain the local mic uses, and returns the reply. Because it's the real
Brain, `/ask` can call tools — including `run_command` — so an approved remote
user gets genuine machine control, not just chat. The legacy `POST /command`
(raw shell) is kept for backward-compat with existing iPhone Shortcuts.

Security model:

- **Token required on every request** (`Authorization: Bearer <token>` or
  `X-Token`). Missing/wrong token → 401, nothing runs.
- **Tailscale-bound.** Binds to the machine's Tailscale IP (100.x.y.z) when
  available, else `127.0.0.1`. It **never** binds `0.0.0.0` and does not use
  `tailscale funnel`/`serve`, so the channel is reachable only from your own
  tailnet devices, never the public internet.
- **Persistent low-latency channel.** Speaks HTTP/1.1 keep-alive so a burst of
  `/ask` calls reuses one warm WireGuard connection — SSH-tunnel-like latency
  with no separate tunnel.
- **Everything is logged.** The token is effectively root-equivalent (it can
  reach `run_command`); treat it like a root password.

Remote is **off by default**; enable it and manage the token/host/port in
Settings.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

- First time you talk, Whisper downloads its model (~140 MB for "base"). Grant
  microphone permission when macOS asks.
- To use the local LLM brain, install [Ollama](https://ollama.com) and pull a
  model (e.g. `ollama pull llama3.1`). Without it, the app uses the keyword brain
  (or a cloud endpoint if you configure one in Settings).
- To use your cloned voice, record a ~15s sample in Settings and enable it. First
  synthesis pulls the ~1.8 GB XTTS v2 model (already present in this repo).

## Syncing between Mac and Windows

This is a Git repo. Push from your Mac, clone/pull on Windows, run the same setup
there. Source is identical on both; only PyInstaller packaging runs per-machine.
Models (`models/`), recorded voices (`voices/`), the SQLite DB, and settings are
gitignored, so your personal data and large weights are never committed.
