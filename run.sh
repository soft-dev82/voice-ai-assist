#!/bin/bash
# Launch the Assistant GUI.
#
# Uses the project's own venv python (absolute path) so it works no matter what
# directory or shell it's invoked from — Terminal, a double-click .app, a Finder
# .command, or a cron/Shortcut. config.py sets all the model/env paths itself, so
# nothing else needs sourcing.
#
# IMPORTANT: do NOT export QT_QPA_PLATFORM=offscreen here — that's only for
# headless import checks; with it set you'd get no visible window.

set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

# Pin the native CPU slice. Launched from Finder (.app / .command), LaunchServices
# can hand us an x86_64 (Rosetta) context. The venv's python is universal, but its
# native wheels (numpy, torch, faster-whisper, XTTS) are arm64-only — so python's
# x86_64 slice dies on `import numpy` before a window ever shows (the "spinning
# wheel" on double-click). Terminal launches arm64 already, which is why the alias
# worked. Force arm64 on Apple Silicon so every launch path matches.
# NOTE: check the HARDWARE, not `uname -m`. When this launcher is itself running
# under Rosetta (which is exactly the broken case), `uname -m` reports "x86_64",
# so it can't tell us whether the machine is Apple Silicon. `hw.optional.arm64`
# reports 1 on Apple Silicon regardless of translation. `arch -arm64` then
# re-execs the native slice even from inside a translated process.
PY="$HERE/.venv/bin/python"
if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = "1" ]; then
    exec arch -arm64 "$PY" main.py
else
    exec "$PY" main.py
fi
