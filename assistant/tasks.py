"""Skill registry: small, concrete actions the assistant can perform.

Each skill is a function returning a spoken-style string. The brain matches the
user's request to a skill. This starts tiny and grows over time; in Phase 2 the
LLM brain can call these as tools.
"""

import datetime
import platform
import subprocess
import webbrowser

from assistant.log import log


def get_time() -> str:
    now = datetime.datetime.now()
    return f"It's {now.strftime('%-I:%M %p')}."


def get_date() -> str:
    now = datetime.datetime.now()
    return f"Today is {now.strftime('%A, %B %-d, %Y')}."


def open_browser(query: str = "") -> str:
    if query:
        webbrowser.open(f"https://www.google.com/search?q={query}")
        return f"Searching the web for {query}."
    webbrowser.open("https://www.google.com")
    return "Opening your browser."


def open_app(name: str) -> str:
    """Open an application by name (cross-platform best effort)."""
    system = platform.system()
    try:
        if system == "Darwin":
            subprocess.Popen(["open", "-a", name])
        elif system == "Windows":
            subprocess.Popen(["cmd", "/c", "start", "", name], shell=False)
        else:
            subprocess.Popen([name.lower()])
        return f"Opening {name}."
    except Exception:
        return f"Sorry, I couldn't open {name}."


# How long a shell command may run before we give up on it. Machine-control
# actions (open an app, toggle something, read a file) finish fast; a runaway
# command shouldn't wedge the brain's tool-call loop — or a remote /ask request
# thread — forever.
RUN_COMMAND_TIMEOUT = 60


def run_command(command: str) -> str:
    """Run a shell command on this machine and return a spoken-style summary.

    This is the brain's hands on the computer. Per the locked single-user-machine
    decision, LOCAL actions auto-run with NO confirmation step, so this executes
    immediately — the same trust model as the legacy remote /command endpoint
    (the token + Tailscale boundary is the guard, not input sanitization). It runs
    identically whether the brain was reached locally at the mic or remotely over
    /ask, so an approved remote user gets the same machine control the owner has.

    We shell out with `shell=True` so ordinary command lines ("ls ~/Desktop",
    "echo hi") work verbatim on both macOS/zsh and Windows/cmd. Output is captured
    (not streamed to a terminal the user may not be looking at) and folded into a
    short reply the model can narrate; every invocation is logged. It never raises
    — tools must never crash the brain — so failures come back as a message.
    """
    command = (command or "").strip()
    if not command:
        return "There was no command to run."
    log(f"tasks.run_command: EXEC {command!r}")
    try:
        proc = subprocess.run(command, shell=True, capture_output=True,
                              text=True, timeout=RUN_COMMAND_TIMEOUT)
    except subprocess.TimeoutExpired:
        log(f"tasks.run_command: TIMEOUT {command!r}")
        return f"The command timed out after {RUN_COMMAND_TIMEOUT} seconds."
    except Exception as exc:  # noqa: BLE001 — never crash the caller.
        log(f"tasks.run_command: FAILED {command!r}: {exc}")
        return f"I couldn't run that command: {exc}"

    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    # Keep the narration compact; a long dump is unpleasant read aloud and can
    # bloat the tool-result message fed back to the model. The full streams are
    # logged above for debugging if needed.
    def _clip(s: str, limit: int = 1500) -> str:
        return s if len(s) <= limit else s[:limit] + " …(truncated)"

    if proc.returncode == 0:
        return (f"Command finished. Output: {_clip(out)}" if out
                else "Command finished with no output.")
    detail = err or out or "no output"
    return f"Command exited with code {proc.returncode}. {_clip(detail)}"
