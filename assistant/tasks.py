"""Skill registry: small, concrete actions the assistant can perform.

Each skill is a function returning a spoken-style string. The brain matches the
user's request to a skill. This starts tiny and grows over time; in Phase 2 the
LLM brain can call these as tools.
"""

import datetime
import platform
import subprocess
import webbrowser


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
