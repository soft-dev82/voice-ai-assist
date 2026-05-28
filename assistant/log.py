"""Minimal flush-on-write logger for diagnosing hangs.

Each call appends a timestamped line and flushes immediately, so if the app
freezes, the last line in assistant.log is the step it hung on. Also echoes to
stdout for when the app is launched from a terminal.
"""

import datetime
import os

import config

LOG_PATH = os.path.join(config.PROJECT_ROOT, "assistant.log")


def log(msg: str):
    line = f"{datetime.datetime.now().isoformat(timespec='milliseconds')}  {msg}"
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
    except Exception:
        pass
    print(line, flush=True)
