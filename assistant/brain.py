"""The brain: turn a user utterance into a spoken reply (and maybe an action).

Phase 1 is a simple keyword matcher so the full voice loop works end-to-end.
This is the seam where Phase 2 plugs in the hybrid LLM:
  - local model (Ollama) for offline conversation / simple tasks
  - cloud LLM API for heavy coding / debugging when online
The public interface is just `respond(text) -> str`, so swapping the internals
won't affect the UI or the rest of the app.
"""

import re

from assistant import tasks


class Brain:
    def __init__(self, name: str = "Assistant"):
        self.name = name

    def respond(self, text: str) -> str:
        if not text:
            return "I didn't catch that. Could you say it again?"

        lowered = text.lower().strip()

        # --- Simple intent matching (placeholder for the LLM) ---
        if re.search(r"\b(time)\b", lowered):
            return tasks.get_time()

        if re.search(r"\b(date|day|today)\b", lowered):
            return tasks.get_date()

        search = re.search(r"\b(search|google|look up)\b(.*)", lowered)
        if search:
            query = search.group(2).strip(" for").strip()
            return tasks.open_browser(query)

        open_match = re.search(r"\bopen\s+(.+)", lowered)
        if open_match:
            return tasks.open_app(open_match.group(1).strip().title())

        if re.search(r"\b(your name|who are you)\b", lowered):
            return f"I'm {self.name}, your assistant."

        if re.search(r"\b(hello|hi|hey)\b", lowered):
            return f"Hello! {self.name} here. What can I do for you?"

        if re.search(r"\b(thank you|thanks)\b", lowered):
            return "You're welcome."

        # Default: acknowledge. The LLM brain will replace this with real answers.
        return f"You said: {text}. I can't fully handle that yet, but I'm learning."
