"""The brain: turn a user utterance into a spoken reply (and maybe an action).

Phase 1 is a simple keyword matcher so the full voice loop works end-to-end.
This is the seam where Phase 2 plugs in the hybrid LLM:
  - local model (Ollama) for offline conversation / simple tasks
  - cloud LLM API for heavy coding / debugging when online
The public interface is just `respond(text) -> str`, so swapping the internals
won't affect the UI or the rest of the app.
"""

import re

from assistant import db, tasks


class Brain:
    def __init__(self, name: str = "Assistant"):
        self.name = name

    def respond(self, text: str) -> str:
        if not text:
            return "I didn't catch that. Could you say it again?"

        lowered = text.lower().strip()

        # --- Explicit memory: store, then recall (powered by the local DB) ---
        stored = self._maybe_remember(text)
        if stored:
            return stored

        recalled = self._maybe_recall(text, lowered)
        if recalled:
            return recalled

        # --- History-aware questions (powered by the local DB) ---
        # The question the user just asked is logged BEFORE respond() runs, so
        # excluding it (id-wise) isn't necessary here: the *earlier* first/last
        # user turns are by definition before the current one.
        if re.search(r"\b(beginning|first|originally|start|started)\b", lowered) and \
           re.search(r"\b(ask|asked|asking|say|said|saying)\b", lowered):
            first = db.first_turn_of("user")
            return (f'At the start you said: "{first}".'
                    if first else "I don't have any earlier conversation on record.")

        if re.search(r"\b(last|previous|just)\b", lowered) and \
           (re.search(r"\byou\s+(say|said|reply|replied|answer|answered)\b", lowered)
            or re.search(r"\b(response|reply|answer)\b", lowered)):
            last = db.last_turn_of("assistant")
            return (f'I just said: "{last}".'
                    if last else "I haven't said anything yet.")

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

    # --- memory helpers ---
    def _maybe_remember(self, text: str):
        """Store facts the user explicitly states. Returns a confirmation or None."""
        t = text.strip()

        m = re.match(r"(?:please\s+)?remember\s+(?:that\s+)?(.+)", t, re.IGNORECASE)
        if m:
            fact = m.group(1).strip().rstrip(".")
            kv = re.match(r"my\s+(.+?)\s+(?:is|are|=)\s+(.+)", fact, re.IGNORECASE)
            if kv:
                key, val = kv.group(1).strip().lower(), kv.group(2).strip()
                db.save_fact(val, key=key)
                return f"Got it — I'll remember that your {key} is {val}."
            db.save_fact(fact)
            return f"Got it — I'll remember: {fact}."

        # Bare statements like "my favorite color is green" (short keys only, to
        # avoid storing conversational filler like "my day is going great").
        kv = re.match(r"my\s+(.+?)\s+(?:is|are)\s+(.+)", t, re.IGNORECASE)
        if kv and len(kv.group(1).split()) <= 4:
            key, val = kv.group(1).strip().lower(), kv.group(2).strip().rstrip(".")
            db.save_fact(val, key=key)
            return f"Noted — your {key} is {val}."

        return None

    def _maybe_recall(self, text: str, lowered: str):
        """Answer recall questions from stored facts / history. Returns text or None."""
        t = text.strip()

        # "what is my X" / "what's my X" / "what are my X"
        q = re.match(r"what(?:'s| is| are)?\s+my\s+(.+?)\s*\??$", t, re.IGNORECASE)
        if q:
            key = q.group(1).strip().lower()
            val = db.get_fact(key)
            return (f"Your {key} is {val}." if val
                    else f"I don't have anything saved about your {key} yet.")

        # "what do you remember about X" / "what did I say about X" / "do you remember X"
        s = (re.search(r"(?:remember|know|said?|say)\s+about\s+(.+?)\s*\??$", t, re.IGNORECASE)
             or re.match(r"do you remember\s+(.+?)\s*\??$", t, re.IGNORECASE))
        if s:
            term = s.group(1).strip().rstrip("?.")
            hits = [c for _, c in db.search_facts(term)]
            hits += [c for _, c in db.search_turns(term)]
            if hits:
                uniq = list(dict.fromkeys(hits))[:5]
                return "Here's what I have: " + "; ".join(uniq) + "."
            return f"I don't have anything saved about {term}."

        # "what do you remember" / "what do you know about me" / "what have I told you"
        if (re.search(r"what do you (remember|know)", lowered)
                or "what have i told you" in lowered):
            facts = db.all_facts()
            if not facts:
                return "You haven't told me anything to remember yet."
            parts = [f"your {k} is {c}" if k else c for k, c in facts]
            return "Here's what I remember: " + "; ".join(parts) + "."

        return None
