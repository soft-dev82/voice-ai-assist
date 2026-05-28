"""The brain: turn a user utterance into a reply.

Routing:
  1. Explicit "remember ..." statements are always stored first, so facts persist
     no matter which brain answers.
  2. If an LLM provider is available (Ollama by default, or a configured cloud
     endpoint), the question is answered by the model, with the user's stored
     facts and recent conversation supplied as context (so it remembers).
  3. Otherwise we fall back to the simple keyword brain so the app always replies.

The public interface is just `respond(text) -> str`.
"""

import re

from assistant import db, llm, store, tasks
from assistant.log import log


class Brain:
    def __init__(self, name: str = "Assistant"):
        self.name = name

    def respond(self, text: str) -> str:
        if not text:
            return "I didn't catch that. Could you say it again?"

        # Always persist explicit memories, regardless of which brain answers.
        stored = self._maybe_remember(text)
        if stored:
            return stored

        provider = self._select_provider()
        if provider:
            try:
                return llm.chat(self._build_messages(text), **provider)
            except Exception as exc:
                log(f"brain: provider failed ({exc}); using keyword fallback")

        return self._keyword_respond(text)

    # --- provider selection ---
    def _select_provider(self):
        s = store.get_brain_settings()
        mode = s["brain_mode"]
        ollama = {"base_url": s["ollama_base_url"], "api_key": "ollama",
                  "model": s["ollama_model"]}
        cloud = {"base_url": s["cloud_base_url"], "api_key": s["cloud_api_key"],
                 "model": s["cloud_model"]}
        cloud_ok = bool(s["cloud_base_url"] and s["cloud_model"])

        if mode == "keyword":
            return None
        if mode == "cloud":
            return cloud if cloud_ok else None
        if mode == "local":
            return ollama if llm.ollama_available(s["ollama_base_url"]) else None
        # auto: Ollama is the default muscle; cloud only if local is unavailable.
        if llm.ollama_available(s["ollama_base_url"]):
            return ollama
        if cloud_ok and llm.endpoint_reachable(s["cloud_base_url"]):
            return cloud
        return None

    def _build_messages(self, text: str):
        system = (
            f"You are {self.name}, a helpful voice assistant running on the user's "
            "computer. Keep answers concise and conversational, since they may be read "
            "aloud. Use the known facts and recent conversation to remember context."
        )
        messages = [{"role": "system", "content": system}]

        facts = db.all_facts()
        if facts:
            lines = [f"- {k}: {c}" if k else f"- {c}" for k, c in facts]
            messages.append({"role": "system",
                             "content": "Known facts about the user:\n" + "\n".join(lines)})

        history = db.recent_turns(20)
        for role, content, _ in history:
            messages.append({"role": "user" if role == "user" else "assistant",
                             "content": content})
        # The current user turn is logged before respond() runs, so it's usually the
        # last history entry; append it only if it isn't already there.
        if not history or history[-1][1] != text:
            messages.append({"role": "user", "content": text})
        return messages

    # --- keyword fallback brain ---
    def _keyword_respond(self, text: str) -> str:
        lowered = text.lower().strip()

        recalled = self._maybe_recall(text, lowered)
        if recalled:
            return recalled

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

        kv = re.match(r"my\s+(.+?)\s+(?:is|are)\s+(.+)", t, re.IGNORECASE)
        if kv and len(kv.group(1).split()) <= 4:
            key, val = kv.group(1).strip().lower(), kv.group(2).strip().rstrip(".")
            db.save_fact(val, key=key)
            return f"Noted — your {key} is {val}."

        return None

    def _maybe_recall(self, text: str, lowered: str):
        """Answer recall questions from stored facts / history. Returns text or None."""
        t = text.strip()

        q = re.match(r"what(?:'s| is| are)?\s+my\s+(.+?)\s*\??$", t, re.IGNORECASE)
        if q:
            key = q.group(1).strip().lower()
            val = db.get_fact(key)
            return (f"Your {key} is {val}." if val
                    else f"I don't have anything saved about your {key} yet.")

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

        if (re.search(r"what do you (remember|know)", lowered)
                or "what have i told you" in lowered):
            facts = db.all_facts()
            if not facts:
                return "You haven't told me anything to remember yet."
            parts = [f"your {k} is {c}" if k else c for k, c in facts]
            return "Here's what I remember: " + "; ".join(parts) + "."

        return None
