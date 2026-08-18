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

import requests

from assistant import db, llm, store, tasks, tools
from assistant.log import log

# Bound the tool-call loop so a stubborn model can't spin forever asking for
# tools. A handful of rounds is plenty for chained actions.
MAX_TOOL_ITERATIONS = 5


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
                return self._clean_reply(self._llm_respond(text, provider)) \
                    or self._keyword_respond(text)
            except Exception as exc:
                log(f"brain: provider failed ({exc}); using keyword fallback")

        return self._keyword_respond(text)

    def _clean_reply(self, reply: str) -> str:
        """Final safety net: never show the user a raw tool-call JSON blob that
        slipped through (so it also never gets logged back into history). Catches
        both parseable calls and malformed JSON that only *looks* like a call."""
        r = (reply or "").strip()
        looks_like_call = r.startswith("{") and (
            llm.salvage_tool_call(r) is not None
            or any(m in r for m in ('"name"', '"parameters"', '"arguments"',
                                    '"action"', '"command"', '"function"',
                                    'tool_call')))
        if looks_like_call:
            log("brain: suppressed a raw tool-call JSON reply")
            return "Sorry — I got tangled up on that one. Could you try asking again?"
        # Strip inline pseudo-tool-calls the model sometimes drops into prose,
        # e.g. run_command("open -a 'Tea'") or play_music("x") — never show those.
        for name in tools.tool_names():
            r = re.sub(rf"\b{name}\s*\([^)]*\)", "", r)
        r = re.sub(r"\s{2,}", " ", r).strip(" -–—:;,")
        return r

    # --- LLM brain with tool-calling -----------------------------------------
    def _llm_respond(self, text: str, provider: dict) -> str:
        """Answer via the LLM, letting it call tools, then narrate the result.

        Strategy: use native OpenAI function-calling when the model supports it
        (cached per base_url+model). If the endpoint rejects `tools` with the
        "does not support tools" signal, fall through to a prompted-JSON action
        protocol. Any hard failure bubbles up so respond() uses the keyword
        brain — the offline path and memory features stay intact.
        """
        base_url, model = provider["base_url"], provider["model"]
        supported = llm.get_cached_tool_support(base_url, model)

        if supported is not False:
            try:
                return self._native_tool_loop(text, provider)
            except requests.HTTPError as exc:
                if llm.is_tools_unsupported_error(exc):
                    log(f"brain: {model} lacks native tools; using prompted-JSON")
                    llm.set_cached_tool_support(base_url, model, False)
                else:
                    raise

        return self._prompted_tool_loop(text, provider)

    def _native_tool_loop(self, text: str, provider: dict) -> str:
        """Native function-calling loop: call -> run tools -> feed back -> repeat."""
        base_url, model = provider["base_url"], provider["model"]
        messages = self._build_messages(text)
        specs = tools.tool_specs()

        for _ in range(MAX_TOOL_ITERATIONS):
            message = llm.chat(messages, tools=specs, **provider)
            # First successful tool-turn proves the model supports native tools.
            llm.set_cached_tool_support(base_url, model, True)

            calls = llm.message_tool_calls(message)
            if not calls:
                content = (message.get("content") or "").strip()
                # Small models sometimes dump the tool call into content as JSON
                # instead of the structured tool_calls field. Rather than showing
                # the user raw JSON, recover the call, run it, and let the model
                # narrate the result on the next turn.
                salvaged = llm.salvage_tool_call(content)
                if salvaged and salvaged[0] in tools.tool_names():
                    name, args = salvaged
                    log(f"brain: salvaged tool call from content -> {name}")
                    result = tools.run_tool(name, args)
                    messages.append({"role": "assistant", "content": content})
                    messages.append({"role": "user",
                                     "content": f"Tool {name} result: {result}\n"
                                                "Now reply to the user in plain text."})
                    continue
                # Content that only LOOKS like a tool call (unknown tool or
                # malformed JSON) — never show it. Force one plain-text answer.
                if content.startswith("{"):
                    log("brain: unrunnable tool-call content; forcing a plain reply")
                    messages.append({"role": "user",
                                     "content": "Reply to me directly in plain English "
                                                "now — no JSON and no tool calls."})
                    forced = llm.chat(messages, **provider)
                    forced = forced.strip() if isinstance(forced, str) else ""
                    return forced or self._keyword_respond(text)
                return content or self._keyword_respond(text)

            # Append the assistant's tool_calls message verbatim BEFORE the tool
            # results (the API rejects the sequence otherwise). Keep content as-is
            # (often null) — don't coerce to "".
            messages.append(message)
            for call in calls:
                fn = call.get("function", {})
                name = fn.get("name", "")
                args = tools.parse_args(fn.get("arguments"))
                result = tools.run_tool(name, args)
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": result})

        # Exhausted the loop; ask once more for a plain summary of what happened.
        final = llm.chat(messages, **provider)
        return final.strip() if isinstance(final, str) and final.strip() \
            else self._keyword_respond(text)

    def _prompted_tool_loop(self, text: str, provider: dict) -> str:
        """Fallback for models with no native tools: JSON-action convention."""
        messages = self._build_messages(text)
        messages.insert(1, {"role": "system", "content": self._prompted_tools_system()})

        for _ in range(MAX_TOOL_ITERATIONS):
            reply = llm.chat(messages, **provider)
            reply = reply.strip() if isinstance(reply, str) else ""
            action = llm.parse_prompted_action(reply)
            if not action:
                # Plain prose -> this is the answer.
                return reply or self._keyword_respond(text)

            result = tools.run_tool(action["action"], action["args"])
            # Feed the action + result back so the model narrates the outcome.
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user",
                             "content": f"Action result: {result}\nNow answer the user."})

        return self._keyword_respond(text)

    def _prompted_tools_system(self) -> str:
        return (
            "You can take actions. When an action is needed, reply with ONLY a JSON "
            "object on its own, no prose, of the form:\n"
            '  {"action": "<tool_name>", "args": { ... }}\n'
            "If no action is needed, reply normally in plain text. Never mix prose "
            "and JSON.\n\nAvailable actions:\n" + tools.prompt_tools_doc()
        )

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
        # Persona leads the system prompt. Read fresh from the store every turn so
        # edits in Settings take effect on the next utterance with no restart. This
        # only affects the LLM path; the keyword fallback replies are canned and
        # stay untouched, so the offline path is unchanged. The persona itself tells
        # the model to lean on the known-facts and history blocks appended below, so
        # those must stay exactly as-is (removing them would break memory).
        p = store.get_persona_settings()
        persona = (p.get("persona_prompt") or "").strip()
        if p.get("persona_enabled") and persona:
            if "{name}" in persona:
                # Power users can place the name themselves via a {name} token.
                # Guard .format so a stray/unescaped brace in user text can't crash.
                try:
                    system = persona.format(name=self.name)
                except (KeyError, IndexError, ValueError):
                    system = f"You are {self.name}. " + persona
            else:
                # Keep the persona name-agnostic and prepend the name here, so the
                # stored text never doubles the name.
                system = f"You are {self.name}. " + persona
        else:
            system = (
                f"You are {self.name}, a helpful voice assistant running on the "
                "user's computer. Keep answers concise and conversational, since "
                "they may be read aloud. Use the known facts and recent "
                "conversation to remember context."
            )
        messages = [{"role": "system", "content": system}]

        # Always-on grounding rules, appended regardless of the user's persona so
        # a custom persona can't accidentally drop them. This is the fix for the
        # model inventing weather/facts: it must ACT via tools and never fabricate.
        messages.append({"role": "system", "content": self._grounding_rules()})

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

    def _grounding_rules(self) -> str:
        """Non-negotiable rules that keep the model factual and action-oriented.

        Kept separate from the (user-editable) persona so it's always present.
        Two jobs: (1) reach for tools to DO things and to fetch live data, and
        (2) never invent facts — if a tool fails, say so plainly.
        """
        return (
            "You run on the user's real Mac and can take real actions with tools. "
            "Rules:\n"
            "- The MOST IMPORTANT rule: once a tool returns a result, that result "
            "is the truth. Answer using it and state it directly. Never say you "
            "'don't have access', 'can't get it', or 'aren't sure' after a tool "
            "already gave you the answer.\n"
            "- To DO something — create a note/list (create_note), add reminders "
            "(add_reminders), play music (play_music), open an app, or control the "
            "Mac — call the tool and let it happen. Don't just describe it or "
            "suggest apps. For anything with no specific tool, use run_command (any "
            "shell command) or run_applescript (control any Mac app). You have full "
            "control; don't tell the user to do it themselves.\n"
            "- For current or factual info (weather, prices, news, 'today', 'now', "
            "people), call a tool (get_weather, web_search, research) and answer "
            "from what it returns — not from memory.\n"
            "- Never invent facts or make up a tool's output. If a tool genuinely "
            "failed, say so briefly in one sentence.\n"
            "- Never mention being an AI, your training, or a knowledge cutoff.\n"
            "- Keep replies short, complete, and natural to say aloud. Always give "
            "the actual answer — never reply with only a source note or a fragment, "
            "and never mention tool names or output JSON to the user."
        )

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
