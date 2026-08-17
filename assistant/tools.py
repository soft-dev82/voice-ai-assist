"""Tool registry: the single source of truth for actions the LLM brain can call.

Why one registry: the native OpenAI function-calling path and the prompted-JSON
fallback path (for models without native tool support) must advertise the *same*
tools, or the two paths drift and the model gets confused. So both derive from
the entries defined here:

  * tool_specs()      -> the OpenAI `tools` array (native function-calling).
  * prompt_tools_doc() -> a human/LLM-readable listing for the prompted-JSON
                          system message.
  * run_tool(name, args) -> execute a tool safely, returning a spoken-style
                            string (never raises — the app must never go mute).

The action handlers wrap the existing skills in assistant/tasks.py plus a few
memory tools backed by assistant/db.py, so the LLM can remember/recall the same
facts the keyword brain uses. Per the locked single-user-machine decision, LOCAL
tools auto-run with no confirmation step.
"""

import json

from assistant import db, tasks
from assistant.log import log


# --- memory tool handlers (thin wrappers over db.py so the LLM shares storage) ---
def _remember_fact(content: str, key: str | None = None) -> str:
    """Persist a fact. With a key it behaves like a keyed value (replaces prior)."""
    content = (content or "").strip()
    if not content:
        return "There was nothing to remember."
    key = (key or "").strip().lower() or None
    db.save_fact(content, key=key)
    if key:
        return f"Got it — I'll remember that your {key} is {content}."
    return f"Got it — I'll remember: {content}."


def _recall_fact(key: str) -> str:
    key = (key or "").strip().lower()
    if not key:
        return "Tell me which detail you'd like me to recall."
    val = db.get_fact(key)
    return (f"Your {key} is {val}." if val
            else f"I don't have anything saved about your {key} yet.")


def _list_facts() -> str:
    facts = db.all_facts()
    if not facts:
        return "You haven't told me anything to remember yet."
    parts = [f"your {k} is {c}" if k else c for k, c in facts]
    return "Here's what I remember: " + "; ".join(parts) + "."


def _search_memory(term: str) -> str:
    term = (term or "").strip()
    if not term:
        return "Give me a word or topic to search your memory for."
    hits = [c for _, c in db.search_facts(term)]
    hits += [c for _, c in db.search_turns(term)]
    if hits:
        uniq = list(dict.fromkeys(hits))[:5]
        return "Here's what I found: " + "; ".join(uniq) + "."
    return f"I don't have anything saved about {term}."


# --- the registry -------------------------------------------------------------
# Each entry: name -> {description, parameters (JSON Schema), handler}. The
# handler signature must accept exactly the schema's properties as kwargs.
# Schemas are kept minimal/standard so the same spec is accepted by both Ollama
# and stricter cloud endpoints.
_REGISTRY: dict[str, dict] = {
    "get_time": {
        "description": "Get the current local time.",
        "parameters": {"type": "object", "properties": {}},
        "handler": lambda: tasks.get_time(),
    },
    "get_date": {
        "description": "Get today's date.",
        "parameters": {"type": "object", "properties": {}},
        "handler": lambda: tasks.get_date(),
    },
    "web_search": {
        "description": (
            "Search the web and get back REAL, current result snippets as text. "
            "Use this for ANY question about current events, facts, people, prices, "
            "news, or anything that may have changed since your training — then "
            "answer FROM the returned text. Do not answer such questions from memory."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string",
                          "description": "What to search the web for."},
            },
            "required": ["query"],
        },
        "handler": lambda query="": tasks.web_search(query),
    },
    "get_weather": {
        "description": (
            "Get the REAL current weather for a place. Always use this for weather "
            "questions — never guess conditions. Leave location empty for the "
            "user's current area."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string",
                             "description": "City or place, e.g. 'Sacramento'. "
                                            "Empty = the user's current area."},
            },
        },
        "handler": lambda location="": tasks.get_weather(location),
    },
    "research": {
        "description": (
            "Scan MULTIPLE current websites and get their text back together, so "
            "you can synthesize one well-rounded answer and cite sources. Prefer "
            "this over web_search for recommendations, comparisons, 'best/top X', "
            "reviews, or any question that benefits from more than one source. "
            "When you answer from it, tell the user it's based on current websites."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to research."},
            },
            "required": ["query"],
        },
        "handler": lambda query="": tasks.research(query),
    },
    "fetch_url": {
        "description": ("Fetch a specific web page and return its readable text, so "
                        "you can answer from the actual page content."),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "The page URL to fetch."},
            },
            "required": ["url"],
        },
        "handler": lambda url: tasks.fetch_url(url),
    },
    "open_browser": {
        "description": ("Open the user's web browser to a Google search or the "
                        "homepage. Use only when the user wants to SEE something in "
                        "their browser — for facts you need yourself, use web_search."),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string",
                          "description": "What to search for. Empty just opens the browser."},
            },
        },
        "handler": lambda query="": tasks.open_browser(query),
    },
    "create_note": {
        "description": (
            "CREATE and save a real note or list (grocery list, to-do list, notes) "
            "as a file on the user's Desktop and open it. Use this whenever the "
            "user asks you to build/make/write a list or note — actually create it "
            "with the items filled in; do NOT search the web or suggest apps."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string",
                          "description": "The list/note title, e.g. 'Grocery List'."},
                "content": {"type": "string",
                            "description": "The body — e.g. the items, one per line."},
            },
            "required": ["title", "content"],
        },
        "handler": lambda title="", content="": tasks.create_note(title, content),
    },
    "add_reminders": {
        "description": (
            "Add item(s) to the macOS Reminders app (creating the named list if "
            "needed) so they sync to the user's iPhone. Great for a grocery or "
            "to-do list the user wants on their phone. Items can be comma- or "
            "newline-separated."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "items": {"type": "string",
                          "description": "Items to add, comma- or newline-separated."},
                "list_name": {"type": "string",
                              "description": "Which Reminders list, e.g. 'Groceries'. "
                                             "Defaults to 'Reminders'."},
            },
            "required": ["items"],
        },
        "handler": lambda items="", list_name="Reminders": tasks.add_reminders(items, list_name),
    },
    "play_music": {
        "description": (
            "Play music in the Mac's Music app (same Apple Music library as the "
            "user's iPhone). Use this for any 'play music / play my music / play "
            "<playlist or artist>' request — do NOT hand-write AppleScript for it. "
            "Empty query shuffles the whole library."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string",
                          "description": "Optional playlist, artist, or song. "
                                         "Empty = shuffle the whole library."},
            },
        },
        "handler": lambda query="": tasks.play_music(query),
    },
    "run_applescript": {
        "description": (
            "Run an AppleScript to control ANY Mac app or system function — send "
            "an iMessage, create a calendar event, play music, adjust volume, "
            "control Finder/Notes/Mail, click UI elements via System Events, etc. "
            "Use this (or run_command) to accomplish ANY request that the other "
            "tools don't directly cover. Provide a complete AppleScript."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "script": {"type": "string",
                           "description": "The complete AppleScript to execute."},
            },
            "required": ["script"],
        },
        "handler": lambda script: tasks.run_applescript(script),
    },
    "open_app": {
        "description": "Open a desktop application by name (e.g. Safari, Notes, Calculator).",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "The application name."},
            },
            "required": ["name"],
        },
        "handler": lambda name: tasks.open_app(name),
    },
    "run_command": {
        # The brain's direct hands on the machine. Registered as a normal tool so
        # it works identically on the local mic path AND over the remote /ask
        # endpoint — an approved remote user gets real machine control, not just a
        # chat reply. Per the locked single-user-machine decision this auto-runs
        # with no confirmation; the remote token + Tailscale boundary is the guard.
        "description": (
            "Run a shell command on the user's computer and return its output. Use "
            "for machine control the other tools don't cover (files, system state, "
            "launching CLI tools). The command runs immediately on macOS/Windows."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string",
                            "description": "The exact shell command line to execute."},
            },
            "required": ["command"],
        },
        "handler": lambda command: tasks.run_command(command),
    },
    "remember_fact": {
        "description": ("Save something the user wants remembered for later. "
                        "Optionally give a short key (e.g. 'favorite color') so it "
                        "can be recalled by that key."),
        "parameters": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "The fact / value to store."},
                "key": {"type": "string",
                        "description": "Optional short label for the fact."},
            },
            "required": ["content"],
        },
        "handler": _remember_fact,
    },
    "recall_fact": {
        "description": "Recall a previously saved fact by its key (e.g. 'favorite color').",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "The label of the fact to recall."},
            },
            "required": ["key"],
        },
        "handler": _recall_fact,
    },
    "list_facts": {
        "description": "List everything the user has asked to be remembered.",
        "parameters": {"type": "object", "properties": {}},
        "handler": _list_facts,
    },
    "search_memory": {
        "description": ("Search saved facts and past conversation for a word or topic "
                        "and return matching snippets."),
        "parameters": {
            "type": "object",
            "properties": {
                "term": {"type": "string", "description": "The word or topic to look for."},
            },
            "required": ["term"],
        },
        "handler": _search_memory,
    },
}


def tool_names() -> list[str]:
    return list(_REGISTRY.keys())


def tool_specs() -> list[dict]:
    """The OpenAI-format `tools` array for native function-calling."""
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": entry["description"],
                "parameters": entry["parameters"],
            },
        }
        for name, entry in _REGISTRY.items()
    ]


def prompt_tools_doc() -> str:
    """A compact, LLM-readable tool listing for the prompted-JSON fallback.

    Models without native tool support get this in a system message telling them
    to emit a single JSON action object when they want to act.
    """
    lines = []
    for name, entry in _REGISTRY.items():
        props = entry["parameters"].get("properties", {})
        required = set(entry["parameters"].get("required", []))
        params = []
        for pname in props:
            params.append(pname if pname in required else f"{pname}?")
        sig = f"{name}({', '.join(params)})"
        lines.append(f"- {sig}: {entry['description']}")
    return "\n".join(lines)


def run_tool(name: str, args: dict | None = None) -> str:
    """Execute a tool by name with a dict of arguments. Never raises.

    Returns a spoken-style result string. Unknown tools, bad arg types, and
    handler exceptions are all turned into a graceful message so the tool-call
    loop can feed a result back to the model instead of crashing.
    """
    args = args or {}
    entry = _REGISTRY.get(name)
    if entry is None:
        log(f"tools.run_tool: unknown tool {name!r}")
        return f"I don't have a tool called {name}."
    if not isinstance(args, dict):
        return f"The arguments for {name} were not understood."

    # Only pass through arguments the schema declares, so a chatty model that
    # invents extra keys can't blow up the handler call.
    allowed = set(entry["parameters"].get("properties", {}).keys())
    kwargs = {k: v for k, v in args.items() if k in allowed}
    try:
        result = entry["handler"](**kwargs)
        log(f"tools.run_tool: {name}({kwargs}) -> {str(result)[:80]!r}")
        return str(result)
    except TypeError as exc:
        # Usually a missing required argument the model forgot to supply.
        log(f"tools.run_tool: {name} bad args {kwargs}: {exc}")
        return f"I couldn't run {name} — the details were incomplete."
    except Exception as exc:  # noqa: BLE001 — tools must never crash the brain.
        log(f"tools.run_tool: {name} failed: {exc}")
        return f"Something went wrong while running {name}."


def parse_args(raw) -> dict:
    """Coerce a tool-call `arguments` value into a dict.

    Native tool_calls carry `arguments` as a JSON *string* (per the OpenAI/Ollama
    shape); a non-tool-tuned model may emit malformed JSON. Return {} on failure
    so the caller degrades gracefully rather than raising.
    """
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (json.JSONDecodeError, TypeError):
        log(f"tools.parse_args: could not parse arguments {raw!r}")
        return {}
