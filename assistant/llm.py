"""Unified LLM client using the OpenAI-compatible chat-completions format.

The same request shape works for Ollama (http://localhost:11434/v1) and for any
cloud provider that exposes an OpenAI-compatible endpoint — only base_url,
api_key, and model differ. That's what makes the brain provider-agnostic.
"""

import re

import requests

from assistant.log import log


def chat(messages, base_url: str, api_key: str | None, model: str,
         timeout: int = 60, tools: list | None = None,
         tool_choice: str = "auto") -> str | dict:
    """Send chat `messages` and return the assistant's reply.

    Without `tools` (the original behavior) this returns the reply *text* — the
    keyword-safe flow and any other caller relying on chat()->str keep working.

    With `tools` supplied it returns the full assistant *message dict* instead,
    so the caller can inspect `tool_calls`. Keep `stream=False` whenever tools
    are present — Ollama's streaming + tool_calls path is unreliable.

    Raises on network/HTTP errors so the caller can fall back.
    """
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {"model": model, "messages": messages, "stream": False}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice

    log(f"llm.chat: POST {url} (model={model}, tools={len(tools) if tools else 0})")
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    message = data["choices"][0]["message"]
    if tools:
        return message
    text = (message.get("content") or "").strip()
    log(f"llm.chat: got {len(text)} chars")
    return text


# --- native tool-call helpers -------------------------------------------------
def is_tools_unsupported_error(exc: Exception) -> bool:
    """True if an HTTP error means "this model can't do native tools".

    Ollama returns HTTP 400 with a body like
    {"error":"registry.ollama.ai/library/<model> does not support tools"} for
    non-tool models (confirmed via Ollama issues #14795, #12344). We treat any
    4xx that mentions "tool(s)" as the signal to fall back to prompted-JSON,
    rather than dropping straight to the keyword brain.
    """
    resp = getattr(exc, "response", None)
    if resp is None:
        return False
    if resp.status_code not in (400, 404, 422):
        return False
    body = (getattr(resp, "text", "") or "").lower()
    return "does not support tools" in body or "tool" in body


def message_tool_calls(message: dict) -> list:
    """Return a normalized list of tool_calls from an assistant message.

    Ollama's OpenAI-compat layer sometimes omits or reuses the `id`; we
    synthesize a stable `call_<index>` when missing so the follow-up tool-role
    message's `tool_call_id` matches. Parallel calls (multiple entries) are
    preserved as-is.
    """
    calls = message.get("tool_calls") or []
    out = []
    for i, call in enumerate(calls):
        call = dict(call)
        if not call.get("id"):
            call["id"] = f"call_{i}"
        out.append(call)
    return out


# --- prompted-JSON fallback parsing -------------------------------------------
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_prompted_action(text: str) -> dict | None:
    """Parse a prompted-JSON action reply, or None if it's plain prose.

    Models love to wrap JSON in ```json fences or add stray prose; we strip
    fences, try to load the whole thing, and if that fails extract the first
    balanced {...} substring. A valid action is a dict with a string "action"
    and (optionally) a dict "args". Anything else -> None (treat as prose), so
    the app never crashes and never goes mute.
    """
    import json

    if not text:
        return None
    stripped = _FENCE_RE.sub("", text.strip())

    candidates = [stripped]
    # Fallback: first balanced-looking {...} block anywhere in the reply.
    brace = re.search(r"\{.*\}", stripped, re.DOTALL)
    if brace:
        candidates.append(brace.group(0))

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get("action"), str):
            args = obj.get("args")
            return {"action": obj["action"],
                    "args": args if isinstance(args, dict) else {}}
    return None


def _loads_lenient(cand: str):
    """Parse a JSON-ish object dict, tolerating the malformed forms small models
    emit: unquoted keys ({query: "x"}) and Python-style single quotes. Returns a
    dict or None."""
    import ast
    import json

    def _quote_bare_keys(s: str) -> str:
        # {key:  or  ,key:  ->  {"key":  /  ,"key":  (only BARE keys — quoted
        # keys start with " and won't match). Fixes {query:"x"} style output.
        return re.sub(r'([{,]\s*)([A-Za-z_]\w*)(\s*:)', r'\1"\2"\3', s)

    for loader in (json.loads,
                   lambda s: json.loads(_quote_bare_keys(s)),
                   ast.literal_eval):
        try:
            obj = loader(cand)
        except Exception:  # noqa: BLE001 — try the next strategy.
            continue
        if isinstance(obj, dict):
            return obj
    return None


def salvage_tool_call(text: str):
    """Recover a tool call a model dumped into its CONTENT instead of the
    structured `tool_calls` field — a common small-model quirk (seen with
    llama3.1 on complex arguments). Returns (name, args_dict) or None.

    Tolerates the several shapes AND malformed JSON models emit:
      {"name": N, "parameters": {...}}   {"name": N, "arguments": {...}}
      {"function": {"name": N, "arguments": {...}}}
      {"action": N, "args": {...}}
      plus unquoted keys ({query:"x"}) and single-quoted / Python-style dicts.
    Args given as a JSON string are decoded; anything unparseable yields {}.
    """
    import json

    if not text:
        return None
    stripped = _FENCE_RE.sub("", text.strip())
    candidates = [stripped]
    brace = re.search(r"\{.*\}", stripped, re.DOTALL)  # greedy: whole object
    if brace:
        candidates.append(brace.group(0))

    for cand in candidates:
        obj = _loads_lenient(cand)
        if not isinstance(obj, dict):
            continue
        fn = obj.get("function")
        if isinstance(fn, dict):  # unwrap OpenAI-style {"function": {...}}
            obj = fn
        name = obj.get("name") or obj.get("action") or obj.get("tool")
        if not isinstance(name, str) or not name:
            continue
        args = None
        for key in ("arguments", "parameters", "args", "input"):
            if key in obj:
                args = obj[key]
                break
        if isinstance(args, str):
            args = _loads_lenient(args) or {}
        if not isinstance(args, dict):
            args = {}
        return name, args
    return None


def ollama_available(base_url: str) -> bool:
    """True if an Ollama server is reachable at base_url."""
    root = base_url.split("/v1")[0].rstrip("/")
    try:
        return requests.get(root + "/api/tags", timeout=2).ok
    except Exception:
        return False


def endpoint_reachable(base_url: str) -> bool:
    """Best-effort check that a cloud endpoint host is reachable."""
    try:
        # A HEAD/GET to the base often returns 404/401 — that still means online.
        requests.get(base_url.rstrip("/"), timeout=4)
        return True
    except Exception:
        return False


# --- native-tool capability cache ---------------------------------------------
# Probe native tool support once per (base_url, model) then reuse the decision,
# so we don't eat a wasted 400 round-trip on every utterance. The brain flips an
# entry to False when it sees the "does not support tools" degradation signal.
_tool_support_cache: dict[tuple, bool] = {}


def get_cached_tool_support(base_url: str, model: str):
    return _tool_support_cache.get((base_url, model))


def set_cached_tool_support(base_url: str, model: str, supported: bool):
    _tool_support_cache[(base_url, model)] = supported
