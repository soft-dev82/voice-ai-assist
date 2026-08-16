"""P1 tool-calling verification.

Exercises the three tool-calling paths end-to-end with fakes where external
services (LLM HTTP, browser/app launching) are involved:

  1. tools.py         — registry specs, run_tool safety, arg parsing.
  2. llm.py           — prompted-JSON parsing, tools-unsupported detection,
                        tool_call id synthesis, capability cache.
  3. brain.py         — native function-calling loop, native->prompted-JSON
                        fallback, prompted-JSON loop, and the guarantee that a
                        hard provider failure degrades to the keyword brain
                        (offline path stays intact).

Run:
  /Users/armand/projects/ai-assit/project_1/.venv/bin/python \
      /Users/armand/projects/ai-assit/project_1/tests/test_tool_calling.py

No network, no real Ollama, no windows/apps opened. Uses a throwaway SQLite
file so the real assistant_data.db is never touched.
"""

import os
import sys
import tempfile

# Make the project importable regardless of CWD.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests  # noqa: E402

from assistant import brain, db, llm, tasks, tools  # noqa: E402


_failures = []


def check(cond, label):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {label}")
    if not cond:
        _failures.append(label)


# --- isolate persistence: point db at a temp file and neuter side-effects -----
def setup_isolation():
    tmp = tempfile.NamedTemporaryFile(prefix="p1_tooltest_", suffix=".db", delete=False)
    tmp.close()
    db.DB_PATH = tmp.name
    db.init()

    # Never actually launch a browser or an app during tests.
    tasks.open_browser = lambda query="": (f"Searching the web for {query}."
                                            if query else "Opening your browser.")
    tasks.open_app = lambda name: f"Opening {name}."
    return tmp.name


# =============================================================================
# tools.py
# =============================================================================
def test_tools_registry():
    print("tools.py: registry + specs")
    specs = tools.tool_specs()
    check(isinstance(specs, list) and len(specs) == len(tools.tool_names()),
          "tool_specs() returns one entry per registered tool")
    first = specs[0]
    check(first.get("type") == "function" and "name" in first["function"]
          and "parameters" in first["function"],
          "each spec is OpenAI function-calling shaped")
    doc = tools.prompt_tools_doc()
    check("remember_fact" in doc and "web_search" in doc,
          "prompt_tools_doc() lists tools for the JSON fallback")


def test_run_tool_memory_roundtrip():
    print("tools.py: run_tool memory round-trip (real db)")
    out = tools.run_tool("remember_fact", {"content": "blue", "key": "favorite color"})
    check("favorite color" in out and "blue" in out, "remember_fact confirms")
    check(db.get_fact("favorite color") == "blue", "fact persisted to db")
    recalled = tools.run_tool("recall_fact", {"key": "favorite color"})
    check("blue" in recalled, "recall_fact returns the stored value")
    listed = tools.run_tool("list_facts", {})
    check("blue" in listed, "list_facts includes the stored fact")


def test_run_tool_safety():
    print("tools.py: run_tool never raises")
    check("don't have a tool" in tools.run_tool("nope", {}).lower(),
          "unknown tool -> graceful message")
    # open_app requires `name`; omitting it must not raise.
    missing = tools.run_tool("open_app", {})
    check("couldn't run" in missing.lower() or "incomplete" in missing.lower(),
          "missing required arg -> graceful message")
    # Extra/unknown keys are filtered, not forwarded to the handler.
    ok = tools.run_tool("get_time", {"bogus": 1})
    check(isinstance(ok, str) and ok, "unexpected extra args are ignored")
    check(isinstance(tools.run_tool("get_time", "not-a-dict"), str),
          "non-dict args -> graceful message")


def test_parse_args():
    print("tools.py: parse_args coercion")
    check(tools.parse_args('{"a": 1}') == {"a": 1}, "JSON string -> dict")
    check(tools.parse_args({"a": 1}) == {"a": 1}, "dict passthrough")
    check(tools.parse_args("") == {}, "empty -> {}")
    check(tools.parse_args("{bad json") == {}, "malformed JSON -> {}")
    check(tools.parse_args("[1,2]") == {}, "non-object JSON -> {}")


# =============================================================================
# llm.py
# =============================================================================
def test_parse_prompted_action():
    print("llm.py: prompted-JSON action parsing")
    a = llm.parse_prompted_action('{"action": "get_time", "args": {}}')
    check(a == {"action": "get_time", "args": {}}, "bare JSON action")
    b = llm.parse_prompted_action('```json\n{"action": "web_search", '
                                  '"args": {"query": "cats"}}\n```')
    check(b == {"action": "web_search", "args": {"query": "cats"}},
          "fenced JSON action")
    c = llm.parse_prompted_action('Sure! {"action": "get_date"} here you go')
    check(c == {"action": "get_date", "args": {}},
          "action extracted from surrounding prose")
    check(llm.parse_prompted_action("Just a normal sentence.") is None,
          "plain prose -> None")
    check(llm.parse_prompted_action("") is None, "empty -> None")


def test_is_tools_unsupported():
    print("llm.py: tools-unsupported detection")

    class FakeResp:
        def __init__(self, code, text):
            self.status_code = code
            self.text = text

    def err(code, text):
        e = requests.HTTPError("boom")
        e.response = FakeResp(code, text)
        return e

    check(llm.is_tools_unsupported_error(
        err(400, "model X does not support tools")), "400 + message -> True")
    check(not llm.is_tools_unsupported_error(err(500, "internal error")),
          "500 -> False (not a capability signal)")
    check(not llm.is_tools_unsupported_error(requests.HTTPError("no response")),
          "no response attribute -> False")


def test_message_tool_calls():
    print("llm.py: tool_call id synthesis")
    msg = {"tool_calls": [{"function": {"name": "get_time"}},
                          {"id": "abc", "function": {"name": "get_date"}}]}
    calls = llm.message_tool_calls(msg)
    check(calls[0]["id"] == "call_0", "missing id synthesized")
    check(calls[1]["id"] == "abc", "existing id preserved")
    check(llm.message_tool_calls({}) == [], "no tool_calls -> []")


def test_capability_cache():
    print("llm.py: native-tool capability cache")
    llm.set_cached_tool_support("http://x/v1", "m", True)
    check(llm.get_cached_tool_support("http://x/v1", "m") is True, "cache stores True")
    llm.set_cached_tool_support("http://x/v1", "m", False)
    check(llm.get_cached_tool_support("http://x/v1", "m") is False, "cache updates")
    check(llm.get_cached_tool_support("http://x/v1", "other") is None,
          "unknown key -> None")


# =============================================================================
# brain.py — the three routed paths
# =============================================================================
PROVIDER = {"base_url": "http://fake/v1", "api_key": "k", "model": "fake-model"}


def _install_provider(monkeypatch_target):
    """Force Brain to use our fake provider without touching store/settings."""
    brain.Brain._select_provider = lambda self: dict(PROVIDER)


def test_native_tool_loop():
    print("brain.py: native function-calling loop")
    _install_provider(brain)
    llm._tool_support_cache.clear()

    calls_seen = {"tool_results": []}

    def fake_chat(messages, base_url=None, api_key=None, model=None,
                  timeout=60, tools=None, tool_choice="auto"):
        # First model turn: ask to call get_time. Second turn: final answer that
        # references the tool result we fed back.
        assert tools, "native loop must pass tools"
        has_tool_result = any(m.get("role") == "tool" for m in messages)
        if not has_tool_result:
            return {"role": "assistant", "content": None,
                    "tool_calls": [{"id": "c1",
                                    "function": {"name": "get_time", "arguments": "{}"}}]}
        # capture the tool result content for assertion
        calls_seen["tool_results"] = [m["content"] for m in messages
                                      if m.get("role") == "tool"]
        return {"role": "assistant",
                "content": "The tool ran and the time was reported."}

    orig = llm.chat
    llm.chat = fake_chat
    try:
        reply = brain.Brain(name="Tester").respond("what time is it?")
    finally:
        llm.chat = orig

    check("tool ran" in reply.lower(), "native loop returns final narrated answer")
    check(calls_seen["tool_results"] and "It's" in calls_seen["tool_results"][0],
          "real get_time tool result was fed back to the model")
    check(llm.get_cached_tool_support(PROVIDER["base_url"], PROVIDER["model"]) is True,
          "successful tool turn marks the model as tools-capable")


def test_native_to_prompted_fallback():
    print("brain.py: native -> prompted-JSON fallback on unsupported")
    _install_provider(brain)
    llm._tool_support_cache.clear()

    class FakeResp:
        status_code = 400
        text = "this model does not support tools"

    state = {"prompted_turns": 0}

    def fake_chat(messages, base_url=None, api_key=None, model=None,
                  timeout=60, tools=None, tool_choice="auto"):
        if tools:
            # Native attempt: reject with the capability signal.
            e = requests.HTTPError("no tools")
            e.response = FakeResp()
            raise e
        # Prompted-JSON path: first ask for an action, then answer in prose.
        state["prompted_turns"] += 1
        if state["prompted_turns"] == 1:
            return '{"action": "get_date", "args": {}}'
        return "Here is the date you asked for."

    orig = llm.chat
    llm.chat = fake_chat
    try:
        reply = brain.Brain().respond("what's the date?")
    finally:
        llm.chat = orig

    check("date" in reply.lower(), "prompted-JSON loop produced the final answer")
    check(state["prompted_turns"] >= 2, "prompted loop ran an action then narrated")
    check(llm.get_cached_tool_support(PROVIDER["base_url"], PROVIDER["model"]) is False,
          "model cached as NOT tools-capable after the signal")

    # Now the cache should route straight to prompted-JSON without a native try.
    state["prompted_turns"] = 0
    llm.chat = fake_chat
    try:
        reply2 = brain.Brain().respond("and again?")
    finally:
        llm.chat = orig
    check("date" in reply2.lower(), "cached model skips native and uses prompted-JSON")


def test_hard_failure_falls_back_to_keyword():
    print("brain.py: provider crash -> keyword brain (offline path intact)")
    _install_provider(brain)
    llm._tool_support_cache.clear()

    def boom(*a, **k):
        raise requests.ConnectionError("network down")

    orig = llm.chat
    llm.chat = boom
    try:
        reply = brain.Brain(name="Aria").respond("hello")
    finally:
        llm.chat = orig
    # Keyword brain handles greetings.
    check("Aria" in reply and "here" in reply.lower(),
          "keyword greeting served when the LLM provider fails")


def test_explicit_memory_still_works():
    print("brain.py: explicit 'remember' path unchanged (no LLM needed)")
    # No provider at all -> keyword/memory path only.
    brain.Brain._select_provider = lambda self: None
    b = brain.Brain()
    r = b.respond("remember my dog is Rex")
    check("remember" in r.lower() and "Rex" in r, "explicit remember confirms")
    # The keyword memory parser splits "my <key> is <value>"; value keeps its words.
    check(db.get_fact("dog") == "Rex", "keyed fact stored")
    recall = b.respond("what is my dog?")
    check("Rex" in recall, "recall via keyword brain works")


def main():
    dbfile = setup_isolation()
    print(f"(isolated db: {dbfile})\n")

    tests = [
        test_tools_registry,
        test_run_tool_memory_roundtrip,
        test_run_tool_safety,
        test_parse_args,
        test_parse_prompted_action,
        test_is_tools_unsupported,
        test_message_tool_calls,
        test_capability_cache,
        test_native_tool_loop,
        test_native_to_prompted_fallback,
        test_hard_failure_falls_back_to_keyword,
        test_explicit_memory_still_works,
    ]
    for t in tests:
        t()
        print()

    print("=" * 60)
    if _failures:
        print(f"RESULT: FAIL ({len(_failures)} check(s) failed)")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("RESULT: PASS (all checks green)")
    sys.exit(0)


if __name__ == "__main__":
    main()
