"""P3 personality verification.

Exercises the editable-persona feature end to end without touching the user's
real settings file or any external service (LLM/network/audio are never called):

  1. store: persona defaults getter/saver round-trip + only-known-keys guard.
  2. brain._build_messages: persona is prepended to the LLM system prompt, the
     {name} token substitution works, and disabling persona restores the built-in
     fallback -- while the memory (known-facts) and history blocks stay intact.
  3. settings_dialog: the Personality widgets load from the store and the
     Reset-to-default slot restores the shared constants (headless Qt).

Run: /Users/armand/projects/ai-assit/project_1/.venv/bin/python tests/test_p3_personality.py
"""

import os
import sys
import tempfile

# Ensure project root on path and headless Qt before any UI import.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import assistant.store as store
from assistant import brain as brain_mod
from assistant.brain import Brain

failures = []


def check(cond, label):
    print(("PASS" if cond else "FAIL"), "-", label)
    if not cond:
        failures.append(label)


# --- redirect the settings file to a throwaway temp path (do not clobber real) ---
_tmp = tempfile.NamedTemporaryFile(prefix="p3_settings_", suffix=".json", delete=False)
_tmp.close()
os.unlink(_tmp.name)  # start with no file so defaults are exercised
store._SETTINGS_PATH = _tmp.name

# --- 1. store: defaults + round-trip + guarded save ---
d = store.get_persona_settings()
check(set(d.keys()) == set(store.PERSONA_DEFAULTS.keys()),
      "get_persona_settings returns exactly the PERSONA_DEFAULTS keys")
check(d["persona_prompt"] == store.DEFAULT_PERSONA_PROMPT,
      "default persona_prompt is DEFAULT_PERSONA_PROMPT")
check(d["persona_descriptor"] == store.DEFAULT_PERSONA_DESCRIPTOR,
      "default persona_descriptor is DEFAULT_PERSONA_DESCRIPTOR")
check(d["persona_enabled"] is True, "persona defaults to enabled")

store.save_persona_settings({
    "persona_prompt": "Be terse.",
    "persona_descriptor": "terse",
    "persona_enabled": False,
    "bogus_key": "should not persist",  # must be ignored by the known-keys guard
})
d2 = store.get_persona_settings()
check(d2["persona_prompt"] == "Be terse.", "saved persona_prompt round-trips")
check(d2["persona_enabled"] is False, "saved persona_enabled round-trips")

import json
with open(store._SETTINGS_PATH, "r", encoding="utf-8") as f:
    raw = json.load(f)
check("bogus_key" not in raw, "unknown keys are not written to the settings file")

# --- 2. brain._build_messages ---
# Isolate from the real DB: fake facts + history so we can assert the blocks
# survive alongside the persona system message. (No LLM/network is invoked;
# _build_messages only assembles the message list.)
brain_mod.db.all_facts = lambda: [("name", "Armand")]
brain_mod.db.recent_turns = lambda n: [("user", "hello there", 0)]

b = Brain(name="Nova")

# 2a. persona enabled, name-agnostic text -> "You are <name>. " prefix
store.save_persona_settings({"persona_enabled": True,
                             "persona_prompt": "Be a warm companion.",
                             "persona_descriptor": "warm"})
msgs = b._build_messages("what time is it")
sys_msg = msgs[0]["content"]
check(msgs[0]["role"] == "system", "first message is the system role")
check(sys_msg.startswith("You are Nova. "),
      "persona system prompt is prefixed with 'You are <name>. '")
check("Be a warm companion." in sys_msg, "custom persona text is present in system prompt")

# memory + history blocks must still be assembled after the system persona
check(any(m["role"] == "system" and "Known facts about the user:" in m["content"]
          for m in msgs), "known-facts memory block is preserved")
check(any(m["role"] == "user" and m["content"] == "hello there" for m in msgs),
      "recent-history turn is preserved")

# 2b. {name} token -> substituted, not double-prefixed
store.save_persona_settings({"persona_enabled": True,
                             "persona_prompt": "Hi, I'm {name}, your buddy."})
sys_msg = b._build_messages("hey")[0]["content"]
check(sys_msg == "Hi, I'm Nova, your buddy.",
      "{name} token is substituted and NOT double-prefixed")

# 2c. malformed brace in persona text -> falls back to prefix, no crash
store.save_persona_settings({"persona_enabled": True,
                             "persona_prompt": "Weird {unknown} token here."})
sys_msg = b._build_messages("hey")[0]["content"]
check(sys_msg.startswith("You are Nova. ") and "Weird {unknown} token here." in sys_msg,
      "unknown {token} does not crash and falls back to name prefix")

# 2d. persona disabled -> built-in fallback system prompt
store.save_persona_settings({"persona_enabled": False,
                             "persona_prompt": "ignored while disabled"})
sys_msg = b._build_messages("hey")[0]["content"]
check(sys_msg.startswith("You are Nova, a helpful voice assistant"),
      "disabling persona restores the built-in fallback system prompt")
check("ignored while disabled" not in sys_msg,
      "disabled persona text is not injected")

# --- 3. offline keyword path is untouched by persona ---
# The keyword brain replies are canned; persona only touches the LLM system msg.
reply = b._keyword_respond("what is the time")
check(isinstance(reply, str) and reply, "keyword path still returns a reply (offline path intact)")

# --- 4. settings_dialog Reset-to-default slot (headless Qt) ---
try:
    from PySide6.QtWidgets import QApplication
    from ui.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])
    # Seed a custom, disabled persona so Reset has something to revert.
    store.save_persona_settings({"persona_enabled": False,
                                 "persona_prompt": "custom edited text",
                                 "persona_descriptor": "custom"})
    dlg = SettingsDialog()
    check(dlg.persona_prompt.toPlainText() == "custom edited text",
          "dialog loads the stored persona_prompt")
    check(dlg.persona_enabled.isChecked() is False,
          "dialog loads the stored persona_enabled state")
    dlg._reset_persona()
    check(dlg.persona_prompt.toPlainText() == store.DEFAULT_PERSONA_PROMPT,
          "_reset_persona restores DEFAULT_PERSONA_PROMPT")
    check(dlg.persona_descriptor.text() == store.DEFAULT_PERSONA_DESCRIPTOR,
          "_reset_persona restores DEFAULT_PERSONA_DESCRIPTOR")
    check(dlg.persona_enabled.isChecked() is True,
          "_reset_persona re-enables the persona")
except Exception as e:  # pragma: no cover - surface as a real failure
    import traceback
    traceback.print_exc()
    failures.append(f"settings_dialog persona test raised: {e!r}")

# --- cleanup temp settings file ---
try:
    os.unlink(store._SETTINGS_PATH)
except OSError:
    pass

print()
if failures:
    print(f"RESULT: FAILED ({len(failures)} check(s))")
    for f in failures:
        print("  -", f)
    sys.exit(1)
print("RESULT: ALL CHECKS PASSED")
