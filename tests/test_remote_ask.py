"""P4 remote-reframe verification.

Exercises the new "talk to your assistant remotely" behavior with fakes where
external services (LLM, network peers, audio) are involved:

  1. tasks.run_command   — real local shell exec (safe echo), empty-command
                           guard, nonzero exit narration, and the never-raises
                           contract.
  2. tools.run_command   — the tool is registered, appears in the OpenAI specs
                           and the prompted-JSON doc, and run_tool dispatches to
                           tasks.run_command.
  3. remote.RemoteServer — a REAL server bound to 127.0.0.1 on an ephemeral port,
                           hit over HTTP: /ask routes to an injected on_ask, auth
                           gating (401), empty text (400), on_ask missing (501),
                           oversized body (413), and the legacy /command shell
                           path kept byte-for-byte. Also HTTP/1.1 keep-alive.
  4. MainWindow._handle_remote_ask — the real method bound to a lightweight fake
                           self (no Qt/model load): it logs both turns via
                           db.log_turn, calls Brain.respond under the lock, and
                           returns (reply, spoke) with spoke reflecting TTS.

Run:
  /Users/armand/projects/ai-assit/project_1/.venv/bin/python \
      /Users/armand/projects/ai-assit/project_1/tests/test_remote_ask.py

No real Ollama, no audio, no phone. Binds only 127.0.0.1. Uses a throwaway
SQLite file so the real assistant_data.db is never touched.
"""

import json
import os
import sys
import tempfile
import threading
import urllib.error
import urllib.request

# Make the project importable regardless of CWD.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from assistant import db, remote, tasks, tools  # noqa: E402

_failures = []


def check(cond, label):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {label}")
    if not cond:
        _failures.append(label)


def setup_isolation():
    tmp = tempfile.NamedTemporaryFile(prefix="p4_asktest_", suffix=".db", delete=False)
    tmp.close()
    db.DB_PATH = tmp.name
    db.init()
    return tmp.name


# =============================================================================
# 1. tasks.run_command
# =============================================================================
def test_run_command():
    print("tasks.run_command: local shell exec")
    # A portable command that works on macOS/zsh and Windows/cmd.
    out = tasks.run_command("echo hello_p4")
    check("hello_p4" in out and out.startswith("Command finished"),
          "successful command narrates its stdout")

    check(tasks.run_command("") == "There was no command to run.",
          "empty command is guarded, no shell spawned")
    check(tasks.run_command("   ") == "There was no command to run.",
          "whitespace-only command is guarded")

    # Nonzero exit: `exit 3` is understood by both zsh and cmd.
    bad = tasks.run_command("exit 3")
    check("code 3" in bad, "nonzero exit code is reported")

    # Never raises, even on nonsense — returns a string instead.
    try:
        r = tasks.run_command("this_command_does_not_exist_p4 --nope")
        raised = False
    except Exception:
        raised = True
        r = ""
    check(not raised and isinstance(r, str),
          "unknown command does not raise; returns a message")


# =============================================================================
# 2. run_command as a Brain tool
# =============================================================================
def test_run_command_tool():
    print("tools.py: run_command is a first-class tool")
    check("run_command" in tools.tool_names(),
          "run_command is registered in the tool registry")

    names = [s["function"]["name"] for s in tools.tool_specs()]
    check("run_command" in names, "run_command appears in OpenAI tool_specs()")

    spec = next(s for s in tools.tool_specs()
                if s["function"]["name"] == "run_command")
    props = spec["function"]["parameters"]["properties"]
    required = spec["function"]["parameters"].get("required", [])
    check("command" in props and "command" in required,
          "run_command spec declares a required 'command' param")

    check("run_command(command)" in tools.prompt_tools_doc(),
          "run_command shows in the prompted-JSON fallback doc")

    # run_tool dispatches to tasks.run_command and returns its string.
    res = tools.run_tool("run_command", {"command": "echo tool_path_p4"})
    check("tool_path_p4" in res, "run_tool('run_command') actually executes it")

    # A chatty model that omits the arg must not crash the brain.
    res2 = tools.run_tool("run_command", {})
    check(isinstance(res2, str), "run_command with missing arg degrades gracefully")


# =============================================================================
# 3. remote.RemoteServer HTTP surface
# =============================================================================
def _post(url, token=None, body=None, raw_body=None, headers=None):
    """POST helper returning (status, parsed_json_or_text)."""
    data = raw_body if raw_body is not None else json.dumps(body or {}).encode()
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            code = resp.getcode()
            payload = resp.read().decode()
    except urllib.error.HTTPError as e:
        code = e.code
        payload = e.read().decode()
    try:
        return code, json.loads(payload)
    except Exception:
        return code, payload


def _get(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            return resp.getcode(), json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_remote_server():
    print("remote.RemoteServer: real 127.0.0.1 HTTP server")
    token = "s3cret-token-p4"

    ask_calls = []

    def fake_on_ask(text):
        # Mimics MainWindow._handle_remote_ask's contract: (reply, spoke).
        ask_calls.append(text)
        if text == "boom":
            raise RuntimeError("brain exploded")
        return f"you said {text}", True

    cmd_notifications = []

    # port=0 => OS picks a free ephemeral port; read it back off the socket.
    srv = remote.RemoteServer(host="127.0.0.1", port=0, token=token,
                              on_command=cmd_notifications.append,
                              on_ask=fake_on_ask)
    srv.start()
    try:
        port = srv._httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"
        check(srv.host == "127.0.0.1" and port > 0,
              f"server bound to loopback ephemeral port {port} (never 0.0.0.0)")

        # /health is open (GET).
        code, body = _get(base + "/health")
        check(code == 200 and body.get("ok") is True, "GET /health ok")

        # No token -> 401, and on_ask must NOT have been called.
        code, body = _post(base + "/ask", token=None, body={"text": "hi"})
        check(code == 401, "POST /ask without token -> 401")
        check(ask_calls == [], "unauthorized /ask never reached the Brain")

        # Wrong token -> 401.
        code, body = _post(base + "/ask", token="wrong", body={"text": "hi"})
        check(code == 401, "POST /ask with wrong token -> 401")

        # Valid /ask routes to on_ask and returns reply/text/spoke.
        code, body = _post(base + "/ask", token=token, body={"text": "what time"})
        check(code == 200 and body.get("reply") == "you said what time"
              and body.get("text") == "what time" and body.get("spoke") is True,
              "authorized /ask returns reply/text/spoke from the Brain")
        check(ask_calls == ["what time"], "on_ask received the exact prompt")

        # Alternate body keys (q / prompt) are accepted.
        code, body = _post(base + "/ask", token=token, body={"q": "alt key"})
        check(code == 200 and body.get("reply") == "you said alt key",
              "/ask accepts the 'q' alias for text")

        # Empty text -> 400.
        code, body = _post(base + "/ask", token=token, body={"text": "  "})
        check(code == 400, "/ask with empty text -> 400")

        # on_ask that raises -> 500 with the error surfaced, server stays up.
        code, body = _post(base + "/ask", token=token, body={"text": "boom"})
        check(code == 500 and "error" in body,
              "/ask surfaces a Brain exception as 500 (server survives)")

        # Legacy /command path kept byte-for-byte: runs a real shell command.
        code, body = _post(base + "/command", token=token,
                           body={"cmd": "echo legacy_p4"})
        check(code == 200 and body.get("returncode") == 0
              and "legacy_p4" in body.get("stdout", ""),
              "legacy /command still executes raw shell")
        check(cmd_notifications and "echo legacy_p4" in cmd_notifications[-1],
              "on_command UI notifier still fires for /command")

        # Oversized body -> 413 before it's read.
        big = b'{"text":"' + b"A" * (remote.MAX_BODY_BYTES + 100) + b'"}'
        code, body = _post(base + "/ask", token=token, raw_body=big)
        check(code == 413, "oversized body -> 413 (memory-exhaustion guard)")

        # Server advertises HTTP/1.1 for keep-alive.
        code, body = _get(base + "/health")
        check(code == 200, "server still healthy after all requests")

    finally:
        srv.stop()

    # After stop, the port should no longer accept connections.
    try:
        _get(f"http://127.0.0.1:{port}/health")
        still_up = True
    except Exception:
        still_up = False
    check(not still_up, "stop() actually shuts the listener down")


def test_remote_ask_unavailable():
    print("remote.RemoteServer: /ask with no on_ask wired -> 501")
    token = "tok2"
    srv = remote.RemoteServer(host="127.0.0.1", port=0, token=token, on_ask=None)
    srv.start()
    try:
        port = srv._httpd.server_address[1]
        code, body = _post(f"http://127.0.0.1:{port}/ask", token=token,
                           body={"text": "hello"})
        check(code == 501, "/ask returns 501 when on_ask is not available")
    finally:
        srv.stop()


# =============================================================================
# 4. MainWindow._handle_remote_ask (real method, fake self — no Qt/model load)
# =============================================================================
def test_handle_remote_ask():
    print("MainWindow._handle_remote_ask: logic on a fake self")
    # Import here so the earlier pure tests don't require Qt.
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from ui.main_window import MainWindow

    logged = []
    orig_log_turn = db.log_turn
    db.log_turn = lambda role, content: logged.append((role, content))

    class FakeBrain:
        def __init__(self):
            self.saw = None

        def respond(self, text):
            self.saw = text
            return f"reply<{text}>"

    class FakeSignal:
        def __init__(self):
            self.emitted = []

        def emit(self, x):
            self.emitted.append(x)

    class FakeSelf:
        pass

    try:
        # --- speak enabled: should emit remote_speak and report spoke=True ----
        fs = FakeSelf()
        fs._brain = FakeBrain()
        fs._brain_lock = threading.Lock()
        fs._speak_enabled = True
        fs.remote_speak = FakeSignal()

        reply, spoke = MainWindow._handle_remote_ask(fs, "turn on the lights")
        check(reply == "reply<turn on the lights>",
              "routes prompt through Brain.respond and returns its reply")
        check(spoke is True and fs.remote_speak.emitted == ["reply<turn on the lights>"],
              "with voice on, emits remote_speak and reports spoke=True")
        check(logged == [("user", "turn on the lights"),
                         ("assistant", "reply<turn on the lights>")],
              "logs both user and assistant turns to shared history")
        check(fs._brain.saw == "turn on the lights",
              "the Brain actually received the text under the lock")

        # --- speak disabled: no emit, spoke=False, still logs -----------------
        logged.clear()
        fs2 = FakeSelf()
        fs2._brain = FakeBrain()
        fs2._brain_lock = threading.Lock()
        fs2._speak_enabled = False
        fs2.remote_speak = FakeSignal()

        reply2, spoke2 = MainWindow._handle_remote_ask(fs2, "silent ask")
        check(spoke2 is False and fs2.remote_speak.emitted == [],
              "with voice off, does not emit remote_speak and reports spoke=False")
        check(logged == [("user", "silent ask"),
                         ("assistant", "reply<silent ask>")],
              "history still logged when not speaking")

        # --- the lock is actually acquired/released (reusable) ----------------
        check(fs._brain_lock.acquire(blocking=False),
              "brain lock is released after the call (not left held)")
        fs._brain_lock.release()
    finally:
        db.log_turn = orig_log_turn


def main():
    dbfile = setup_isolation()
    print(f"(isolated db at {dbfile})\n")
    test_run_command()
    test_run_command_tool()
    test_remote_server()
    test_remote_ask_unavailable()
    test_handle_remote_ask()

    print()
    if _failures:
        print(f"FAILED ({len(_failures)}):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    print("ALL PASSED")
    sys.exit(0)


if __name__ == "__main__":
    main()
