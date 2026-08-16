"""Token-authenticated HTTP server for talking to the assistant remotely.

WHAT THIS IS
  This is the "talk to your assistant from your phone" channel. The primary
  endpoint is POST /ask: it takes natural language, routes it through the SAME
  Brain the local mic uses (injected as `on_ask`), and returns the reply. Because
  it's the real Brain, /ask can invoke tools — including the `run_command` tool —
  so an approved remote user gets genuine machine control, not just chat. The
  older POST /command (raw shell) is kept verbatim for backward-compat.

SECURITY MODEL (read before changing anything):
  - Every request MUST carry the secret token (Authorization: Bearer <token>,
    or an X-Token header). Missing/wrong token -> 401, nothing runs. This gate
    covers ALL POSTs (checked before routing), so /ask is token-gated too.
  - The server binds to the Tailscale IP (100.x.y.z) when available, else to
    127.0.0.1. It NEVER binds to 0.0.0.0, so the channel is reachable only from
    your own Tailscale devices, not the public internet / open LAN. We do NOT use
    `tailscale funnel`/`serve` — those can expose publicly; the raw tailnet IP is
    already an encrypted WireGuard tunnel and stays private.
  - Because /ask can reach the run_command tool, and /command runs an ARBITRARY
    shell command, the token is root-equivalent. The protection is the token +
    Tailscale boundary, not input sanitization. Treat the token like a root
    password. The auto-run (no-confirmation) behavior is the user's explicit,
    locked choice for their personal single-user machine.
  - Every /ask and /command is logged.

PERSISTENT / LOW-LATENCY CHANNEL
  The handler advertises HTTP/1.1 so connections are kept alive and reused across
  requests — a burst of /ask calls from the phone skips the per-request TCP + TLS
  (WireGuard) + auth setup, giving SSH-tunnel-like latency without hand-rolling
  websockets on stdlib. This is safe ONLY because every response sends a correct
  Content-Length (see _send); keep that invariant or keep-alive will hang clients.
  Tailscale itself keeps the NAT-traversed session warm, so the tailnet link is
  the persistent tunnel — no separate SSH tunnel is needed.
"""

import json
import secrets
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from assistant.log import log

# Reject request bodies larger than this before reading them, so a malicious or
# buggy client can't exhaust memory with an enormous Content-Length. 64 KB is far
# more than any /ask prompt or /command line needs.
MAX_BODY_BYTES = 64 * 1024

TAILSCALE_PATHS = [
    "tailscale",
    "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
    "/opt/homebrew/bin/tailscale",
]


def tailscale_ip():
    """Return this machine's Tailscale IPv4, or None if Tailscale isn't up."""
    for path in TAILSCALE_PATHS:
        try:
            out = subprocess.run([path, "ip", "-4"], capture_output=True,
                                 text=True, timeout=5)
            ip = out.stdout.strip().splitlines()[0].strip() if out.stdout.strip() else ""
            if ip:
                return ip
        except Exception:
            continue
    return None


def resolve_host(setting: str) -> str:
    """Resolve the configured host. 'auto' -> Tailscale IP, else 127.0.0.1."""
    if setting and setting != "auto":
        return setting
    return tailscale_ip() or "127.0.0.1"


class RemoteServer:
    def __init__(self, host, port, token, on_command=None, on_ask=None,
                 exec_timeout=120):
        self.host = host
        self.port = port
        self.token = token
        self.on_command = on_command   # optional UI notifier(cmd) — must be thread-safe
        # on_ask(text) -> (reply_text, spoke_bool). Injected by the UI so remote.py
        # stays free of app/Brain imports (matches the small-module house style).
        # Called synchronously on the request thread so the reply lands in the HTTP
        # response body; the UI guards it with a lock (see main_window).
        self.on_ask = on_ask
        self.exec_timeout = exec_timeout
        self._httpd = None
        self._thread = None

    def start(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            # HTTP/1.1 => keep-alive by default, so the phone reuses one warm
            # connection for a burst of /ask calls (see module docstring). Safe
            # only because _send always emits a correct Content-Length.
            protocol_version = "HTTP/1.1"

            def _auth_ok(self):
                header = self.headers.get("Authorization", "")
                token = (header[7:] if header.startswith("Bearer ")
                         else self.headers.get("X-Token", ""))
                return bool(token) and secrets.compare_digest(token, server.token)

            def _send(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/health":
                    return self._send(200, {"ok": True})
                self._send(404, {"error": "not found"})

            def do_POST(self):
                # Size guard FIRST: refuse an oversized body before reading it
                # (memory-exhaustion vector). We can't safely reuse a keep-alive
                # connection while leaving a huge body unread, so force-close it.
                length = int(self.headers.get("Content-Length", 0) or 0)
                if length > MAX_BODY_BYTES:
                    self.close_connection = True
                    return self._send(413, {"error": "request body too large"})
                # Read the body BEFORE auth so the keep-alive stream stays framed
                # even when we reject: an unread body would desync the next request
                # on the same connection. The read is bounded by the cap above.
                raw = self.rfile.read(length) if length else b""

                if not self._auth_ok():
                    log("remote: REJECTED request (bad/missing token)")
                    return self._send(401, {"error": "unauthorized"})
                try:
                    data = json.loads(raw or b"{}")
                except Exception:
                    data = {}

                # --- /ask: route natural language through the real Brain ---------
                # This is the recommended endpoint. The Brain may call tools (incl.
                # run_command), so this is full assistant access, token-gated above.
                if self.path == "/ask":
                    text = (data.get("text") or data.get("q")
                            or data.get("prompt") or "").strip()
                    if not text:
                        return self._send(400, {"error": "no text provided"})
                    if not server.on_ask:
                        return self._send(501, {"error": "ask not available"})
                    log(f"remote: ASK {text!r}")
                    try:
                        reply, spoke = server.on_ask(text)
                        return self._send(200, {"reply": reply, "text": text,
                                                "spoke": bool(spoke)})
                    except Exception as exc:
                        log(f"remote: ASK failed: {exc}")
                        return self._send(500, {"error": str(exc)})

                # --- /command, /shell: LEGACY raw shell (kept byte-for-byte) ------
                # Preserved for backward-compat with existing iPhone Shortcuts. New
                # setups should prefer /ask (which reaches run_command via the Brain).
                if self.path in ("/command", "/shell"):
                    cmd = (data.get("cmd") or data.get("command") or "").strip()
                    if not cmd:
                        return self._send(400, {"error": "no command provided"})
                    log(f"remote: EXEC {cmd!r}")
                    if server.on_command:
                        try:
                            server.on_command(cmd)
                        except Exception:
                            pass
                    try:
                        proc = subprocess.run(cmd, shell=True, capture_output=True,
                                              text=True, timeout=server.exec_timeout)
                        return self._send(200, {
                            "returncode": proc.returncode,
                            "stdout": proc.stdout,
                            "stderr": proc.stderr,
                        })
                    except subprocess.TimeoutExpired:
                        return self._send(504, {"error": "command timed out"})
                    except Exception as exc:
                        return self._send(500, {"error": str(exc)})

                self._send(404, {"error": "not found"})

            def log_message(self, *args):
                pass  # silence default stderr access logging; we log our own

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        log(f"remote: listening on http://{self.host}:{self.port} (token required)")

    def stop(self):
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
            log("remote: server stopped")
