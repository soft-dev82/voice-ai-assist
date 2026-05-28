"""Token-authenticated HTTP server for remote command execution.

SECURITY MODEL (read before changing anything):
  - Every request MUST carry the secret token (Authorization: Bearer <token>,
    or an X-Token header). Missing/wrong token -> 401, nothing runs.
  - The server binds to the Tailscale IP (100.x.y.z) when available, else to
    127.0.0.1. It NEVER binds to 0.0.0.0, so the command channel is reachable
    only from your own Tailscale devices, not the public internet / open LAN.
  - POST /command runs an ARBITRARY shell command (the user explicitly chose
    this). The protection is the token + Tailscale boundary, not input
    sanitization. Treat the token like a root password.
  - Every command is logged.
"""

import json
import secrets
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from assistant.log import log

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
    def __init__(self, host, port, token, on_command=None, exec_timeout=120):
        self.host = host
        self.port = port
        self.token = token
        self.on_command = on_command   # optional UI notifier(cmd) — must be thread-safe
        self.exec_timeout = exec_timeout
        self._httpd = None
        self._thread = None

    def start(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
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
                if not self._auth_ok():
                    log("remote: REJECTED request (bad/missing token)")
                    return self._send(401, {"error": "unauthorized"})
                length = int(self.headers.get("Content-Length", 0) or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    data = json.loads(raw or b"{}")
                except Exception:
                    data = {}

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
