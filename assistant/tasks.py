"""Skill registry: small, concrete actions the assistant can perform.

Each skill is a function returning a spoken-style string. The brain matches the
user's request to a skill. This starts tiny and grows over time; in Phase 2 the
LLM brain can call these as tools.
"""

import datetime
import html
import platform
import re
import subprocess
import webbrowser

import requests

from assistant.log import log

# A realistic UA so search/fetch endpoints return normal HTML instead of a
# bot-blocked or stripped page.
_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
       "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36")
# How long any single network fetch may take. Kept short so a slow/unreachable
# service degrades to a clear "couldn't reach it" message instead of wedging the
# brain's tool-call loop (or a remote /ask thread).
WEB_TIMEOUT = 12


def _strip_html(s: str) -> str:
    """Drop tags and unescape entities to get plain readable text."""
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def _readable_text(html_body: str, limit: int) -> str:
    """Turn a raw HTML page into clipped, whitespace-collapsed readable text."""
    body = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", html_body)
    text = re.sub(r"\s+", " ", _strip_html(body)).strip()
    return text[:limit]


def _http_get_text(url: str, timeout: int = WEB_TIMEOUT) -> str:
    """GET a URL (adding https:// if missing) and return the response body text.
    Raises on network/HTTP error — callers decide how to degrade."""
    if not re.match(r"(?i)^https?://", url):
        url = "https://" + url
    resp = requests.get(url, headers={"User-Agent": _UA}, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def get_time() -> str:
    now = datetime.datetime.now()
    return f"It's {now.strftime('%-I:%M %p')}."


def get_date() -> str:
    now = datetime.datetime.now()
    return f"Today is {now.strftime('%A, %B %-d, %Y')}."


def open_browser(query: str = "") -> str:
    if query:
        webbrowser.open(f"https://www.google.com/search?q={query}")
        return f"Searching the web for {query}."
    webbrowser.open("https://www.google.com")
    return "Opening your browser."


def web_search(query: str = "", max_results: int = 4) -> str:
    """Search the web and RETURN real result snippets as text (not just a browser).

    This is the brain's factual grounding: it hits DuckDuckGo's Lite endpoint
    (no API key, no scraping-heavy deps) and folds the top hits into a short
    string the model can quote from. On any network/parse failure it returns a
    clear "couldn't reach the web" message so the model says so instead of
    inventing an answer. Never raises.
    """
    query = (query or "").strip()
    if not query:
        return "Tell me what to search for."
    log(f"tasks.web_search: {query!r}")
    try:
        resp = requests.post(
            "https://lite.duckduckgo.com/lite/",
            data={"q": query},
            headers={"User-Agent": _UA},
            timeout=WEB_TIMEOUT,
        )
        resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001 — tools must never crash the brain.
        log(f"tasks.web_search: FAILED {exc}")
        return f"I couldn't reach the web to look up {query}."

    body = resp.text
    titles = re.findall(r"class=['\"]result-link['\"][^>]*>(.*?)</a>", body, re.S)
    snippets = re.findall(r"class=['\"]result-snippet['\"][^>]*>(.*?)</td>", body, re.S)
    results = []
    for title, snip in zip(titles, snippets):
        title, snip = _strip_html(title), _strip_html(snip)
        if snip:
            results.append(f"{title} — {snip}" if title else snip)
        if len(results) >= max_results:
            break
    if not results:
        log("tasks.web_search: no results parsed")
        return f"I searched for '{query}' but didn't find a clear answer."
    return f"Web results for '{query}': " + " || ".join(results)


def research(query: str = "", num_sites: int = 3) -> str:
    """Scan MULTIPLE current web pages and return their readable text together.

    Deeper than web_search: it searches, picks the top few DISTINCT organic
    result sites (skipping sponsored ad links), fetches each page, and returns
    their excerpts with the source domains labeled — so the model can synthesize
    one answer across sources and cite them. The returned text opens with an
    instruction to caveat that the answer is drawn from current websites. Use for
    recommendations, comparisons, "best/top X", and anything needing more than a
    one-line fact. Never raises — degrades to a clear message on failure.
    """
    query = (query or "").strip()
    if not query:
        return "Tell me what to research."
    num_sites = max(1, min(int(num_sites or 3), 4))
    log(f"tasks.research: {query!r} (up to {num_sites} sites)")
    try:
        resp = requests.post("https://lite.duckduckgo.com/lite/",
                             data={"q": query}, headers={"User-Agent": _UA},
                             timeout=WEB_TIMEOUT)
        resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        log(f"tasks.research: search FAILED {exc}")
        return f"I couldn't reach the web to research {query}."

    # Organic result links carry a direct http(s) href; sponsored ads point at
    # duckduckgo.com/y.js — skip those. Keep one page per distinct domain.
    pairs = re.findall(
        r"<a[^>]*href=['\"]([^'\"]+)['\"][^>]*class=['\"]result-link['\"][^>]*>(.*?)</a>",
        resp.text, re.S)
    picks, seen = [], set()
    for href, title in pairs:
        if not href.startswith("http") or "duckduckgo.com/y.js" in href:
            continue
        domain = re.sub(r"^https?://(www\.)?", "", href).split("/")[0]
        # Skip DuckDuckGo's own help/nav links (not organic results) and dupes.
        if domain in seen or domain.endswith("duckduckgo.com"):
            continue
        seen.add(domain)
        picks.append((href, _strip_html(title), domain))
        if len(picks) >= num_sites:
            break
    if not picks:
        return f"I searched for '{query}' but found no readable sources."

    blocks, sources = [], []
    for href, title, domain in picks:
        try:
            page = _http_get_text(href, timeout=8)
        except Exception as exc:  # noqa: BLE001 — one bad page shouldn't sink the rest.
            log(f"tasks.research: fetch FAILED {href}: {exc}")
            continue
        text = _readable_text(page, 700)
        if text:
            blocks.append(f"[{domain}] {title}: {text}")
            sources.append(domain)
    if not blocks:
        return f"I found sources for '{query}' but couldn't read any of them."

    header = ("You scanned these current web sources: " + ", ".join(sources) + ". "
              "Give ONE concise answer synthesized from them, then end with a short "
              "tag exactly like '(Sources: " + ", ".join(sources[:2]) + ")'. Do NOT "
              "write a paragraph about the sources, say 'I searched', or mention "
              "your training or knowledge cutoff — just the answer and that tag.\n\n")
    log(f"tasks.research: scanned {len(sources)} sites: {sources}")
    return header + "\n\n".join(blocks)


def get_weather(location: str = "") -> str:
    """Return REAL current weather via wttr.in (no API key). Empty location uses
    the machine's IP-geolocated area. Returns a clear failure message on any
    error rather than guessing. Never raises."""
    location = (location or "").strip()
    log(f"tasks.get_weather: {location!r}")
    slug = requests.utils.quote(location)
    try:
        resp = requests.get(f"https://wttr.in/{slug}",
                            params={"format": "j1"},
                            headers={"User-Agent": "curl/8"},
                            timeout=WEB_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        cur = data["current_condition"][0]
        area = data["nearest_area"][0]
        place = ", ".join(v["value"] for v in area["areaName"] + area["region"])
    except Exception as exc:  # noqa: BLE001
        log(f"tasks.get_weather: FAILED {exc}")
        return f"I couldn't reach the weather service for {location or 'your area'}."
    desc = cur["weatherDesc"][0]["value"].strip()
    return (f"Weather in {place or (location or 'your area')}: {desc}, "
            f"{cur['temp_F']}°F (feels {cur['FeelsLikeF']}°F), "
            f"humidity {cur['humidity']}%, wind {cur['windspeedMiles']} mph.")


def fetch_url(url: str) -> str:
    """Fetch a web page and return its readable text (tags/scripts stripped),
    clipped so it can be narrated and fed back to the model. Real content, so the
    model can answer from the page rather than guessing. Never raises."""
    url = (url or "").strip()
    if not url:
        return "Give me a URL to open."
    log(f"tasks.fetch_url: {url!r}")
    try:
        page = _http_get_text(url)
    except Exception as exc:  # noqa: BLE001
        log(f"tasks.fetch_url: FAILED {exc}")
        return f"I couldn't fetch {url}."
    text = _readable_text(page, 1500)
    if not text:
        return "That page had no readable text."
    return text + (" …(truncated)" if len(text) == 1500 else "")


def open_app(name: str) -> str:
    """Open an application by name (cross-platform best effort)."""
    system = platform.system()
    try:
        if system == "Darwin":
            subprocess.Popen(["open", "-a", name])
        elif system == "Windows":
            subprocess.Popen(["cmd", "/c", "start", "", name], shell=False)
        else:
            subprocess.Popen([name.lower()])
        return f"Opening {name}."
    except Exception:
        return f"Sorry, I couldn't open {name}."


# How long a shell command may run before we give up on it. Machine-control
# actions (open an app, toggle something, read a file) finish fast; a runaway
# command shouldn't wedge the brain's tool-call loop — or a remote /ask request
# thread — forever.
RUN_COMMAND_TIMEOUT = 60


def run_command(command: str) -> str:
    """Run a shell command on this machine and return a spoken-style summary.

    This is the brain's hands on the computer. Per the locked single-user-machine
    decision, LOCAL actions auto-run with NO confirmation step, so this executes
    immediately — the same trust model as the legacy remote /command endpoint
    (the token + Tailscale boundary is the guard, not input sanitization). It runs
    identically whether the brain was reached locally at the mic or remotely over
    /ask, so an approved remote user gets the same machine control the owner has.

    We shell out with `shell=True` so ordinary command lines ("ls ~/Desktop",
    "echo hi") work verbatim on both macOS/zsh and Windows/cmd. Output is captured
    (not streamed to a terminal the user may not be looking at) and folded into a
    short reply the model can narrate; every invocation is logged. It never raises
    — tools must never crash the brain — so failures come back as a message.
    """
    command = (command or "").strip()
    if not command:
        return "There was no command to run."
    log(f"tasks.run_command: EXEC {command!r}")
    try:
        proc = subprocess.run(command, shell=True, capture_output=True,
                              text=True, timeout=RUN_COMMAND_TIMEOUT)
    except subprocess.TimeoutExpired:
        log(f"tasks.run_command: TIMEOUT {command!r}")
        return f"The command timed out after {RUN_COMMAND_TIMEOUT} seconds."
    except Exception as exc:  # noqa: BLE001 — never crash the caller.
        log(f"tasks.run_command: FAILED {command!r}: {exc}")
        return f"I couldn't run that command: {exc}"

    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    # Keep the narration compact; a long dump is unpleasant read aloud and can
    # bloat the tool-result message fed back to the model. The full streams are
    # logged above for debugging if needed.
    def _clip(s: str, limit: int = 1500) -> str:
        return s if len(s) <= limit else s[:limit] + " …(truncated)"

    if proc.returncode == 0:
        return (f"Command finished. Output: {_clip(out)}" if out
                else "Command finished with no output.")
    detail = err or out or "no output"
    return f"Command exited with code {proc.returncode}. {_clip(detail)}"
