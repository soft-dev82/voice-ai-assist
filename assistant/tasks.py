"""Skill registry: small, concrete actions the assistant can perform.

Each skill is a function returning a spoken-style string. The brain matches the
user's request to a skill. This starts tiny and grows over time; in Phase 2 the
LLM brain can call these as tools.
"""

import datetime
import html
import os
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
    return f"It's {now.hour % 12 or 12}:{now.strftime('%M %p')}."


def get_date() -> str:
    now = datetime.datetime.now()
    return f"Today is {now.strftime('%A, %B')} {now.day}, {now.year}."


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


# WMO weather-interpretation codes (Open-Meteo) -> short human descriptions.
_WEATHER_CODES = {
    0: "Clear", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Foggy", 48: "Freezing fog", 51: "Light drizzle", 53: "Drizzle",
    55: "Heavy drizzle", 56: "Freezing drizzle", 57: "Freezing drizzle",
    61: "Light rain", 63: "Rain", 65: "Heavy rain", 66: "Freezing rain",
    67: "Freezing rain", 71: "Light snow", 73: "Snow", 75: "Heavy snow",
    77: "Snow grains", 80: "Rain showers", 81: "Rain showers",
    82: "Heavy rain showers", 85: "Snow showers", 86: "Snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with hail",
}


def get_weather(location: str = "") -> str:
    """Return REAL current weather via Open-Meteo (no API key, reliable). A named
    location is geocoded; an empty location is IP-geolocated. Returns a clear
    failure message rather than guessing. Never raises."""
    location = (location or "").strip()
    log(f"tasks.get_weather: {location!r}")
    try:
        if location:
            geo = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                              params={"name": location, "count": 1, "language": "en"},
                              timeout=8)
            geo.raise_for_status()
            results = geo.json().get("results") or []
            if not results:
                return f"I couldn't find a place called {location}."
            g = results[0]
            lat, lon = g["latitude"], g["longitude"]
            place = ", ".join(x for x in (g.get("name"), g.get("admin1"),
                                          g.get("country")) if x)
        else:
            ip = requests.get("http://ip-api.com/json/",
                             params={"fields": "city,regionName,country,lat,lon,status"},
                             timeout=8)
            ip.raise_for_status()
            j = ip.json()
            if j.get("status") != "success":
                return "I couldn't work out your location for the weather."
            lat, lon = j["lat"], j["lon"]
            place = ", ".join(x for x in (j.get("city"), j.get("regionName"),
                                          j.get("country")) if x)
        wx = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": lat, "longitude": lon,
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                       "wind_speed_10m,weather_code",
            "temperature_unit": "fahrenheit", "wind_speed_unit": "mph"}, timeout=8)
        wx.raise_for_status()
        cur = wx.json()["current"]
    except Exception as exc:  # noqa: BLE001
        log(f"tasks.get_weather: FAILED {exc}")
        return f"I couldn't get the weather for {location or 'your area'} right now."
    desc = _WEATHER_CODES.get(cur.get("weather_code"), "")
    return (f"Weather in {place}: {desc + ', ' if desc else ''}"
            f"{round(cur['temperature_2m'])}°F (feels "
            f"{round(cur['apparent_temperature'])}°F), humidity "
            f"{cur['relative_humidity_2m']}%, wind {round(cur['wind_speed_10m'])} mph.")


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


def _split_items(items: str) -> list[str]:
    """Split a user/model item blob (newlines, commas, or bullets) into a clean
    list of individual item strings."""
    parts = re.split(r"[\n,]+", items or "")
    out = []
    for p in parts:
        p = p.strip().lstrip("-*•0123456789. )").strip()
        if p:
            out.append(p)
    return out


def create_note(title: str = "", content: str = "") -> str:
    """CREATE a real note/list file on the user's Desktop and open it.

    This is how the assistant actually BUILDS things (a grocery list, a to-do
    list, notes) instead of just talking about them. The model supplies the
    title and the content (e.g. the grocery items, one per line). Returns a
    confirmation. Never raises.
    """
    title = (title or "Note").strip()
    content = (content or "").strip()
    if not content:
        return "Tell me what to put in the list or note and I'll create it."
    safe = re.sub(r"[^\w\- ]+", "", title).strip() or "Note"
    dest = os.path.expanduser("~/Desktop")
    if not os.path.isdir(dest):
        dest = os.path.expanduser("~")
    path = os.path.join(dest, f"{safe}.txt")
    log(f"tasks.create_note: {path!r} ({len(content)} chars)")
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"{title}\n{'=' * len(title)}\n\n{content}\n")
    except Exception as exc:  # noqa: BLE001
        log(f"tasks.create_note: FAILED {exc}")
        return f"I couldn't save the note: {exc}"
    if platform.system() == "Darwin":
        try:
            subprocess.Popen(["open", path])
        except Exception:  # noqa: BLE001 — saving succeeded; opening is a bonus.
            pass
    return f"Done — I created '{title}' on your Desktop and opened it."


def add_reminders(items: str = "", list_name: str = "Reminders") -> str:
    """Add one or more items to the macOS Reminders app (creating the list if
    needed), so a list like groceries syncs to the user's iPhone. `items` may be
    newline- or comma-separated. Returns a confirmation. Never raises."""
    parts = _split_items(items)
    if not parts:
        return "Tell me what to add and I'll put it in Reminders."
    list_name = (list_name or "Reminders").strip() or "Reminders"
    if platform.system() != "Darwin":
        # Non-mac: fall back to a note file so the action still happens.
        return create_note(list_name, "\n".join(f"- {p}" for p in parts))

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace('"', '\\"')

    script_lines = [
        'tell application "Reminders"',
        f'if not (exists list "{esc(list_name)}") then make new list with '
        f'properties {{name:"{esc(list_name)}"}}',
    ]
    for item in parts:
        script_lines.append(
            f'tell list "{esc(list_name)}" to make new reminder with '
            f'properties {{name:"{esc(item)}"}}')
    script_lines.append("end tell")
    script = "\n".join(script_lines)
    log(f"tasks.add_reminders: {len(parts)} item(s) -> {list_name!r}")
    try:
        proc = subprocess.run(["osascript", "-e", script],
                             capture_output=True, text=True, timeout=30)
    except Exception as exc:  # noqa: BLE001
        log(f"tasks.add_reminders: FAILED {exc}")
        return f"I couldn't reach Reminders: {exc}"
    if proc.returncode != 0:
        err = (proc.stderr or "").strip()
        log(f"tasks.add_reminders: osascript rc={proc.returncode} {err}")
        return f"I couldn't add to Reminders: {err or 'permission denied'}"
    preview = ", ".join(parts[:5]) + (" …" if len(parts) > 5 else "")
    return f"Added {len(parts)} item(s) to your '{list_name}' list in Reminders: {preview}."


def run_applescript(script: str) -> str:
    """Run an arbitrary AppleScript via osascript — the assistant's macOS
    automation superpower. AppleScript can control essentially ANY Mac app and
    system function (Messages, Mail, Calendar, Music, Notes, Finder, System
    Events for UI clicks, volume/brightness, etc.), so together with run_command
    this lets the assistant do almost anything the user could do by hand. Returns
    the script's output or a clear error. Never raises."""
    script = (script or "").strip()
    if not script:
        return "There was no script to run."
    if platform.system() != "Darwin":
        return "AppleScript automation only works on macOS."
    log(f"tasks.run_applescript: {script[:120]!r}")
    try:
        proc = subprocess.run(["osascript", "-e", script],
                             capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return "The automation timed out."
    except Exception as exc:  # noqa: BLE001
        log(f"tasks.run_applescript: FAILED {exc}")
        return f"I couldn't run that automation: {exc}"
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode == 0:
        return f"Done. {out}".strip() if out else "Done."
    log(f"tasks.run_applescript: rc={proc.returncode} {err}")
    return f"That automation didn't work: {err or out or 'unknown error'}"


def play_music(query: str = "") -> str:
    """Reliably start music in the macOS Music app. Empty query shuffles the
    whole library; a query tries a matching playlist, then matching tracks by
    name/artist, falling back to the shuffled library. (This controls the Mac's
    Music app — the same Apple Music library as the user's iPhone; it can't push
    playback onto the phone itself.) Never raises."""
    if platform.system() != "Darwin":
        return "Music control only works on macOS."
    query = (query or "").strip()
    # Always ends by playing SOMETHING: try the named playlist, else shuffle the
    # whole library. (A track-name filter was dropped because an empty match
    # silently plays nothing without raising — reporting success while staying
    # paused.) Reliability over precision: "play my music" must actually play.
    if query:
        q = query.replace("\\", "\\\\").replace('"', '\\"')
        script = (
            'tell application "Music"\n'
            '  activate\n'
            '  set shuffle enabled to true\n'
            '  try\n'
            f'    play playlist "{q}"\n'
            '  on error\n'
            '    play (library playlist 1)\n'
            '  end try\n'
            'end tell'
        )
    else:
        script = ('tell application "Music"\n'
                  '  activate\n'
                  '  set shuffle enabled to true\n'
                  '  play (library playlist 1)\n'
                  'end tell')
    result = run_applescript(script)
    if not result.startswith("Done"):
        return result
    # Confirm playback actually started; if the named playlist matched nothing,
    # shuffle the library so the user always hears music.
    state = run_applescript('tell application "Music" to return player state as string')
    if "playing" not in state.lower():
        run_applescript('tell application "Music"\n  set shuffle enabled to true\n'
                        '  play (library playlist 1)\nend tell')
        return "Playing your music."
    return f"Playing '{query}' in Music." if query else "Playing your music."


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
