"""Unified LLM client using the OpenAI-compatible chat-completions format.

The same request shape works for Ollama (http://localhost:11434/v1) and for any
cloud provider that exposes an OpenAI-compatible endpoint — only base_url,
api_key, and model differ. That's what makes the brain provider-agnostic.
"""

import requests

from assistant.log import log


def chat(messages, base_url: str, api_key: str | None, model: str,
         timeout: int = 60) -> str:
    """Send chat `messages` and return the assistant's reply text.

    Raises on network/HTTP errors so the caller can fall back.
    """
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {"model": model, "messages": messages, "stream": False}

    log(f"llm.chat: POST {url} (model={model})")
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    text = data["choices"][0]["message"]["content"].strip()
    log(f"llm.chat: got {len(text)} chars")
    return text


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
