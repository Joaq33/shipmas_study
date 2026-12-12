"""Nebius Token Factory client for the Handy Notes Fetch.ai agent.

Nebius is the primary backend (OpenAI-compatible chat completions). OpenAI is
only used when Nebius is unset. This module is synchronous on purpose: the
agent runs it on a worker thread so the uAgent loop stays free to acknowledge
chat. API keys are read from the environment and never returned or logged.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional

DEFAULT_NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

NOTES_SYSTEM_PROMPT = (
    "You are Handy Notes, an ASI:One specialist. A deterministic tool already "
    "transcribed a handwritten note into JSON. Write a short hireable reply: "
    "the transcription, the action plan, and the alternate when the action plan "
    "does not apply. Use only facts in the JSON. Stay under 120 words. "
    "Do not claim you saw the original page."
)

_PLACEHOLDERS = {
    "your-nebius-api-key",
    "your-active-nebius-model-id",
    "your-openai-api-key",
}


def _clean_env(name: str, default: str = "") -> str:
    val = os.getenv(name, "").strip()
    if not val or val in _PLACEHOLDERS:
        return default
    return val


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        parsed = float(raw)
        return parsed if parsed > 0 else default
    except ValueError:
        return default


def resolve_llm_config() -> Dict[str, str]:
    """Resolve Nebius first, then OpenAI. Missing keys yield a local stub."""
    nebius_key = _clean_env("NEBIUS_API_KEY")
    openai_key = _clean_env("OPENAI_API_KEY")

    if nebius_key:
        return {
            "provider": "nebius-token-factory",
            "api_key": nebius_key,
            "base_url": _clean_env("NEBIUS_BASE_URL", DEFAULT_NEBIUS_BASE_URL).rstrip("/"),
            "model_id": _clean_env("NEBIUS_MODEL_ID") or _clean_env("NEBIUS_MODEL"),
        }

    if openai_key:
        return {
            "provider": "openai",
            "api_key": openai_key,
            "base_url": _clean_env("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL).rstrip("/"),
            "model_id": _clean_env("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
        }

    return {
        "provider": "local-stub",
        "api_key": "",
        "base_url": DEFAULT_NEBIUS_BASE_URL,
        "model_id": _clean_env("NEBIUS_MODEL_ID") or _clean_env("NEBIUS_MODEL") or _clean_env("OPENAI_MODEL"),
    }


def resolve_nebius_config() -> Dict[str, str]:
    """Alias kept so the Fetch.ai starter's registration helper can call it."""
    return resolve_llm_config()


def nebius_ready() -> bool:
    """True only when a Nebius key and an active model id are both set."""
    cfg = resolve_llm_config()
    return cfg["provider"] == "nebius-token-factory" and bool(cfg["api_key"] and cfg["model_id"])


def llm_backend_ready() -> bool:
    """True when Nebius or the OpenAI fallback can take a completion."""
    cfg = resolve_llm_config()
    return cfg["provider"] != "local-stub" and bool(cfg["api_key"] and cfg["model_id"])


def describe_llm_config() -> str:
    """Status line for logs and the registration card. Never includes the key."""
    cfg = resolve_llm_config()
    if cfg["provider"] == "local-stub" or not cfg["api_key"] or not cfg["model_id"]:
        return (
            "not configured — set NEBIUS_API_KEY and NEBIUS_MODEL_ID "
            "(local notes engine still answers)"
        )
    return (
        f"ready provider={cfg['provider']} model={cfg['model_id']} "
        f"base={cfg['base_url']} via background thread"
    )


def _is_reasoning_model(model_id: str) -> bool:
    lower = model_id.lower()
    return lower.startswith(("o1", "o3", "o4", "gpt-5"))


def complete_sync(
    user_text: str,
    *,
    system_prompt: str = NOTES_SYSTEM_PROMPT,
    history: Optional[List[Dict[str, str]]] = None,
    timeout_seconds: Optional[float] = None,
    transport: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """POST one chat completion. `transport` replaces urlopen in tests.

    Returns text, model, provider, and latency_ms. Raises RuntimeError on HTTP
    errors. Does not include the API key in the exception text.
    """
    started = time.perf_counter()
    cfg = resolve_llm_config()
    timeout = timeout_seconds if timeout_seconds is not None else _float_env("LLM_TIMEOUT_SECONDS", 12.0)
    clean_prompt = (user_text or "").strip()

    if not cfg["api_key"] or not cfg["model_id"]:
        latency_ms = max(1, int((time.perf_counter() - started) * 1000))
        return {
            "text": (
                "Nebius is not configured. The deterministic notes engine is the result. "
                "Set NEBIUS_API_KEY and NEBIUS_MODEL_ID to synthesize with Token Factory."
            ),
            "model": cfg["model_id"] or "unconfigured",
            "provider": "local-stub",
            "latency_ms": latency_ms,
        }

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": clean_prompt or "hello"})

    body: Dict[str, Any] = {"model": cfg["model_id"], "messages": messages}
    if cfg["provider"] == "openai" and _is_reasoning_model(cfg["model_id"]):
        body["max_completion_tokens"] = 320
    else:
        body["temperature"] = 0.2
        body["max_tokens"] = 320

    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f'{cfg["base_url"]}/chat/completions',
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f'Bearer {cfg["api_key"]}',
        },
        method="POST",
    )

    opener = transport or urllib.request.urlopen
    try:
        with opener(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"LLM HTTP {exc.code} ({cfg['provider']})") from exc

    latency_ms = max(1, int((time.perf_counter() - started) * 1000))
    choices = data.get("choices") or []
    content = ""
    if choices:
        content = ((choices[0].get("message") or {}).get("content") or "").strip()

    return {
        "text": content or "Done. Send another note if you want a new plan.",
        "model": data.get("model") or cfg["model_id"],
        "provider": cfg["provider"],
        "latency_ms": latency_ms,
    }
