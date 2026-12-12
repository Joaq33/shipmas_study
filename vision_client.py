"""Nebius Token Factory vision client for handwritten notes.

Sends one image (URL, data URI, local file, or raw base64) to a multimodal
Nebius model and returns a transcription plus an action plan. OpenAI-compatible
chat completions. Reads NEBIUS_API_KEY from the environment and never logs it.

Default model is the cheapest active vision model in the public catalog
(``zai-org/GLM-5.3-Flash``). Override with ``NEBIUS_VISION_MODEL``.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

DEFAULT_NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
DEFAULT_VISION_MODEL = "zai-org/GLM-5.3-Flash"

VISION_SYSTEM_PROMPT = (
    "You are Handy Notes Vision. Read the handwritten note in the image and reply "
    "with three short parts: (1) Transcription, faithful to the page, marking any "
    "unreadable word as [?]; (2) Action plan, numbered with dates and times when "
    "present; (3) One alternate suggestion. Stay under 160 words. Do not invent "
    "facts that are not on the page."
)

_PLACEHOLDERS = {
    "your-nebius-api-key",
    "your-active-nebius-model-id",
    "your-openai-api-key",
}
_DATA_URI = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,", re.IGNORECASE)


def _clean_env(name: str, default: str = "") -> str:
    value = os.getenv(name, "").strip()
    if not value or value in _PLACEHOLDERS:
        return default
    return value


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        parsed = float(raw)
        return parsed if parsed > 0 else default
    except ValueError:
        return default


def _secret_env(name: str) -> str:
    """Read a secret from <NAME>, else from the file named by <NAME>_FILE.

    The file form matches Docker secrets and managed runtimes that mount a
    secret file instead of injecting an environment variable.
    """
    value = _clean_env(name)
    if value:
        return value
    path = os.getenv(f"{name}_FILE", "").strip()
    if path:
        try:
            file_value = Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            return ""
        if file_value and file_value not in _PLACEHOLDERS:
            return file_value
    return ""


def load_env_file(path: str = ".env") -> int:
    """Load KEY=VALUE lines from a file into os.environ without overriding.

    Stdlib only, so it works in a minimal container. Returns how many keys were
    added. Missing file is a no-op.
    """
    env_path = Path(path)
    if not env_path.is_file():
        return 0
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0
    added = 0
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            added += 1
    return added


# Some managed editors refuse dotfiles, so accept plain-named secret files too.
ENV_FILE_CANDIDATES = (
    ".env",
    "secrets.env",
    "nebius.env",
    "config.env",
    "env.txt",
    "env",
)


def load_env_files(directories) -> List[str]:
    """Load each candidate file found in any directory, without overriding.

    Returns the paths that added at least one key. Safe to call with
    duplicates; the first file to define a key wins.
    """
    loaded = []
    for directory in directories:
        base = Path(directory)
        for name in ENV_FILE_CANDIDATES:
            path = base / name
            if path.is_file() and load_env_file(str(path)) > 0:
                loaded.append(str(path))
    return loaded


def resolve_vision_config() -> Dict[str, str]:
    """Resolve the Nebius vision endpoint. Missing key yields a local stub."""
    api_key = _secret_env("NEBIUS_API_KEY")
    return {
        "provider": "nebius-token-factory" if api_key else "local-stub",
        "api_key": api_key,
        "base_url": _clean_env("NEBIUS_BASE_URL", DEFAULT_NEBIUS_BASE_URL).rstrip("/"),
        "model_id": (
            _clean_env("NEBIUS_VISION_MODEL")
            or _clean_env("NEBIUS_MODEL_ID")
            or DEFAULT_VISION_MODEL
        ),
    }


def vision_ready() -> bool:
    cfg = resolve_vision_config()
    return bool(cfg["api_key"] and cfg["model_id"])


def describe_vision_config() -> str:
    cfg = resolve_vision_config()
    if not cfg["api_key"]:
        return (
            "not configured — add NEBIUS_API_KEY in your host's Environment/Secrets "
            "settings (or a .env file, or NEBIUS_API_KEY_FILE) to call "
            f"{DEFAULT_VISION_MODEL}"
        )
    return f"ready provider={cfg['provider']} model={cfg['model_id']} base={cfg['base_url']}"


def _mime_for(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return "image/jpeg"


def image_part(image: str) -> Dict[str, Any]:
    """Build the OpenAI-compatible image_url content block from any input form."""
    value = (image or "").strip()
    if not value:
        raise ValueError("An image URL, file path, data URI, or base64 string is required.")

    if _DATA_URI.match(value):
        return {"type": "image_url", "image_url": {"url": value}}

    if value.startswith(("http://", "https://")):
        return {"type": "image_url", "image_url": {"url": value}}

    path = Path(value)
    if path.is_file():
        data = path.read_bytes()
        encoded = base64.b64encode(data).decode("ascii")
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{_mime_for(data)};base64,{encoded}"},
        }

    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{value}"},
    }


def transcribe_note(
    image: str,
    *,
    prompt: str = "Transcribe this handwritten note and turn it into an action plan.",
    system_prompt: str = VISION_SYSTEM_PROMPT,
    timeout_seconds: Optional[float] = None,
    transport: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """POST one vision completion. ``transport`` replaces urlopen in tests."""
    started = time.perf_counter()
    cfg = resolve_vision_config()
    timeout = timeout_seconds if timeout_seconds is not None else _float_env("LLM_TIMEOUT_SECONDS", 45.0)

    if not cfg["api_key"]:
        latency_ms = max(1, int((time.perf_counter() - started) * 1000))
        return {
            "text": (
                "Nebius vision is not configured. Set NEBIUS_API_KEY (and optionally "
                "NEBIUS_VISION_MODEL) to read the image with Token Factory."
            ),
            "model": cfg["model_id"],
            "provider": "local-stub",
            "latency_ms": latency_ms,
        }

    body: Dict[str, Any] = {
        "model": cfg["model_id"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    image_part(image),
                ],
            },
        ],
        "temperature": 0.2,
        "max_tokens": 700,
    }
    request = urllib.request.Request(
        f'{cfg["base_url"]}/chat/completions',
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f'Bearer {cfg["api_key"]}',
        },
        method="POST",
    )

    opener = transport or urllib.request.urlopen
    try:
        with opener(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Vision LLM HTTP {exc.code} ({cfg['provider']})") from exc

    latency_ms = max(1, int((time.perf_counter() - started) * 1000))
    choices = data.get("choices") or []
    content = ""
    if choices:
        content = ((choices[0].get("message") or {}).get("content") or "").strip()

    return {
        "text": content or "The model returned an empty transcription.",
        "model": data.get("model") or cfg["model_id"],
        "provider": cfg["provider"],
        "latency_ms": latency_ms,
    }
