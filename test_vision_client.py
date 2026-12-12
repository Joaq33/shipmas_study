"""Offline tests for the Nebius Token Factory vision client.

No live HTTP and no real key: a fake transport stands in for urlopen, so these
tests never spend credits.
"""

from __future__ import annotations

import io
import json
import os
import urllib.error

import vision_client
from vision_client import (
    DEFAULT_VISION_MODEL,
    describe_vision_config,
    image_part,
    transcribe_note,
    vision_ready,
)

SECRET = "sk-nebius-vision-SECRET-1"
MODEL = "zai-org/GLM-5.3-Flash"


def _clear_env(monkeypatch):
    for name in (
        "NEBIUS_API_KEY",
        "NEBIUS_API_KEY_FILE",
        "NEBIUS_MODEL_ID",
        "NEBIUS_VISION_MODEL",
        "NEBIUS_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)


class _Body:
    def __init__(self, payload):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_unconfigured_skips_network(monkeypatch):
    _clear_env(monkeypatch)
    called = {"n": 0}

    def transport(_req, timeout=None):
        called["n"] += 1
        raise AssertionError("transport must not be called without a key")

    result = transcribe_note("https://example.com/note.jpg", transport=transport)
    assert called["n"] == 0
    assert result["provider"] == "local-stub"
    assert vision_ready() is False
    assert "not configured" in describe_vision_config()
    assert SECRET not in describe_vision_config()


def test_vision_request_hits_token_factory(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("NEBIUS_API_KEY", SECRET)
    seen = {}

    def transport(req, timeout=None):
        seen["url"] = req.full_url
        seen["auth"] = req.get_header("Authorization")
        seen["timeout"] = timeout
        body = json.loads(req.data.decode("utf-8"))
        seen["body"] = body
        return _Body(
            {
                "model": MODEL,
                "choices": [
                    {"message": {"content": "Transcription:\nBuy milk.\nAction plan:\n1. Go to store."}}
                ],
            }
        )

    result = transcribe_note("https://example.com/note.jpg", transport=transport)

    assert seen["url"] == "https://api.tokenfactory.nebius.com/v1/chat/completions"
    assert seen["auth"] == f"Bearer {SECRET}"
    assert seen["timeout"] and seen["timeout"] > 0
    assert seen["body"]["model"] == MODEL
    assert seen["body"]["max_tokens"] == 700
    user_content = seen["body"]["messages"][-1]["content"]
    assert user_content[0]["type"] == "text"
    assert user_content[1]["type"] == "image_url"
    assert user_content[1]["image_url"]["url"] == "https://example.com/note.jpg"
    assert "Action plan" in result["text"]
    assert result["provider"] == "nebius-token-factory"
    assert SECRET not in result["text"]


def test_local_file_becomes_base64_data_uri(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    note = tmp_path / "note.png"
    note.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 16)

    part = image_part(str(note))
    url = part["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")


def test_data_uri_passes_through(monkeypatch):
    _clear_env(monkeypatch)
    original = "data:image/jpeg;base64,AAAA"
    assert image_part(original)["image_url"]["url"] == original


def test_model_override_from_env(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("NEBIUS_API_KEY", SECRET)
    monkeypatch.setenv("NEBIUS_VISION_MODEL", "nvidia/Nemotron-3.5-Super-VL")
    assert vision_client.resolve_vision_config()["model_id"] == "nvidia/Nemotron-3.5-Super-VL"


def test_http_error_does_not_leak_key(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("NEBIUS_API_KEY", SECRET)

    def transport(req, timeout=None):
        raise urllib.error.HTTPError(
            req.full_url, 401, "Unauthorized", hdrs=None, fp=io.BytesIO(b"{}")
        )

    try:
        transcribe_note("https://example.com/note.jpg", transport=transport)
    except RuntimeError as exc:
        assert "401" in str(exc)
        assert SECRET not in str(exc)
    else:
        raise AssertionError("expected RuntimeError")


def test_placeholder_key_is_ignored(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("NEBIUS_API_KEY", "your-nebius-api-key")
    assert vision_ready() is False
    assert vision_client.resolve_vision_config()["model_id"] == DEFAULT_VISION_MODEL


def test_key_from_secret_file(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    key_file = tmp_path / "nebius.key"
    key_file.write_text(SECRET + "\n")
    monkeypatch.setenv("NEBIUS_API_KEY_FILE", str(key_file))

    assert vision_ready() is True
    assert vision_client.resolve_vision_config()["api_key"] == SECRET
    assert SECRET not in describe_vision_config()


def test_env_var_beats_secret_file(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    key_file = tmp_path / "nebius.key"
    key_file.write_text("sk-from-file")
    monkeypatch.setenv("NEBIUS_API_KEY_FILE", str(key_file))
    monkeypatch.setenv("NEBIUS_API_KEY", SECRET)

    assert vision_client.resolve_vision_config()["api_key"] == SECRET


def test_load_env_file_does_not_override(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nexport NEBIUS_API_KEY=from-dotenv\nNEBIUS_VISION_MODEL='zai-org/GLM-5.3-Flash'\n"
    )
    monkeypatch.setenv("NEBIUS_VISION_MODEL", "keep-me")

    added = vision_client.load_env_file(str(env_file))

    assert added == 1
    assert vision_client.resolve_vision_config()["api_key"] == "from-dotenv"
    assert vision_client.resolve_vision_config()["model_id"] == "keep-me"


def test_load_env_files_accepts_plain_named_secret(monkeypatch, tmp_path):
    """Editors that reject dotfiles can still provide secrets.env."""
    _clear_env(monkeypatch)
    (tmp_path / "secrets.env").write_text("NEBIUS_API_KEY=from-secrets-env\n")
    try:
        loaded = vision_client.load_env_files([str(tmp_path)])
        assert any(path.endswith("secrets.env") for path in loaded)
        assert vision_client.resolve_vision_config()["api_key"] == "from-secrets-env"

        plain = tmp_path / "secrets.env"
        assert not vision_client.load_env_files([str(tmp_path)])  # already loaded
        assert plain.is_file()
    finally:
        os.environ.pop("NEBIUS_API_KEY", None)
