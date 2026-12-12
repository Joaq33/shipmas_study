"""Offline tests for the Nebius Token Factory background connection.

No live HTTP. A fake transport stands in for urlopen, so these never spend
credits or send a real key.
"""

from __future__ import annotations

import asyncio
import io
import json
import threading
import urllib.error

from agent_adapter import handle_user_query
from llm_client import complete_sync, describe_llm_config, nebius_ready
from sample_data import SAMPLE_NOTES

SECRET = "sk-nebius-SECRET-99"
MODEL = "meta-llama/Llama-3.3-70B-Instruct"


def _clear_llm_env(monkeypatch):
    for name in (
        "NEBIUS_API_KEY",
        "NEBIUS_MODEL_ID",
        "NEBIUS_MODEL",
        "NEBIUS_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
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


def _note():
    return SAMPLE_NOTES["sprint-groceries"]["raw"]


def test_unconfigured_skips_network(monkeypatch):
    _clear_llm_env(monkeypatch)
    called = {"n": 0}

    def transport(_req, timeout=None):
        called["n"] += 1
        raise AssertionError("transport should not be called")

    reply = asyncio.run(
        handle_user_query(
            _note(),
            sender="test",
            use_nebius=True,
            nebius_transport=transport,
        )
    )

    assert called["n"] == 0
    assert nebius_ready() is False
    assert "not configured" in describe_llm_config()
    assert SECRET not in describe_llm_config()
    assert "Action items" in reply
    assert "SIMULATED" in reply
    assert "Open-model synthesis" not in reply


def test_background_call_hits_token_factory(monkeypatch):
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("NEBIUS_API_KEY", SECRET)
    monkeypatch.setenv("NEBIUS_MODEL_ID", MODEL)
    seen = {}

    def transport(req, timeout=None):
        seen["thread_is_main"] = threading.current_thread() is threading.main_thread()
        seen["url"] = req.full_url
        seen["auth"] = req.get_header("Authorization")
        seen["timeout"] = timeout
        body = json.loads(req.data.decode("utf-8"))
        seen["model"] = body["model"]
        seen["has_tool_result"] = "TOOL_RESULT" in body["messages"][-1]["content"]
        return _Body(
            {
                "model": MODEL,
                "choices": [
                    {
                        "message": {
                            "content": "Buy milk and eggs. Call Dr. Lee Friday at 10am.",
                        }
                    }
                ],
            }
        )

    reply = asyncio.run(
        handle_user_query(
            _note(),
            sender="test",
            use_nebius=True,
            nebius_transport=transport,
        )
    )

    assert seen["thread_is_main"] is False
    assert seen["url"] == "https://api.tokenfactory.nebius.com/v1/chat/completions"
    assert seen["auth"] == f"Bearer {SECRET}"
    assert seen["model"] == MODEL
    assert seen["has_tool_result"] is True
    assert seen["timeout"] is not None and seen["timeout"] > 0
    assert "Buy milk and eggs" in reply
    assert "Nebius Token Factory, background" in reply
    assert "Action items" in reply
    assert SECRET not in reply
    assert SECRET not in describe_llm_config()
    assert nebius_ready() is True


def test_changed_model_is_sent(monkeypatch):
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("NEBIUS_API_KEY", SECRET)
    monkeypatch.setenv("NEBIUS_MODEL_ID", "Qwen/Qwen3-32B")
    seen = {}

    def transport(req, timeout=None):
        seen["model"] = json.loads(req.data.decode("utf-8"))["model"]
        return _Body(
            {
                "model": "Qwen/Qwen3-32B",
                "choices": [{"message": {"content": "Qwen synthesis of the note."}}],
            }
        )

    reply = asyncio.run(
        handle_user_query(_note(), use_nebius=True, nebius_transport=transport)
    )
    assert seen["model"] == "Qwen/Qwen3-32B"
    assert "Qwen synthesis" in reply


def test_nebius_http_failure_keeps_local_plan(monkeypatch):
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("NEBIUS_API_KEY", SECRET)
    monkeypatch.setenv("NEBIUS_MODEL_ID", MODEL)

    def transport(req, timeout=None):
        raise urllib.error.HTTPError(
            req.full_url,
            401,
            "Unauthorized",
            hdrs=None,
            fp=io.BytesIO(b'{"error":"unauthorized"}'),
        )

    reply = asyncio.run(
        handle_user_query(_note(), use_nebius=True, nebius_transport=transport)
    )

    assert "Action items" in reply
    assert "milk 2 gal" in reply
    assert "Alternate (local engine)" in reply
    assert "LLM HTTP 401" in reply
    assert SECRET not in reply
    assert "unauthorized" not in reply.lower()


def test_placeholder_key_does_not_call_out(monkeypatch):
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("NEBIUS_API_KEY", "your-nebius-api-key")
    monkeypatch.setenv("NEBIUS_MODEL_ID", "your-active-nebius-model-id")

    def transport(_req, timeout=None):
        raise AssertionError("placeholder credentials must not be sent")

    out = complete_sync("hello", transport=transport)
    assert out["provider"] == "local-stub"
    assert nebius_ready() is False


def test_local_test_path_stays_offline_by_default(monkeypatch):
    """use_nebius defaults off, matching --local-test without --with-nebius."""
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("NEBIUS_API_KEY", SECRET)
    monkeypatch.setenv("NEBIUS_MODEL_ID", MODEL)

    def transport(_req, timeout=None):
        raise AssertionError("default handler must not call Nebius")

    reply = asyncio.run(
        handle_user_query(_note(), nebius_transport=transport)
    )
    assert "Open-model synthesis" not in reply
    assert "SIMULATED" in reply
