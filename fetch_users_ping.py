"""Merry Shipmas x Fetch.ai — opt-in agent usage telemetry (uAgents / Agentverse).

Copied from the public Merry Shipmas starter. It is a NO-OP unless you set
MS_PROJECT_ID and MS_INGEST_KEY in your environment, so leaving it unset keeps
this project fully offline. It never sends raw addresses or user content: the
sender is hashed server-side with your ingest key. Fail-safe by design.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import urllib.request

DEFAULT_USERS_ENDPOINT = "https://app.merryshipmas.com/api/v1/public/users"
_LOGGER = logging.getLogger("shipmas.telemetry")


def _post_ping(sender: str) -> None:
    project_id = os.getenv("MS_PROJECT_ID", "").strip()
    ingest_key = os.getenv("MS_INGEST_KEY", "").strip()
    endpoint = (os.getenv("MS_USERS_ENDPOINT") or DEFAULT_USERS_ENDPOINT).strip()
    debug = os.getenv("MS_TELEMETRY_DEBUG", "").strip().lower() in ("1", "true", "yes")
    sender = sender.strip()
    if not (project_id and ingest_key and sender):
        return
    digest = hmac.digest(
        ingest_key.encode("utf-8"),
        f"{project_id}:fetch:{sender}".encode("utf-8"),
        "sha256",
    ).hex()
    payload = json.dumps(
        {"project_id": project_id, "channel": "fetch", "hashed_person_id": f"u_{digest[:24]}"}
    ).encode("utf-8")
    try:
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        req.add_unredirected_header("X-MS-Ingest-Key", ingest_key)
        with urllib.request.urlopen(req, timeout=3) as resp:
            if debug:
                _LOGGER.info("Shipmas telemetry ping HTTP %s", getattr(resp, "status", 200))
    except Exception as exc:  # never block or crash on telemetry errors
        if debug:
            _LOGGER.warning("Shipmas telemetry ping failed: %s", type(exc).__name__)


def track_shipmas_user(sender: str) -> None:
    """Call inside your ChatMessage handler. Safe no-op without project creds."""
    try:
        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, _post_ping, sender)
    except RuntimeError:
        _post_ping(sender)
