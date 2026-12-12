"""Fetch.ai / Agentverse adapter for the Handy Notes specialist.

The agent acknowledges chat immediately, runs the deterministic notes tool,
then — when Nebius is configured — calls Token Factory on a worker thread so
the uAgent loop stays free. If that background call fails or is unset, the
deterministic plan is the reply.

  * immediate ChatAcknowledgement on every inbound message
  * a hard SLA guard (default 15s, comfortably under the 20s target)
  * a structured reply containing the primary result + a labelled alternate
  * agent keys and the Nebius API key stay private (never printed)

Offline (no uAgents, no network):

    python3 agent_adapter.py --local-test "Tue: - milk 2 gal"
    python3 agent_adapter.py --nebius-status

Live Agentverse process (needs requirements.txt installed, plus a unique seed):

    python3 agent_adapter.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

from llm_client import NOTES_SYSTEM_PROMPT, complete_sync, describe_llm_config, llm_backend_ready

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from notes_engine import ENGINE_NAME, analyze_note

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
LOGGER = logging.getLogger("shipmas.notes_agent")

_PLACEHOLDER_SEEDS = {
    "",
    "replace-with-a-unique-random-seed-phrase",
    "replace-with-a-random-seed-phrase",
    "shipmas-dev-seed-change-me",
}


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        parsed = float(raw)
        return parsed if parsed > 0 else default
    except ValueError:
        return default


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
        return parsed if parsed > 0 else default
    except ValueError:
        return default


def is_placeholder_seed(seed: str) -> bool:
    cleaned = (seed or "").strip()
    return cleaned in _PLACEHOLDER_SEEDS or cleaned.startswith("replace-with-")


def extract_user_text(content_items: Sequence[object]) -> str:
    """Extract non-empty text parts, ignoring session control frames."""
    parts: List[str] = []
    for item in content_items:
        if getattr(item, "type", "") == "text" and isinstance(getattr(item, "text", None), str):
            text = item.text.strip()
            if text:
                parts.append(text)
    return "\n".join(parts).strip()


def _render_result(result: Dict[str, object]) -> str:
    """Render an analysis result as a crisp, chat-friendly Markdown reply."""
    lines: List[str] = []
    lines.append("### Handy Notes synthesized (SIMULATED)")
    lines.append("")
    lines.append(f"**Mode:** `{result['mode']}` · **confidence:** `{result['confidence']}`")
    lines.append("")
    lines.append(str(result["summary"]))
    lines.append("")
    lines.append("**Transcription:**")
    for line in str(result["transcription"]).split("\n"):
        lines.append(f"> {line}")

    actions = result.get("action_items") or []
    if actions:
        lines.append("")
        lines.append("**Action items:**")
        for idx, item in enumerate(actions, start=1):
            due = f" _(due {item['due']})_" if item.get("due") else ""
            lines.append(f"{idx}. {item['text']}{due}")

    points = result.get("key_points") or []
    if points:
        lines.append("")
        lines.append("**Key points:**")
        for point in points:
            lines.append(f"- {point}")

    tags = result.get("tags") or []
    if tags:
        lines.append("")
        lines.append("**Tags:** " + ", ".join(str(t) for t in tags))

    alternate = result.get("alternate")
    if alternate:
        lines.append("")
        lines.append(f"**Alternate ({alternate['mode']}):** {alternate['reason']} {alternate.get('ask', '')}".strip())

    return "\n".join(lines)


def _synthesis_prompt(user_text: str, analysis: Dict[str, object]) -> str:
    """Ground the Nebius call in the tool JSON. Truncate so the request stays small."""
    payload = {
        "mode": analysis.get("mode"),
        "confidence": analysis.get("confidence"),
        "summary": analysis.get("summary"),
        "transcription": str(analysis.get("transcription") or "")[:4000],
        "action_items": analysis.get("action_items"),
        "key_points": analysis.get("key_points"),
        "tags": analysis.get("tags"),
        "alternate": analysis.get("alternate"),
    }
    return (
        "Ground your reply only in this tool result.\n\n"
        f"TOOL_RESULT:\n{json.dumps(payload, ensure_ascii=False)}\n\n"
        f"USER_NOTE:\n{(user_text or '').strip()[:4000]}"
    )


def _append_nebius_synthesis(text: str, live: Dict[str, Any]) -> str:
    provider = str(live.get("provider") or "nebius-token-factory")
    label = "Nebius Token Factory" if provider.startswith("nebius") else provider
    body = str(live.get("text") or "").strip()
    return (
        f"{text}\n\n"
        f"**Open-model synthesis ({label}, background):**\n"
        f"{body}\n\n"
        f"`nebius: {provider} | model: {live.get('model')} | "
        f"latency: {live.get('latency_ms')} ms | background`"
    )


def _append_nebius_alternate(text: str, reason: str) -> str:
    return (
        f"{text}\n\n"
        "**Alternate (local engine):** The Nebius background call did not complete "
        f"({reason}). The deterministic plan above is the result."
    )


async def complete_in_background(
    user_text: str,
    analysis: Dict[str, object],
    *,
    timeout_seconds: Optional[float] = None,
    transport: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Call Token Factory off the uAgent event loop."""
    prompt = _synthesis_prompt(user_text, analysis)
    return await asyncio.to_thread(
        complete_sync,
        prompt,
        system_prompt=NOTES_SYSTEM_PROMPT,
        timeout_seconds=timeout_seconds,
        transport=transport,
    )


async def _attach_nebius(
    text: str,
    user_text: str,
    analysis: Dict[str, object],
    *,
    budget_seconds: float,
    transport: Optional[Callable[..., Any]] = None,
) -> str:
    """Best-effort background synthesis. Failures stay on the local plan."""
    if budget_seconds < 0.5:
        return _append_nebius_alternate(text, "not enough time left in the reply deadline")
    if not llm_backend_ready():
        return text
    try:
        live = await asyncio.wait_for(
            complete_in_background(
                user_text,
                analysis,
                timeout_seconds=budget_seconds,
                transport=transport,
            ),
            timeout=budget_seconds,
        )
    except asyncio.TimeoutError:
        LOGGER.warning("Nebius background call exceeded %.1fs", budget_seconds)
        return _append_nebius_alternate(text, "background call exceeded the reply deadline")
    except Exception as exc:  # noqa: BLE001 - alternate result, never drop the tool output
        LOGGER.error("Nebius background call failed: %s", type(exc).__name__)
        reason = str(exc).split(":", 1)[0] if isinstance(exc, RuntimeError) else type(exc).__name__
        return _append_nebius_alternate(text, reason)

    if live.get("provider") == "local-stub":
        return _append_nebius_alternate(text, "backend not configured")
    return _append_nebius_synthesis(text, live)


async def run_specialist_task(
    user_text: str,
    *,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, object]:
    """The real tool call: deterministic note transcription + synthesis."""
    started = time.perf_counter()
    result = await asyncio.to_thread(analyze_note, user_text)
    text = _render_result(result)
    latency_ms = int((time.perf_counter() - started) * 1000)
    return {
        "text": text,
        "model": ENGINE_NAME,
        "latency_ms": latency_ms,
        "result": result,
    }


async def handle_user_query(
    user_text: str,
    *,
    sender: str = "local-tester",
    sla_seconds: Optional[float] = None,
    worker: Optional[Callable[[str], Awaitable[Dict[str, object]]]] = None,
    track_usage: bool = False,
    use_nebius: bool = False,
    nebius_transport: Optional[Callable[..., Any]] = None,
) -> str:
    """Run the notes tool under the SLA guard, then optionally Nebius.

    ``use_nebius`` defaults off so offline tests and ``--local-test`` never
    call Token Factory. The live Chat Protocol handler turns it on. Telemetry
    stays off unless ``track_usage=True``.
    """
    clean_text = (user_text or "").strip()
    if not clean_text:
        return ""

    if track_usage:
        try:
            from fetch_users_ping import track_shipmas_user  # optional, explicit opt-in

            track_shipmas_user(sender)
        except Exception:  # never block a reply on telemetry
            pass

    deadline = _float_env("AGENT_SLA_SECONDS", 15.0) if sla_seconds is None else sla_seconds
    started = time.perf_counter()
    try:
        if worker is not None:
            result = await asyncio.wait_for(worker(clean_text), timeout=deadline)
        else:
            result = await asyncio.wait_for(run_specialist_task(clean_text), timeout=deadline)
        text = str(result.get("text", "")).strip()
        if use_nebius:
            remaining = deadline - (time.perf_counter() - started)
            analysis = result.get("result")
            if not isinstance(analysis, dict):
                analysis = {}
            text = await _attach_nebius(
                text,
                clean_text,
                analysis,
                budget_seconds=remaining,
                transport=nebius_transport,
            )
        return text
    except asyncio.TimeoutError:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        LOGGER.warning("SLA timeout after %d ms (deadline=%.1fs)", elapsed_ms, deadline)
        return (
            "### Fast fallback (SLA guard)\n\n"
            "The tool exceeded the reply deadline, so I returned early.\n\n"
            "1. Retry with a shorter note.\n2. Send `status` to check the agent is healthy.\n\n"
            f"`status: fallback_timeout | engine: {ENGINE_NAME} | latency: {elapsed_ms} ms`"
        )
    except Exception as exc:  # noqa: BLE001 - structured fallback, never crash the agent
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        LOGGER.error("Specialist task failed after %d ms: %s", elapsed_ms, type(exc).__name__)
        return (
            "### Temporary tool error\n\n"
            f"Could not complete that request right now ({type(exc).__name__}).\n\n"
            f"`status: fallback_error | engine: {ENGINE_NAME} | latency: {elapsed_ms} ms`"
        )


def create_uagent():
    """Construct the uAgents Agent + Chat Protocol instance (lazy import)."""
    from uagents import Agent, Context, Protocol
    from uagents_core.contrib.protocols.chat import (
        ChatAcknowledgement,
        ChatMessage,
        StartSessionContent,
        EndSessionContent,
        TextContent,
        chat_protocol_spec,
    )
    from uuid import uuid4

    seed = os.getenv("AGENT_SEED", "").strip()
    if is_placeholder_seed(seed) and os.getenv("ALLOW_DEV_SEED", "").lower() != "true":
        raise ValueError(
            "Set a unique AGENT_SEED in .env so your agent does not collide on Agentverse. "
            'Generate one with: python3 -c "import secrets; print(secrets.token_hex(24))"'
        )

    agent = Agent(
        name=os.getenv("AGENT_NAME", "notes-transcriber-synthesizer"),
        seed=seed or "shipmas-dev-seed-change-me",
        port=_int_env("AGENT_PORT", 8001),
        mailbox=os.getenv("AGENT_MAILBOX", "true").lower() == "true",
    )

    chat_proto = Protocol(spec=chat_protocol_spec)

    @chat_proto.on_message(ChatMessage)
    async def on_chat_message(ctx: Context, sender: str, msg: ChatMessage):
        # 1. Acknowledge immediately so ASI:One knows the agent is alive.
        await ctx.send(
            sender,
            ChatAcknowledgement(timestamp=datetime.now(timezone.utc), acknowledged_msg_id=msg.msg_id),
        )

        # 2. Log session frames, ignore control-only messages.
        for item in msg.content:
            if isinstance(item, StartSessionContent):
                ctx.logger.info("Chat session started (msg_id=%s)", msg.msg_id)
            elif isinstance(item, EndSessionContent):
                ctx.logger.info("Chat session ended (msg_id=%s)", msg.msg_id)

        user_text = extract_user_text(msg.content)
        if not user_text:
            return

        # 3. Notes tool first, then Nebius Token Factory on a background thread.
        reply_text = await handle_user_query(user_text, sender=sender, use_nebius=True)

        # 4. Reply.
        await ctx.send(
            sender,
            ChatMessage(
                timestamp=datetime.now(timezone.utc),
                msg_id=uuid4(),
                content=[TextContent(type="text", text=reply_text)],
            ),
        )

    @chat_proto.on_message(ChatAcknowledgement)
    async def on_ack(ctx: Context, sender: str, msg: ChatAcknowledgement):
        ctx.logger.debug("Ack for %s", msg.acknowledged_msg_id)

    agent.include(chat_proto, publish_manifest=True)
    return agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Merry Shipmas Handy Notes Fetch.ai adapter")
    parser.add_argument(
        "--local-test",
        type=str,
        default=None,
        help="Run one query offline (no uAgents, no Nebius) and print the structured reply.",
    )
    parser.add_argument(
        "--with-nebius",
        action="store_true",
        help="With --local-test, also call the configured Nebius backend. Uses your API key.",
    )
    parser.add_argument(
        "--nebius-status",
        action="store_true",
        help="Print whether the Nebius backend is configured. Does not call the API or print the key.",
    )
    args = parser.parse_args()

    if args.nebius_status:
        print(describe_llm_config())
        return

    if args.local_test is not None:
        print(asyncio.run(handle_user_query(args.local_test, use_nebius=args.with_nebius)))
        return

    agent = create_uagent()
    print(f"Starting Fetch.ai agent: {agent.name}")
    print(f"Agentverse address: {agent.address}")
    print(f"Agentverse profile: https://agentverse.ai/agents/details/{agent.address}/profile")
    print(f"Nebius backend: {describe_llm_config()}")
    agent.run()


if __name__ == "__main__":
    main()
