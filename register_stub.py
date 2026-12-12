"""Agentverse registration helper for the Handy Notes agent.

Prints your agent1q... address, canonical Agentverse profile URL, and readiness
checks. Real identifiers are left blank until you set AGENT_SEED yourself.
"""

from __future__ import annotations

import os
from urllib.parse import quote

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from agent_adapter import is_placeholder_seed
from llm_client import describe_llm_config
from notes_engine import ENGINE_NAME


def get_agent_address() -> str:
    seed = os.getenv("AGENT_SEED", "").strip()
    if is_placeholder_seed(seed):
        return "(set a unique AGENT_SEED in .env first)"
    name = os.getenv("AGENT_NAME", "notes-transcriber-synthesizer")
    try:
        from uagents import Agent

        agent = Agent(name=name, seed=seed)
        return str(agent.address)
    except ImportError:
        return "(install requirements.txt to derive your live agent1q... address)"


def main() -> None:
    seed = os.getenv("AGENT_SEED", "").strip()
    handle = os.getenv("NEXT_PUBLIC_FETCH_HANDLE", "").strip().lstrip("@")
    address = get_agent_address()
    has_live = address.startswith("agent1")
    profile_url = (
        f"https://agentverse.ai/agents/details/{address}/profile"
        if has_live
        else "(derived once AGENT_SEED is set and requirements.txt is installed)"
    )

    print("=== Fetch.ai Registration Card ===")
    print(f"Agent name:         {os.getenv('AGENT_NAME', 'notes-transcriber-synthesizer')}")
    print(f"Engine:             {ENGINE_NAME}")
    print(f"Nebius backend:     {describe_llm_config()}")
    print(f"Agentverse address: {address}")
    print(f"Public profile URL: {profile_url}")
    if handle and handle != "your-agent-handle":
        print(f"ASI:One handle:     @{handle} (claim on Agentverse first)")
        print(f"Direct ASI:One URL: https://asi1.ai/ai/{quote(handle, safe='')}")
    else:
        print("ASI:One handle:     (claim a handle on Agentverse, then set NEXT_PUBLIC_FETCH_HANDLE)")
        print("Direct ASI:One URL: (blank until a handle is claimed)")
    print("")
    print("Next steps (3 minutes):")
    print("1. Run `python3 agent_adapter.py` and open the Agent Inspector URL printed in your terminal.")
    print("2. Click Connect -> Mailbox in Agentverse and add a profile README/description.")
    print("3. Test via the Inspector or https://asi1.ai and confirm a <20s reply.")
    print("4. Paste your Agentverse public profile URL into https://app.merryshipmas.com/ms/build.")


if __name__ == "__main__":
    main()
