"""Offline tests for the Handy Notes Transcriber & Synthesizer.

Runs with pytest (already available) or plain ``python3 test_notes_engine.py``.
No network, no credentials: every fixture is synthetic and every result is
deterministic.
"""

from __future__ import annotations

import asyncio

from agent_adapter import ENGINE_NAME as ADAPTER_ENGINE
from agent_adapter import handle_user_query, run_specialist_task
from notes_engine import ENGINE_NAME, analyze_note
from sample_data import SAMPLE_NOTES


def _raw(key: str) -> str:
    return SAMPLE_NOTES[key]["raw"]


# --------------------------------------------------------------------------- #
# Success case
# --------------------------------------------------------------------------- #
def test_success_produces_action_plan():
    result = analyze_note(_raw("sprint-groceries"), note_id="sprint")

    assert result["mode"] == "action_plan"
    assert result["simulated"] is True
    assert result["engine"] == ENGINE_NAME
    assert result["confidence"] >= 0.5
    assert result["alternate"] is None

    texts = [a["text"] for a in result["action_items"]]
    assert "milk 2 gal" in texts
    assert "eggs (1 doz)" in texts

    # Due-date extraction on the 'thurs' / 'fri 10am' lines.
    by_text = {a["text"]: a["due"] for a in result["action_items"]}
    assert by_text["pick up dry cleaning thurs"] == "Thursday"
    assert by_text["call dr. lee re: bp checkup fri 10am"] == "Friday 10am"

    # Keyword tagging is deterministic.
    assert "groceries" in result["tags"]
    assert "health" in result["tags"]


def test_ocr_noise_is_cleaned_in_transcription():
    result = analyze_note(_raw("sprint-groceries"))
    assert "coffee beans" in result["transcription"]
    assert "c0ffee" not in result["transcription"]


# --------------------------------------------------------------------------- #
# Changed input changes the result
# --------------------------------------------------------------------------- #
def test_changed_input_changes_output():
    base = analyze_note(_raw("sprint-groceries"))
    changed = analyze_note(_raw("sprint-groceries") + "- water the plants")

    base_texts = [a["text"] for a in base["action_items"]]
    changed_texts = [a["text"] for a in changed["action_items"]]

    assert "water the plants" not in base_texts
    assert "water the plants" in changed_texts
    assert len(changed["action_items"]) == len(base["action_items"]) + 1


def test_deterministic_repeat():
    raw = _raw("meeting-scratch")
    assert analyze_note(raw) == analyze_note(raw)


# --------------------------------------------------------------------------- #
# Failure cases -> labelled alternate results
# --------------------------------------------------------------------------- #
def test_failure_empty_input():
    result = analyze_note("   ")
    assert result["mode"] == "empty"
    assert result["alternate"] is not None
    assert result["alternate"]["mode"] == "needs_review"
    assert result["action_items"] == []


def test_failure_low_confidence_scan():
    result = analyze_note(_raw("noisy-scan"))
    assert result["mode"] == "needs_review"
    assert result["confidence"] < 0.5
    assert result["alternate"] is not None
    assert result["alternate"]["mode"] == "needs_review"


def test_first_choice_fails_returns_summary_alternate():
    # No bullets / imperative lines -> primary action plan impossible.
    result = analyze_note(_raw("ideas-only"))
    assert result["mode"] == "summary"
    assert result["action_items"] == []
    assert result["key_points"]
    assert result["alternate"]["mode"] == "action_plan"


# --------------------------------------------------------------------------- #
# Fetch.ai adapter handler runs offline and well under the deadline
# --------------------------------------------------------------------------- #
def test_adapter_local_handler_offline():
    import time

    started = time.perf_counter()
    reply = asyncio.run(handle_user_query(_raw("sprint-groceries"), sender="test"))
    elapsed = time.perf_counter() - started

    assert elapsed < 5.0  # far under the 15s SLA and the 20s target
    assert "Action items" in reply
    assert "SIMULATED" in reply
    assert ADAPTER_ENGINE == ENGINE_NAME


def test_adapter_empty_message_returns_empty():
    assert asyncio.run(handle_user_query("   ", sender="test")) == ""


def test_adapter_structured_result_has_alternate_on_failure():
    out = asyncio.run(run_specialist_task(_raw("ideas-only")))
    assert out["result"]["alternate"]["mode"] == "action_plan"
    assert "Alternate (action_plan)" in out["text"]


# --------------------------------------------------------------------------- #
# Browser demo smoke test
# --------------------------------------------------------------------------- #
def test_demo_routes_render():
    from app import app

    client = app.test_client()

    page = client.get("/")
    assert page.status_code == 200
    assert b"Simulated" in page.data
    assert b"Transcribe" in page.data

    posted = client.post("/", data={"note": "- buy milk\n- call dr. lee fri 10am"})
    assert posted.status_code == 200
    assert b"action_plan" in posted.data

    api = client.post("/api/analyze", json={"note": "just some ideas, no actions"})
    assert api.status_code == 200
    payload = api.get_json()
    assert payload["mode"] == "summary"
    assert payload["alternate"]["mode"] == "action_plan"


if __name__ == "__main__":
    # Minimal runner so `python3 test_notes_engine.py` works without pytest.
    import sys
    import traceback

    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception:
            failures += 1
            print(f"FAIL {test.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)
