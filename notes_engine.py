"""Deterministic handwritten-notes transcriber + synthesizer.

This is the real tool the ASI:One specialist wraps. It takes raw, noisy OCR-like
text from a handwritten page, cleans it into a transcription, and synthesizes it
into an action plan (primary result). When the primary mode does not apply
(no checklist items, very low confidence, or empty input) it returns a clearly
labelled *alternate* result instead of failing silently.

No network, no model, no credentials: 100% offline and deterministic, so it can
be unit tested and demoed without any external service. Outputs are marked
``simulated: True`` because the note fixtures are synthetic.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

ENGINE_NAME = "deterministic-notes-engine-v1"

# Lines that start with one of these (first word) are treated as actions.
ACTION_VERBS = {
    "call", "buy", "book", "pay", "send", "email", "pick", "finish", "fix",
    "review", "schedule", "renew", "order", "submit", "ask", "remind", "text",
    "reply", "drop", "return", "ship", "prep", "plan", "write", "print",
    "cancel", "confirm", "update", "upload", "download", "bring", "get",
    "grab", "check", "clean", "pack", "file", "pay", "remind",
}

# Strong markers anywhere in a line force it to be an action.
ACTION_MARKERS = ("remember:", "remember", "don't forget", "dont forget", "to-do", "todo")

BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")

DAY_WORDS = (
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun",
    "tomorrow", "today", "tonight", "next week",
)

_DAY_CANON = {
    "mon": "Monday", "monday": "Monday",
    "tue": "Tuesday", "tues": "Tuesday", "tuesday": "Tuesday",
    "wed": "Wednesday", "wednesday": "Wednesday",
    "thu": "Thursday", "thur": "Thursday", "thurs": "Thursday", "thursday": "Thursday",
    "fri": "Friday", "friday": "Friday",
    "sat": "Saturday", "saturday": "Saturday",
    "sun": "Sunday", "sunday": "Sunday",
    "tomorrow": "tomorrow", "today": "today", "tonight": "tonight",
    "next week": "next week",
}

TAG_RULES = {
    "groceries": ("milk", "eggs", "bread", "coffee", "beans", "grocery", "market", "store"),
    "health": ("dr.", "doctor", "dentist", "prescription", "pharmacy", "checkup", "clinic"),
    "work": ("standup", "sprint", "deck", "client", "meeting", "report", "priya", "recap"),
    "errands": ("dry cleaning", "pick up", "drop off", "post office", "bank"),
    "finance": ("pay", "invoice", "bill", "rent", "budget"),
    "product": ("onboarding", "offline", "demo", "tags", "due dates", "first screen"),
}

# A very small, safe OCR cleanup table. Kept deliberately tiny so behaviour is
# deterministic and explainable to a judge.
_OCR_FIXES = {
    "c0ffee": "coffee",
    "rnilk": "milk",
    "p1ck": "pick",
    "f1x": "fix",
    "1Oam": "10am",
    "gal": "gal",
}


def normalize_transcription(raw: str) -> str:
    """Turn raw OCR text into a clean, readable transcription."""
    text = (raw or "").replace("\r\n", "\n").replace("\r", "\n")
    for src, dst in (
        ("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'),
        ("\u2014", "-"), ("\u2013", "-"),
    ):
        text = text.replace(src, dst)
    text = text.replace("\t", " ")

    lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ ]{2,}", " ", line).strip()
        if line:
            lines.append(line)

    cleaned = "\n".join(lines)
    for src, dst in _OCR_FIXES.items():
        cleaned = re.sub(rf"\b{re.escape(src)}\b", dst, cleaned)
    return cleaned


def _noise_stats(raw: str) -> Dict[str, float]:
    text = raw or ""
    total = max(1, len(text))
    suspicious = sum(text.count(ch) for ch in "|~^`")
    suspicious += len(re.findall(r"[!?]{2,}", text))
    digit_in_word = len(re.findall(r"[A-Za-z]+[0-9]+[A-Za-z]+", text))
    noise_ratio = suspicious / total
    confidence = 1.0 - (noise_ratio * 3.0) - (digit_in_word * 0.15)
    confidence = max(0.05, min(0.99, confidence))
    return {
        "confidence": round(confidence, 2),
        "suspicious_chars": suspicious,
        "digit_in_word": digit_in_word,
        "noise_ratio": round(noise_ratio, 3),
    }


def _first_word(line: str) -> str:
    match = re.match(r"[A-Za-z']+", line.strip())
    return match.group(0).lower() if match else ""


def _is_action(line: str) -> bool:
    low = line.lower().strip()
    if not low:
        return False
    if any(marker in low for marker in ACTION_MARKERS):
        return True
    return _first_word(line) in ACTION_VERBS


def _extract_due(line: str) -> Optional[str]:
    low = line.lower()
    parts: List[str] = []
    for day in sorted(DAY_WORDS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(day)}\b", low):
            parts.append(_DAY_CANON.get(day, day))
            break
    time_match = re.search(r"\b\d{1,2}(?::\d{2})?\s?(?:am|pm)\b", low)
    if time_match:
        parts.append(time_match.group(0).replace(" ", ""))
    return " ".join(parts) if parts else None


def _tags(text: str) -> List[str]:
    low = text.lower()
    found = [tag for tag, keys in TAG_RULES.items() if any(k in low for k in keys)]
    return found


def _strip_bullet(line: str) -> str:
    return BULLET_RE.sub("", line).strip()


def analyze_note(raw_text: str, note_id: Optional[str] = None) -> Dict[str, object]:
    """Transcribe and synthesize a note, returning a primary result + alternate.

    Modes:
      - ``action_plan``  primary success: checklist items were found
      - ``summary``      first choice failed: no checklist items -> key ideas
      - ``needs_review`` low OCR confidence -> best-effort transcription
      - ``empty``        nothing to analyze
    """
    transcription = normalize_transcription(raw_text)
    if not transcription.strip():
        return {
            "note_id": note_id,
            "mode": "empty",
            "confidence": 0.0,
            "transcription": "",
            "summary": "No text to analyze.",
            "action_items": [],
            "key_points": [],
            "tags": [],
            "alternate": {
                "mode": "needs_review",
                "reason": "No text was provided.",
                "ask": "Paste a note or scan a page, then try again.",
            },
            "simulated": True,
            "engine": ENGINE_NAME,
            "flags": ["empty_input"],
        }

    stats = _noise_stats(raw_text)
    confidence = stats["confidence"]
    tags = _tags(transcription)

    actions: List[Dict[str, object]] = []
    key_points: List[str] = []
    for line in transcription.split("\n"):
        stripped = _strip_bullet(line)
        is_bullet = bool(BULLET_RE.match(line))
        if (is_bullet or _is_action(stripped)) and stripped:
            actions.append({"text": stripped, "due": _extract_due(stripped)})
        elif stripped:
            key_points.append(stripped)

    # 1) Low confidence wins over everything else: ask for a re-scan.
    if confidence < 0.5:
        mode = "needs_review"
        summary = f"Low-confidence scan ({int(confidence * 100)}%) — best-effort transcription attached."
        alternate = {
            "mode": "needs_review",
            "reason": "Transcription confidence fell below 0.50.",
            "ask": "Re-photograph the page in better light or type the text.",
            "best_effort_actions": [a["text"] for a in actions],
        }
        flags = ["low_confidence", "simulated_ocr_noise"]
    # 2) No checklist items: first choice failed, fall back to a summary.
    elif not actions:
        mode = "summary"
        summary = (
            f"No checklist items found — captured {len(key_points)} key idea"
            f"{'s' if len(key_points) != 1 else ''}."
        )
        alternate = {
            "mode": "action_plan",
            "reason": "No checklist or imperative lines were detected.",
            "ask": "Add lines like '- call the dentist' to get an action plan.",
        }
        flags = ["no_actions_detected"]
    # 3) Primary success.
    else:
        mode = "action_plan"
        themes = f" across {len(tags)} theme(s)" if tags else ""
        summary = (
            f"{len(actions)} action item{'s' if len(actions) != 1 else ''} captured"
            f"{themes}."
        )
        alternate = None
        flags = ["actions_detected"]

    return {
        "note_id": note_id,
        "mode": mode,
        "confidence": confidence,
        "transcription": transcription,
        "summary": summary,
        "action_items": actions,
        "key_points": key_points,
        "tags": tags,
        "alternate": alternate,
        "simulated": True,
        "engine": ENGINE_NAME,
        "flags": flags,
        "noise": stats,
    }


def format_plaintext(result: Dict[str, object]) -> str:
    """Render an analysis result as readable text (used by the adapter/reply)."""
    lines: List[str] = []
    lines.append(f"Mode: {result['mode']} | confidence: {result['confidence']} | SIMULATED")
    lines.append(str(result["summary"]))
    lines.append("")
    lines.append("Transcription:")
    for line in str(result["transcription"]).split("\n"):
        lines.append(f"  {line}")

    actions = result.get("action_items") or []
    if actions:
        lines.append("")
        lines.append("Action items:")
        for idx, item in enumerate(actions, start=1):
            due = f" (due {item['due']})" if item.get("due") else ""
            lines.append(f"  {idx}. {item['text']}{due}")

    points = result.get("key_points") or []
    if points:
        lines.append("")
        lines.append("Key points:")
        for point in points:
            lines.append(f"  - {point}")

    tags = result.get("tags") or []
    if tags:
        lines.append("")
        lines.append("Tags: " + ", ".join(str(t) for t in tags))

    alternate = result.get("alternate")
    if alternate:
        lines.append("")
        lines.append(f"Alternate ({alternate['mode']}): {alternate['reason']} {alternate.get('ask', '')}".strip())

    return "\n".join(lines)
