"""Merry Shipmas — Handy Notes Transcriber & Synthesizer (browser demo).

Run it with a single command:

    python3 app.py

Then open http://127.0.0.1:8000 . No login, no network, no credentials: the note
is processed by the local deterministic engine in ``notes_engine.py``. Results
are SIMULATED (offscreen sample notes), and clearly labelled as such.
"""

from __future__ import annotations

import os

from flask import Flask, jsonify, render_template, request

from notes_engine import ENGINE_NAME, analyze_note
from sample_data import DEFAULT_SAMPLE_RAW, SAMPLE_NOTES

app = Flask(__name__)


@app.get("/")
def index():
    sample_key = request.args.get("sample", "sprint-groceries")
    note_text = request.args.get("note")
    if note_text is None:
        note_text = SAMPLE_NOTES.get(sample_key, {}).get("raw", DEFAULT_SAMPLE_RAW)
    return render_template(
        "index.html",
        note_text=note_text,
        result=None,
        engine=ENGINE_NAME,
        samples={k: v["title"] for k, v in SAMPLE_NOTES.items()},
        active_sample=sample_key,
    )


@app.post("/")
def analyze_form():
    note_text = request.form.get("note", "")
    result = analyze_note(note_text, note_id=request.form.get("note_id") or None)
    return render_template(
        "index.html",
        note_text=note_text,
        result=result,
        engine=ENGINE_NAME,
        samples={k: v["title"] for k, v in SAMPLE_NOTES.items()},
        active_sample=request.form.get("sample", ""),
    )


@app.route("/api/analyze", methods=["GET", "POST"])
def api_analyze():
    if request.method == "POST":
        if request.is_json:
            payload = request.get_json(silent=True) or {}
            note_text = payload.get("note", "")
            note_id = payload.get("note_id")
        else:
            note_text = request.form.get("note", "")
            note_id = request.form.get("note_id")
    else:
        note_text = request.args.get("note", "")
        note_id = request.args.get("note_id")
    return jsonify(analyze_note(note_text, note_id=note_id))


def main() -> None:
    port = int(os.getenv("PORT", "8000"))
    print(f"Merry Shipmas notes demo running at http://127.0.0.1:{port}")
    print("Open the URL above. No login. Results are SIMULATED.")
    app.run(host="127.0.0.1", port=port, debug=False)


if __name__ == "__main__":
    main()
