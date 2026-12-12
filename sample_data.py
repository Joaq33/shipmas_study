"""Synthetic handwritten-note fixtures.

Every note here is SIMULATED. The raw strings mimic noisy OCR output from a
phone photo of a handwritten page, so the deterministic engine can be tested
fully offline with no camera, OCR service or external account.
"""

SAMPLE_NOTES = {
    "sprint-groceries": {
        "title": "Tuesday standup + errands",
        "raw": (
            "Tue standup notes\n"
            "- milk 2 gal\n"
            "- eggs (1 doz)\n"
            "- c0ffee beans!!\n"
            "- pick up dry cleaning thurs\n"
            "call dr. lee re: bp checkup fri 10am\n"
            "remember: send sprint recap to client\n"
        ),
    },
    "meeting-scratch": {
        "title": "Q1 planning scratchpad",
        "raw": (
            "Ideas for Q1\n"
            "- ship notes transcriber demo\n"
            "- ask Priya about ASI:One listing\n"
            "customers keep asking for offline mode\n"
            "- book meeting room fri\n"
            "maybe add tags + due dates\n"
        ),
    },
    "ideas-only": {
        "title": "Onboarding thoughts",
        "raw": (
            "Thoughts on onboarding\n"
            "simplify the first screen\n"
            "people want fewer steps\n"
            "maybe a sample note preloaded\n"
            "the tone should feel calm\n"
        ),
    },
    "noisy-scan": {
        "title": "Bad photo re-scan",
        "raw": (
            "meet|ng ~ notes |||\n"
            "c0ffee rnilk 2 gal 1Oam\n"
            "f1x the deck ???\n"
            "p1ck up dry cleaning |||\n"
        ),
    },
}

DEFAULT_SAMPLE_KEY = "sprint-groceries"
DEFAULT_SAMPLE_RAW = SAMPLE_NOTES[DEFAULT_SAMPLE_KEY]["raw"]


def get_sample(key: str) -> dict:
    """Return a sample note by key, falling back to the default sample."""
    return SAMPLE_NOTES.get(key, SAMPLE_NOTES[DEFAULT_SAMPLE_KEY])
