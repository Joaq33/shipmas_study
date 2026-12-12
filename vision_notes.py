"""Handy Notes Vision: a portable script that reads handwritten notes with a
Nebius Token Factory multimodal model.

CLI:

    export NEBIUS_API_KEY=...            # never commit this
    export NEBIUS_VISION_MODEL=zai-org/GLM-5.3-Flash   # optional, cheapest default
    python3 vision_notes.py --image path/to/note.jpg
    python3 vision_notes.py --image https://example.com/note.png

Serve (for hosting, e.g. behind Shelled's preview):

    python3 vision_notes.py --serve --port 8080

This file keeps the API key server-side. The browser form posts an image URL or
a data URI to /api/vision; the key never reaches the page.
"""

from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

from vision_client import (
    describe_vision_config,
    load_env_file,
    load_env_files,
    transcribe_note,
    vision_ready,
)

_MAX_BODY = 12 * 1024 * 1024
_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Handy Notes Vision</title>
<style>
  :root { color-scheme: light dark; }
  body { font-family: system-ui, sans-serif; max-width: 46rem; margin: 3rem auto; padding: 0 1rem; line-height: 1.5; }
  h1 { font-size: 1.5rem; }
  textarea, input[type=url] { width: 100%; padding: .5rem; font: inherit; }
  button { padding: .55rem 1rem; font: inherit; cursor: pointer; }
  pre { white-space: pre-wrap; background: #8881; padding: 1rem; border-radius: .5rem; }
  .row { margin: 1rem 0; }
  .muted { opacity: .7; font-size: .9rem; }
</style>
</head>
<body>
<h1>Handy Notes Vision</h1>
<p class="muted">Reads a handwritten note with a Nebius Token Factory vision model. The key stays on the server.</p>
<div class="row"><label>Image URL<br><input id="url" type="url" placeholder="https://..."></label></div>
<div class="row"><label>or upload a photo<br><input id="file" type="file" accept="image/*"></label></div>
<div class="row"><label>Prompt<br><textarea id="prompt" rows="2">Transcribe this handwritten note and turn it into an action plan.</textarea></label></div>
<div class="row"><button id="go">Read note</button></div>
<pre id="out" hidden></pre>
<script>
const $ = (id) => document.getElementById(id);
let dataUri = "";
$("file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) { dataUri = ""; return; }
  const reader = new FileReader();
  reader.onload = () => { dataUri = reader.result; };
  reader.readAsDataURL(file);
});
$("go").addEventListener("click", async () => {
  const out = $("out");
  const image = dataUri || $("url").value.trim();
  if (!image) { out.hidden = false; out.textContent = "Add an image URL or upload a photo."; return; }
  out.hidden = false; out.textContent = "Reading...";
  try {
    const res = await fetch("/api/vision", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image, prompt: $("prompt").value })
    });
    const data = await res.json();
    out.textContent = data.text || data.error || "No text returned.";
  } catch (err) {
    out.textContent = "Request failed: " + err;
  }
});
</script>
</body>
</html>
"""


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send(200, _PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if self.path == "/health":
            payload = {"ready": vision_ready(), "config": describe_vision_config()}
            self._send(200, json.dumps(payload).encode("utf-8"), "application/json")
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        if self.path != "/api/vision":
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0 or length > _MAX_BODY:
            self._send(413, b'{"error":"image body missing or too large"}', "application/json")
            return
        try:
            payload: Dict[str, Any] = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError):
            self._send(400, b'{"error":"invalid JSON"}', "application/json")
            return
        image = str(payload.get("image", "")).strip()
        prompt = str(payload.get("prompt", "")).strip() or "Transcribe this handwritten note and turn it into an action plan."
        try:
            result = transcribe_note(image, prompt=prompt)
            status = 200
        except (RuntimeError, ValueError) as exc:
            result = {"error": str(exc)}
            status = 502
        self._send(status, json.dumps(result).encode("utf-8"), "application/json")


def _serve(port: int) -> None:
    server = ThreadingHTTPServer(("0.0.0.0", port), _Handler)
    print(f"Handy Notes Vision on http://127.0.0.1:{port} — {describe_vision_config()}")
    server.serve_forever()


def main() -> None:
    explicit = os.getenv("ENV_FILE", "").strip()
    if explicit:
        load_env_file(explicit)
    load_env_files([Path.cwd(), Path(__file__).resolve().parent])
    parser = argparse.ArgumentParser(description="Read handwritten notes with Nebius Token Factory vision.")
    parser.add_argument("--image", help="Image URL, file path, data URI, or base64 string.")
    parser.add_argument("--prompt", default="Transcribe this handwritten note and turn it into an action plan.")
    parser.add_argument("--serve", action="store_true", help="Run a small HTTP server for hosting.")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8080")))
    args = parser.parse_args()

    if args.serve:
        _serve(args.port)
        return
    if not args.image:
        parser.error("--image is required unless --serve is set")

    result = transcribe_note(args.image, prompt=args.prompt)
    print(result["text"])
    print(f"\n`status: completed | model: {result['model']} | latency: {result['latency_ms']} ms`")


if __name__ == "__main__":
    main()
