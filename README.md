# Handy Notes — Transcriber & Synthesizer (Merry Shipmas)

An ASI:One specialist that turns messy, OCR-style handwritten notes into a clean
**transcription** plus a structured **action plan** — and returns a labelled
**alternate** (key-ideas summary / re-scan request) when the primary result does
not apply. Built as a small local-first Fetch.ai project for NERDCONF's Merry
Shipmas.

> **Everything here is SIMULATED and offline.** Notes are synthetic fixtures, the
> "OCR" is deterministic text cleanup, and no external service, account or
> credential is used.

## One-line example prompt

> Turn my handwritten note into a clean transcription and an action plan: "Tue — milk 2 gal, eggs, pick up dry cleaning thurs, call dr. lee fri 10am".

## Run the browser demo (single command)

```bash
python3 app.py        # then open http://127.0.0.1:8000
```

- Editable example is pre-filled (try the sample links to switch notes).
- The result appears inline: mode, confidence, transcription, action items with
  due dates, key points, tags, and the alternate when the first choice fails.
- No login, no network. `PORT=8000` (or any port) via env var.

## Run the offline tests

```bash
python3 -m pytest -q          # or: python3 test_notes_engine.py
```

Covers success, changed input, and failure cases, plus the agent handler and the
Flask routes. All run with no network or keys.

## Run the Fetch.ai adapter offline (no uAgents required)

```bash
python3 agent_adapter.py --local-test "Tue standup
- milk 2 gal
- pick up dry cleaning thurs
call dr. lee re: bp checkup fri 10am"

python3 agent_adapter.py --nebius-status
```

`--local-test` stays offline. The live `python3 agent_adapter.py` process is what
calls Nebius in the background, after you put `NEBIUS_API_KEY` and
`NEBIUS_MODEL_ID` in `.env`. `--with-nebius` opts a local test into that call
and will use your key.

## Vision: read the actual photo (Nebius Token Factory)

`vision_notes.py` turns a real photo (URL, local file, data URI, or base64) into
the same transcription + action plan, using a Nebius multimodal model.

```bash
export NEBIUS_API_KEY=...                              # your key, never committed
export NEBIUS_VISION_MODEL=zai-org/GLM-5.3-Flash       # optional (default)
python3 vision_notes.py --image path/to/note.jpg

python3 vision_notes.py --serve --port 8080            # tiny web form for hosting
curl -s localhost:8080/health                          # {"ready": false, ...} without a key
```

**Managed runtimes (Shelled, Docker, PaaS) do not allow `export`.** Set the key
in the project's **Environment / Secrets** panel if one exists. If the editor
also refuses dotfiles, create a plain-named file instead — the app looks for, in
order: `NEBIUS_API_KEY` env var → `NEBIUS_API_KEY_FILE` (mounted secret file) →
`.env` → `secrets.env` → `nebius.env` → `config.env` → `env.txt` → `env`.
Plain-named files never override the env var or `.env`.

- **There is no $0 vision model on Token Factory.** Every active `image2text`
  model is paid; the free part is the ~$1 trial credit. Cheapest active vision
  model is `zai-org/GLM-5.3-Flash` ($0.15 / $0.50 per 1M tokens). Alternatives:
  `nvidia/Nemotron-3.5-Super-VL`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`.
- The API key stays server-side; the browser form never sees it.
- Without a key the script returns a labelled `local-stub` message and makes no
  network call (the same offline contract as the rest of the repo).

### Hosting on Shelled (import path)

Shelled's Site Builder MCP builds into **your** workspace at `app.shelled.ai`
and needs a device-code login, so the final deploy click is yours. Fastest path:

1. Push this repo to GitHub (or any Git URL Shelled's import accepts).
2. In https://app.shelled.ai/cloud → **Import existing project** → pick this repo.
3. Open the project's **Environment / Secrets** settings and add `NEBIUS_API_KEY`
   (and, if you like, `NEBIUS_VISION_MODEL=zai-org/GLM-5.3-Flash`). Do **not**
   type `export ...` in the runtime terminal — it is a restricted command.
   If the panel is unavailable, create `secrets.env` (plain name, no leading
   dot) at the project root with `NEBIUS_API_KEY=...`; if the editor blocks
   dotfiles this still works. Or set `NEBIUS_API_KEY_FILE` to a mounted secret.
4. Start command: `python3 vision_notes.py --serve --port $PORT` — or `./start.sh`.
   The bundled `Dockerfile` also works if Shelled builds containers.
5. Verify the live app: `curl https://<your-app>/health` → `"ready": true`, then
   open `/` and upload a note photo.

If you prefer the Site Builder MCP instead: Node 18+, `node verify.mjs` →
`node configure.mjs` → `auth start` (approve the device code) →
`auth poll --device-code <code>` → ask it to host the form.

## Assumptions

- "Handwritten notes" are delivered as **text** (what an OCR step would produce).
  Real camera/OCR capture is intentionally out of scope for this offline demo.
- The stack is **Python 3.9 + Flask** (already present locally). The Fetch.ai
  adapter mirrors the official `fetch-agent` starter: the deterministic notes
  tool always runs, and Nebius Token Factory is called on a **background thread**
  when `NEBIUS_API_KEY` and `NEBIUS_MODEL_ID` are set. `uagents` is imported
  lazily so the repo runs without it.
- The "alternate" is the fallback the agent returns when the first choice (an
  action plan) is not possible — e.g. no checklist items, low OCR confidence, or
  empty input.

## How it works

```
notes_engine.analyze_note(raw)  ->  {transcription, action_items, key_points,
                                     tags, confidence, mode, alternate, simulated}
        ^                                   ^
        |                                   |
   sample_data.py (fixtures)          app.py (browser demo)
                                      agent_adapter.py (Fetch.ai/ASI:One)
                                          |
                                          +-- llm_client.complete_sync()
                                              on a worker thread
                                              (Nebius Token Factory, if configured)
```

The live chat handler acknowledges first, then runs the notes tool, then
`complete_in_background()` (`asyncio.to_thread`). A Nebius timeout or HTTP
error keeps the deterministic plan and labels it as the alternate. With the
keys blank, the agent never opens a connection.

Modes: `action_plan` (primary success) · `summary` (no actions → alternate) ·
`needs_review` (confidence < 0.5) · `empty`.

## Files

| File | Purpose |
| --- | --- |
| `notes_engine.py` | Deterministic transcribe + synthesize tool (the real tool) |
| `sample_data.py` | Synthetic OCR-style note fixtures |
| `app.py` + `templates/index.html` | Browser demo (single run command, no login) |
| `agent_adapter.py` | Fetch.ai / Agentverse Chat Protocol adapter (offline-capable) |
| `llm_client.py` | Nebius Token Factory client (background thread; no-op without keys) |
| `vision_client.py` | Nebius vision client: image → transcription + action plan |
| `vision_notes.py` | CLI + `--serve` form for hosting the vision path |
| `test_vision_client.py` | Offline vision tests (fake transport, no key) |
| `Dockerfile` + `start.sh` | Container/start command for Shelled or any host |
| `fetch_users_ping.py` | Opt-in Merry Shipmas telemetry (no-op unless creds set) |
| `register_stub.py` | Prints agent address, profile URL, readiness |
| `test_notes_engine.py` | Offline tests |
| `.env.example` | Copy to `.env`; keys stay private and are git-ignored |

## Fetch.ai / Agentverse registration

Real identifiers below are **left blank on purpose** — fill them only after you
register your own agent.

1. **Install and seed** (keep the seed secret, never commit `.env`):
   ```bash
   python3 -m pip install -r requirements.txt
   cp .env.example .env
   python3 -c "import secrets; print(secrets.token_hex(24))"   # paste into AGENT_SEED
   ```
2. **Start the agent** and copy the printed address / profile URL:
   ```bash
   python3 agent_adapter.py
   ```
   - Agentverse address: `agent1q...` *(blank until you run it)*
   - Public profile URL: `https://agentverse.ai/agents/details/<agent-address>/profile` *(blank)*
   - Direct ASI:One link: `https://asi1.ai/ai/<your-handle>` *(blank until handle claimed)*
3. **Connect Mailbox**: in the Agent Inspector click **Connect → Mailbox** and
   enable the Chat Protocol. Add a profile README/description so ASI:One indexes it.
4. **Claim a handle** on Agentverse (optional) and set `NEXT_PUBLIC_FETCH_HANDLE`.

### How to connect `fetch_users_ping.py`

Telemetry is **opt-in and OFF by default** (no external actions in this build).

1. In `agent_adapter.py`, the handler already exposes `track_usage` but defaults to
   `False`. To enable, edit the Chat Protocol handler call to
   `handle_user_query(user_text, sender=sender, track_usage=True)`.
2. In `.env`, set `MS_PROJECT_ID` and `MS_INGEST_KEY` (copied from
   https://app.merryshipmas.com/ms/build → *Connect your app*).
3. `fetch_users_ping.track_shipmas_user(sender)` then hashes the sender and posts
   a non-blocking ping. With the vars blank it is a safe no-op.

## Test results

- `python3 -m pytest -q` → **24 passed** (notes engine, adapter handler, Flask
  demo, Nebius background backend, and the vision client's request/stub/error
  paths).
- `python3 agent_adapter.py --local-test "..."` → structured reply, confidence
  0.99, 4 action items, due dates extracted, `< 1s`.
- `curl http://127.0.0.1:8123/` → `200`; `POST /api/analyze` → `summary` mode with
  `action_plan` alternate.

## What remains unverified

- **Live Agentverse / ASI:One run**: `uagents` is not installed here, so the real
  mailbox round-trip (ack + `<20s` reply) was not exercised end-to-end.
- **Live Nebius Token Factory call**: the background client is scaffolded and
  tested with a fake transport. No API key is stored here, so no live completion
  was sent.
- **Live vision call / Shelled hosting**: `vision_client.py` is tested with a
  fake transport, but no real image was sent (no key). Deploying to Shelled needs
  your device-code login; nothing is published from here.
- **Real OCR / camera capture**: the demo consumes OCR-style text only.
- **Merry Shipmas `ms_next_step`**: the MCP server is configured in this T3 Code
  project but its tools never loaded into the chat, so it could not be called.
- **Telemetry**: not enabled (no project keys), so delivery is untested by design.

## What you need to do next

1. `python3 -m pip install -r requirements.txt` to pull `uagents`.
2. `cp .env.example .env`, set a unique `AGENT_SEED`, plus `NEBIUS_API_KEY` and
   `NEBIUS_MODEL_ID` from the Token Factory catalog. `python3 agent_adapter.py --nebius-status`
   confirms the backend without printing the key. Then `python3 register_stub.py`
   for your real `agent1q...` address and profile URL.
3. `python3 agent_adapter.py`, connect Mailbox + Chat Protocol in the Inspector,
   and test a query in the Inspector or on https://asi1.ai.
4. Paste your public profile URL into https://app.merryshipmas.com/ms/build.
5. If you want usage counts, enable `track_usage=True` and set
   `MS_PROJECT_ID` / `MS_INGEST_KEY`.

## 30-second judge walkthrough

1. `python3 app.py` → open http://127.0.0.1:8000 (no login).
2. The example note is editable; click **Transcribe & synthesize**.
3. See the **transcription**, **4 action items** with extracted due dates
   (Thu/Fri 10am), **tags**, and confidence — all marked **SIMULATED**.
4. Clear the text or load the "Onboarding thoughts" sample → the agent returns a
   **summary** with an **action_plan alternate** (first-choice fallback).
5. Optional: `python3 agent_adapter.py --local-test "..."` shows the same result
   as the ASI:One specialist would reply.

## Privacy & safety

- No deploy, publish, accounts, payments, or external actions.
- No real credentials; `.env` and key material are git-ignored.
- Agent seeds are never printed by the adapter and stay in `.env`.
