# Vera Bot — magicpin AI Challenge Submission

## Quick Deploy (Render / Railway / Fly.io)

```bash
pip install -r requirements.txt
ANTHROPIC_API_KEY=sk-ant-... uvicorn bot:app --host 0.0.0.0 --port 8080
```

Your public URL is then: `https://<your-host>/`

## Endpoints Implemented

| Method | Path | Purpose |
|--------|------|---------|
| GET | /v1/healthz | Liveness probe |
| GET | /v1/metadata | Bot identity |
| POST | /v1/context | Receive context pushes |
| POST | /v1/tick | Periodic wake-up / compose |
| POST | /v1/reply | Handle merchant/customer replies |
| POST | /v1/teardown | Wipe state (optional, end-of-test) |

## Architecture

- **Model**: `claude-sonnet-4-20250514` at temperature=0
- **In-memory state**: contexts dict + conversations dict + sent_keys set
- **Composer**: single Claude call per message with all 4 context layers injected as structured JSON
- **Auto-reply detection**: if merchant sends identical message 3+ times → graceful exit
- **Suppression**: tracks suppression_key to avoid duplicate sends
- **Trigger expiry**: skips expired triggers based on `expires_at`
- **Context versioning**: idempotent by `(scope, context_id, version)`; stale versions return 409

## Environment Variables

| Var | Required | Description |
|-----|----------|-------------|
| ANTHROPIC_API_KEY | Yes | Your Anthropic API key |
| PORT | No | Defaults to 8080 |

## Deploy to Render (Free Tier)

1. Push this folder to a GitHub repo
2. Create a new Render Web Service pointing to it
3. Set `ANTHROPIC_API_KEY` in environment variables
4. Start command: `uvicorn bot:app --host 0.0.0.0 --port $PORT`
5. Submit your Render URL to the challenge portal

## Local Testing with judge_simulator.py

```bash
# Terminal 1 — run the bot
ANTHROPIC_API_KEY=sk-ant-... uvicorn bot:app --port 8080

# Terminal 2 — run the judge simulator
export BOT_URL=http://localhost:8080
python judge_simulator.py
```
