# mcp-tool-broker

Answers plant questions by calling predefined Factigent APIs. Guardrails → find candidate
APIs in the catalogue → LLM picks an API and fills parameters → schema validation → call the
API through an MCP server → answer.

Only GET operations are exposed as tools by default (`OPENAPI_ALLOWED_METHODS`), so the LLM
can read data but never train, delete or start jobs.

## Run locally

Five pieces: the broker store (Postgres + pgvector), one MCP server per API source, the
tool sync, the tool embeddings, and the broker itself (CLI or HTTP API).

### 1. One-time setup

Needs Python 3.11+ and Docker.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Guardrails uses validators from the Guardrails Hub, which needs a free token from
https://hub.guardrailsai.com/keys:

```bash
guardrails configure
guardrails hub install hub://guardrails/detect_jailbreak hub://guardrails/detect_pii \
  hub://guardrails/restricttotopic hub://guardrails/secrets_present hub://guardrails/toxic_language
```

Create `.env` from the example and set `LLM_API_KEY`:

```bash
cp .env.example .env
```

### 2. Broker store

```bash
docker compose up -d
docker exec -i factigent_pgvector psql -U factigent_app -d factigent_chatbot < scripts/init_db.sql
```

### 3. MCP server for each API source (keep it running, terminal 1)

```bash
source .venv/bin/activate
cd src
OPENAPI_SOURCE_NAME=predictive_maintenance MCP_PORT=8001 python -m mcp_broker.mcp_server
```

It reads `OPENAPI_SOURCES_JSON` from `.env` and prints how many operations it exposes.
Each extra source gets its own name, its own port, and an entry in `MCP_SERVERS_JSON`.

### 4. Load the tool catalogue (terminal 2; re-run whenever an API changes)

```bash
source .venv/bin/activate
cd src
python -m mcp_broker.sync_tools
python -m mcp_broker.embed_tools
```

### 5. Ask questions

Interactive CLI:

```bash
python -m mcp_broker.cli
```

The CLI is the only entry point that runs the full flow today. The HTTP API
(`uvicorn mcp_broker.api:app`, `POST /v1/chat` with an `X-User-Id` header) runs guardrails and
saves the conversation, but still returns a placeholder answer: the tool loop in `cli.py` has
not been wired into it yet.

## Questions to test with (predictive-maintenance API)

| Question | Expected tool |
|---|---|
| How many machines are there? | `/dashboard/machine-count` |
| List all machines | `/dashboard/machine-names` |
| How many healthy, warning and critical machines are there? | `/dashboard/summary` |
| Which machines are most at risk? | `/dashboard/top-risky-machines` |
| Show the latest alarms for Capsule_Polishing | `/dashboard/live-alarms` |
| Show the health trend of Capsule_Filling last week | `/dashboard/health-trend` |

## Checking what happened

```bash
docker exec -it factigent_pgvector psql -U factigent_app -d factigent_chatbot
```

```sql
SELECT server_name, COUNT(*), COUNT(embedding) FROM mcp_tools GROUP BY 1;
SELECT role, LEFT(content, 120), created_at FROM conversation_messages ORDER BY id DESC LIMIT 10;
```
