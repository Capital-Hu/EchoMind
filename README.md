# EchoMind

**English** · [简体中文](README.zh-CN.md)

A multi-agent AI customer support system with persistent conversation memory, and real tool execution. Built with FastAPI, LangGraph, Redis, ChromaDB, and the MCP Python SDK.

## What it does

- **Runs a real multi-agent loop**: a concierge agent talks to the user and delegates self-contained tasks to an investigator (orders, customers, products) and a researcher (knowledge base). Sub-agents run in parallel with isolated context and read-only tools.
- **Gates writes with a reviewer**: returns and human handoffs are checked by a reviewer agent against the dialogue and data before they execute. A handoff needs the user's request or consent; rejections go back to the concierge.
- **Loads Skills on demand**: each role sees a catalog of Markdown Skills and loads full rules through a `load_skill` tool.
- **Remembers context** through Redis working memory, ChromaDB conversation summaries and user profiles, and SQLite problem records.
- **Calls tools** through a standard MCP host/server setup: servers are registered in `config/mcp.json` and their tools are discovered with `tools/list`; host-side permissions decide which agent can use which tool, and write tools pass a deterministic hook and a reviewer before they run.
- **Searches knowledge** with query rewriting, vector and BM25 retrieval, RRF fusion, and LLM reranking.
- **Resumes conversations** from LangGraph SQLite checkpoints, with request IDs for retries and recorded tool traces.
- **Evaluates retail tasks** using a pinned official τ²-bench version, with a web interface for runs, progress, and results.

```text
HTTP /chat or CLI
  → LangGraph workflow: memory → problem record → agents → save
  → concierge ─ delegate ─▶ investigator / researcher (parallel, read-only)
       └─ write tool ─▶ hook ─▶ reviewer ─▶ business MCP server → business SQLite
  → Reply, agent runs, tool traces, memory updates, and checkpoints
```

## Quick start

You need Docker with Docker Compose and credentials for an Anthropic-compatible model API. Run these commands from the repository root.

```bash
cp .env.example .env
```

Edit `.env`. The following configuration uses DeepSeek to match the bundled evaluation page defaults; replace the key and model placeholders with values available to your account:

```env
ANTHROPIC_API_KEY=your_deepseek_api_key
ANTHROPIC_BASE_URL=https://api.deepseek.com/anthropic
ANTHROPIC_MODEL=your_deepseek_model
```

The main application also supports the official Anthropic API: omit `ANTHROPIC_BASE_URL` and use your Anthropic key and model. The evaluation page requires an explicit `ANTHROPIC_MODEL` and defaults its user/Judge models to DeepSeek; other providers need separate evaluation configuration. See the [configuration guide (Chinese)](docs/guide.zh-CN.md#section-2).

```bash
docker compose up -d --build
curl http://localhost:8000/health
```

Compose starts the application, τ evaluation service, Redis, ChromaDB, Prometheus, and Nginx. The initial build also downloads model assets and the pinned benchmark source.

| Entry point | Purpose |
| --- | --- |
| [API docs](http://localhost:8000/docs) | Explore and call the HTTP endpoints |
| [Evaluation](http://localhost:8000/eval) | Run official retail tasks and inspect results |
| [Prometheus](http://localhost:9090) | Inspect metrics |

## Try it

Send a message:

```bash
curl -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"How can I check my order?","user_id":"u1001","conv_id":"demo-chat","client_request_id":"message-1"}'
```

`POST /chat/stream` takes the same body and streams Server-Sent Events: workflow stages, agent and tool start/end, reviewer decisions, the concierge's reply as text deltas, then the full response in a final `done` event.

Keep `user_id` and `conv_id` for follow-up messages. Use a new `client_request_id` for each new message, and reuse it when retrying that same message. Responses include the reply, the agent runs (who delegated what, reviewer decisions), token usage, workflow progress, and tool traces.

Upload sample knowledge:

```bash
curl -X POST http://localhost:8000/knowledge/upload \
  -F 'file=@fixtures/knowledge/sample_knowledge.json'
```

Or start an interactive CLI:

```bash
docker compose run --rm echomind python api/main.py --cli
```

## Evaluation

Open [the evaluation page](http://localhost:8000/eval), choose a task set and repeat count, then start a run. Use `train` for integration checks and `test` for benchmark runs. Results are stored in `data/eval/tau/<run-id>/`.

To generate a plan without calling models:

```bash
docker compose build evaluation
docker compose run --rm evaluation --split test --plan-only
```

The standalone CLI requires separate provider credentials for its user simulator and Judge; it does not automatically reuse the main application's key. See the [evaluation guide (Chinese)](evaluation/README.md) for configuration, scoring, tests, and recorded integration runs. A single-trial run of the 40 official test tasks passed 36 (pass^1 = 0.90) with `deepseek-flash` as system, user simulator, and Judge; the guide records the run directories and failed tasks.

## Documentation

Detailed guides are currently in Chinese.

| Guide | Contents |
| --- | --- |
| [Usage guide](docs/guide.zh-CN.md) | Deployment, API reference, knowledge import, memory inspection, monitoring, and troubleshooting |
| [Evaluation guide](evaluation/README.md) | τ²-bench setup, credentials, scoring, artifacts, and tests |
| [Skills guide](skills/README.md) | Business instructions and hot reload |

## Current scope

The repository provides HTTP APIs, a CLI, and an evaluation page; it does not include a standalone chat UI. Business tools persist changes to a local SQLite demo database with fictional orders. Payments and live human handoffs are not connected.

The HTTP API has no account authentication, and conversation locks are local to one application process. The current deployment is intended for a single application instance.
