# Kogni·OS

> A from-scratch Python agent framework. No heavy deps, no vector DB.  
> SQLite ships with Python. That's all you need.

[![PyPI](https://img.shields.io/pypi/v/kognios.svg)](https://pypi.org/project/kognios/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/lavkeshdwivedi/kogniOS/blob/main/LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/lavkeshdwivedi/kogniOS/blob/main/CONTRIBUTING.md)
[![Tests](https://github.com/lavkeshdwivedi/kogniOS/actions/workflows/ci.yml/badge.svg)](https://github.com/lavkeshdwivedi/kogniOS/actions)

---

## Why Kogni·OS?

Most agent frameworks are wrappers around wrappers. Kogni·OS is written from scratch so you can **read and understand every line** and extend it without fighting abstractions.

- SQLite FTS5 for RAG (no Chroma, no FAISS, no vector DB)
- ReAct loop in ~800 lines of core code
- Zero heavy dependencies
- Built-in streaming, async, and structured output
- 12 providers: Anthropic, OpenAI, Azure OpenAI, Gemini, Vertex AI, Bedrock, Groq, Mistral, Cohere, Together, xAI, Ollama

---

## Architecture

```
┌─────────────────────────────────────────────┐
│                   Team                       │
│  router_model ──▶ pick agent ──▶ agent.run() │
└───────────────────────┬─────────────────────┘
                        │
          ┌─────────────▼──────────────┐
          │           Agent             │
          │  ┌──────────────────────┐  │
          │  │   ReAct Loop         │  │
          │  │  think → tool → obs  │  │
          │  └──────────┬───────────┘  │
          │             │               │
          │  ┌──────────▼───────────┐  │
          │  │    BaseModel ABC      │  │
          │  │  Anthropic │ OpenAI  │  │
          │  │  Groq      │ Gemini  │  │
          │  └──────────────────────┘  │
          │                            │
          │  ┌──────────────────────┐  │
          │  │   ToolRegistry       │  │  ◀── @tool decorator
          │  │   @tool fns + schema │  │
          │  └──────────────────────┘  │
          │                            │
          │  ┌──────────────────────┐  │
          │  │   Memory             │  │
          │  │  ShortTerm (RAM)     │  │
          │  │  LongTerm  (SQLite)  │  │
          │  └──────────────────────┘  │
          │                            │
          │  ┌──────────────────────┐  │
          │  │   KnowledgeBase      │  │
          │  │  SQLite FTS5 / BM25  │  │  ◀── load(file|url|text)
          │  └──────────────────────┘  │
          └────────────────────────────┘
```

---

## Install

```bash
pip install git+https://github.com/lavkeshdwivedi/kogniOS
```

Or from source (recommended for contributors):

```bash
git clone https://github.com/lavkeshdwivedi/kogniOS
cd kogniOS
pip install -e ".[dev]"
```

Requires **Python ≥ 3.11** and at least one provider key:

| Provider | Env var |
|---|---|
| Anthropic | `ANTHROPIC_API_KEY` |
| OpenAI | `OPENAI_API_KEY` |
| Groq | `GROQ_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| NVIDIA NIM (free) | `NVIDIA_API_KEY` |
| OpenRouter (`:free` models) | `OPENROUTER_API_KEY` |
| Mistral | `MISTRAL_API_KEY` |
| Cohere | `COHERE_API_KEY` |
| AWS Bedrock | `AWS_ACCESS_KEY_ID` + `AWS_SECRET_ACCESS_KEY` |
| xAI (Grok) | `XAI_API_KEY` |
| Ollama | no key (run locally) |

---

## 30-second quickstart

```python
from kognios import Agent, AnthropicModel, tool

@tool
def get_weather(city: str) -> str:
    """Get current weather for a city."""
    return f"22°C and sunny in {city}."

agent = Agent(
    model=AnthropicModel(),
    tools=[get_weather],
    instructions="Be concise.",
)
print(agent.run("What's the weather in Paris?"))
# → "It's 22°C and sunny in Paris."
```

---

## Core primitives

### 1 · Agent + Tools (ReAct loop)

`@tool` reads your type hints to generate an OpenAI-compatible JSON schema automatically.
No decorating, no YAML, no config files.

```python
from kognios import Agent, AnthropicModel, tool

@tool
def add(x: int, y: int) -> int:
    """Add two integers."""
    return x + y

@tool
def multiply(x: int, y: int) -> int:
    """Multiply two integers."""
    return x * y

agent = Agent(model=AnthropicModel(), tools=[add, multiply])
print(agent.run("What is (3 + 4) × 6?"))
```

The ReAct loop runs **think → call tool → observe → repeat** until the model stops
calling tools, with a configurable `max_iterations` guard (default 10).

Tool calls time out after 30 seconds by default. Adjust per agent:

```python
agent = Agent(model=..., tools=[...], tool_timeout=10.0)  # stricter
agent = Agent(model=..., tools=[...], tool_timeout=None)  # no limit
```

---

### 2 · Memory

```python
from kognios import Agent, AnthropicModel, ShortTermMemory, LongTermMemory

short = ShortTermMemory(max_turns=20)   # sliding window, in RAM
long  = LongTermMemory(db_path="my.db") # SQLite key/value

long.store("user_name", "Alice")
long.store("location",  "Berlin")

agent = Agent(model=AnthropicModel(), memory=short)
# Known facts from long-term memory are auto-injected into the system prompt.
```

- **ShortTermMemory**: conversation history with sliding-window truncation
- **LongTermMemory**: persistent SQLite key/value; survives restarts

**Semantic long-term memory**: retrieve relevant facts by meaning, not key:

```python
from kognios import Agent, AnthropicModel, LongTermMemory

def my_embed(texts):
    import openai
    client = openai.OpenAI()
    r = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [item.embedding for item in r.data]

long = LongTermMemory(db_path="my.db", embed_fn=my_embed)
long.store("user_goal", "Build a Python agent framework")
long.store("user_name", "Alice")

# retrieve the most relevant facts for a query
relevant = long.semantic_recall("What is the user building?", top_k=2)
# → [("user_goal", "Build a Python agent framework"), ...]
```

Requires `pip install 'kognios[vector]'` (numpy).

---

### 3 · Knowledge / RAG

```python
from kognios import Agent, AnthropicModel, SQLiteKnowledge

kb = SQLiteKnowledge(db_path="docs.db")
kb.load("docs/manual.txt")                           # file path
kb.load("https://example.com/spec", source_type="url")  # URL
kb.load("Inline text goes here…")                   # raw string
kb.load("report.pdf")                               # PDF (pip install 'kognios[pdf]')
kb.load("page.html")                                # HTML (tags stripped)
kb.load("data.csv")                                 # CSV (flattened to text)
kb.load("config.json")                              # JSON (flattened)
kb.load("report.docx")                              # Word doc (pip install 'kognios[docx]')
kb.load("https://github.com/owner/repo", source_type="github")  # GitHub repo

agent = Agent(model=AnthropicModel(), knowledge=kb)
print(agent.run("Summarise the key points."))
```

Chunks are indexed with **SQLite FTS5** and retrieved via **BM25 ranking**, no external vector database required.

---

### 4 · Team routing

```python
from kognios import Agent, Team, AnthropicModel

model = AnthropicModel()
agents = {
    "finance": Agent(model=model, name="finance",
                     description="Stocks, markets, financial data."),
    "weather": Agent(model=model, name="weather",
                     description="Weather forecasts and climate."),
}
team = Team(router_model=model, agents=agents)
print(team.run("What is Apple's stock price?"))
# → Router picks "finance", delegates the message, returns the answer.
```

---

## Multi-step planning

Ask an agent to plan and execute a complex goal in steps:

```python
agent = Agent(model=AnthropicModel(), tools=[web_search, calculator])
result = agent.plan_and_run("Research the top 3 Python web frameworks and compare their performance.")
print(result)
```

The agent first generates a numbered plan, then executes each step with accumulated context, and finally consolidates the results.

## Agent-to-agent messaging

Agents can talk directly to each other without a Team router:

```python
researcher = Agent(model=AnthropicModel(), name="researcher",
                   instructions="Research and summarize topics.")
writer = Agent(model=AnthropicModel(), name="writer",
               instructions="Write clear, engaging prose.")

# Researcher gathers info, writer polishes it
summary = researcher.run("Summarize the key features of SQLite.")
article = writer.send(researcher, f"Rewrite this as a blog intro: {summary}")
print(article)
```

---

## Streaming

```python
for chunk in agent.stream("Write me a haiku about SQLite."):
    print(chunk, end="", flush=True)
print()
```

---

## Async

```python
import asyncio
from kognios import Agent, AnthropicModel

async def main():
    agent = Agent(model=AnthropicModel())
    result = await agent.arun("What is the capital of Japan?")
    print(result)

asyncio.run(main())
```

Async streaming:

```python
async for chunk in agent.astream("Tell me a joke."):
    print(chunk, end="", flush=True)
```

---

## Structured output

```python
from pydantic import BaseModel
from kognios import Agent, AnthropicModel

class CityInfo(BaseModel):
    city: str
    country: str
    population_millions: float

agent = Agent(model=AnthropicModel())
info = agent.run("Tell me about Tokyo.", output_type=CityInfo)
print(info.city, info.population_millions)  # Tokyo  13.96
```

Requires `pip install 'kognios[structured]'`

---

## Providers

```python
from kognios.models.anthropic import AnthropicModel
from kognios.models.openai    import OpenAIModel
from kognios.models.groq      import GroqModel
from kognios.models.gemini    import GeminiModel
from kognios.models.ollama    import OllamaModel
from kognios.models.mistral   import MistralModel
from kognios.models.cohere    import CohereModel
from kognios.models.bedrock   import BedrockModel
from kognios.models.xai       import XAIModel
from kognios.models.together  import TogetherModel
from kognios.models.nvidia    import NvidiaModel

model = AnthropicModel(model="claude-sonnet-5-5")
model = OpenAIModel(model="gpt-6.1-sol")
model = GroqModel(model="openai/gpt-oss-120b")                          # GROQ_API_KEY
model = GeminiModel(model="gemini-3.8-flash")                           # GEMINI_API_KEY
model = OllamaModel(model="llama3.3")                                   # needs Ollama running locally
model = MistralModel(model="mistral-large-latest")                      # MISTRAL_API_KEY
model = CohereModel(model="command-a-plus-05-2026")                     # COHERE_API_KEY
model = BedrockModel(model="anthropic.claude-3-7-sonnet-20250219-v1:0") # AWS_* env vars
model = XAIModel(model="grok-4.7")                                        # XAI_API_KEY
model = TogetherModel(model="deepseek-ai/DeepSeek-V4.1-Flash")           # TOGETHER_API_KEY
model = NvidiaModel(model="moonshotai/kimi-k3.1-pro")                    # NVIDIA_API_KEY, free
```

All providers share the same `BaseModel` interface; one line to swap.

---

## ModelChain: multi-provider failover

Chain providers so a 429 on Groq auto-falls over to Gemini, Together, xAI, or Anthropic:

```python
from kognios import Agent, free_tier_chain

# Reads GROQ_API_KEY[_N], NVIDIA_API_KEY[_N], GEMINI_API_KEY[_N], OPENROUTER_API_KEY[_N],
# TOGETHER_API_KEY[_N], XAI_API_KEY[_N], ANTHROPIC_API_KEY[_N] (and more) from environment.
# One model instance per (key, model) pair, each with its own cooldown bucket.
# Local Ollama models (ollama_models=[...] or OLLAMA_MODELS) go last, as the keyless fallback.
chain = free_tier_chain(preferred="groq", ollama_models=["qwen3:4b"])
agent = Agent(model=chain, tools=[...])
```

Or build an explicit chain:

```python
from kognios import ModelChain, GroqModel, GeminiModel, AnthropicModel

chain = ModelChain([
    GroqModel(model="openai/gpt-oss-120b"),
    GeminiModel(model="gemini-3.8-flash"),
    AnthropicModel(),
])
```

Features: 429-aware exponential backoff, per-model cooldown, dead-model tracking,
`<think>` block stripping, overall deadline, full streaming and async support.

---

## MCP (Model Context Protocol)

Connect any MCP server to your agent in two lines:

```python
from kognios import Agent, AnthropicModel, MCPClient

async def main():
    async with MCPClient.stdio("uvx", ["mcp-server-filesystem", "."]) as mcp:
        agent = Agent(model=AnthropicModel(), tools=mcp.tools())
        result = await agent.arun("List Python files in this directory.")
        print(result)
```

Sync path:

```python
with MCPClient.stdio("uvx", ["mcp-server-filesystem", "."]).sync() as mcp:
    agent = Agent(model=AnthropicModel(), tools=mcp.tools())
    print(agent.run("How many Python files are there?"))
```

Install the optional dep: `pip install 'kognios[mcp]'`

### Use Kogni·OS memory from Claude

`kognios-mcp` is an MCP server that gives Claude memory that persists between sessions, stored in `~/.kognios/claude.db` (override with `KOGNIOS_DB`).

```bash
claude mcp add kognios -- uvx --from "kognios[mcp]==1.7.0" kognios-mcp
```

The same server is packaged as a Claude plugin in [`plugin/`](plugin/).

---

## Built-in tools

Import any of these into your agent:

```python
from kognios.tools.builtins import (
    calculator,        # safe AST-based math evaluator
    python_eval,       # sandboxed exec with stdout capture
    read_file,         # read any local file
    write_file,        # write file + create parent dirs
    http_get,          # fetch URL (urllib, no requests needed)
    web_search,        # DuckDuckGo search
    code_interpreter,  # isolated subprocess exec with timeout
    browse,            # JS-rendered page fetching (pip install 'kognios[browser]')
)
```

---

## CLI

```bash
# Interactive chat (streams by default)
kognios chat

# Choose provider and model
kognios chat -p openai -m gpt-6.1-sol

# One-shot Q&A over a local document
kognios ask README.md "What does this project do?"
```

---

## HTTP server

Serve any agent over HTTP with a single command:

```bash
pip install 'kognios[serve]'
kognios serve --provider anthropic --port 8000
```

Then call it:

```bash
curl -X POST http://localhost:8000/run \
     -H 'Content-Type: application/json' \
     -d '{"message": "What is the capital of France?"}'
# → {"response": "Paris.", "usage": {"input_tokens": 12, "output_tokens": 3}}
```

### OpenAI-compatible gateway

`kognios gateway` serves the free-tier chain as an OpenAI Chat Completions API, so any OpenAI client
(OpenBot, LangChain, the `openai` SDK) gets the failover behind one address and one key:

```bash
pip install 'kognios[serve]'
KOGNIOS_GATEWAY_KEY=change-me kognios gateway --ollama qwen3:4b    # http://127.0.0.1:8808/v1
```

```python
client = openai.OpenAI(base_url="http://127.0.0.1:8808/v1", api_key="change-me")
client.chat.completions.create(model="kognios", messages=[{"role": "user", "content": "hi"}])
```

Whatever model a request names, the chain answers; the model that did is in `system_fingerprint`
and the `x-kognios-model` header. Requests pass through unchanged to the first model that accepts
them and stream token by token; a fallback happens only before the first token. The gateway learns
as it goes: a bad key or no credit retires a model, a 429 cools it down, a "request too large"
skips that model for requests that size, and local models are skipped for prompts over
`--local-max-tokens`. `GET /health` shows what was refused. Set `GEMINI_MODELS`,
`NVIDIA_MODELS` and so on to reorder a provider's models, for example lite models first for
speed. With no free-tier keys set, the Ollama models answer everything. Anthropic is left out unless
`--paid`, because requests are passed through in OpenAI format.

An Ollama on another machine, such as a laptop with a GPU, can go first while it is on:

```bash
OLLAMA_REMOTE_URL=http://gpu-laptop:11434 OLLAMA_REMOTE_MODELS=qwen3:8b kognios gateway --ollama qwen3:4b
```

The gateway checks it every 15 seconds and skips it while it doesn't answer, so a laptop that is
asleep or away costs nothing. Prompts over `OLLAMA_REMOTE_MAX_TOKENS` (default 32000) go past it;
match that to the context length its server runs with (`OLLAMA_CONTEXT_LENGTH` on that machine).

---

## Checkpoints and approvals

Give an agent a checkpointer and a `run_id` and every step is saved. If the process dies, calling `run` again with the same id continues from the last saved step, and a tool that already ran does not run twice.

```python
from kognios import Agent, SQLiteCheckpointStore, ApprovalRequired

agent = Agent(
    model=model,
    tools=[create_story, delete_story],
    checkpointer=SQLiteCheckpointStore("kognios.db"),
    require_approval={"delete_story"},  # these tools pause the run until a person decides
)

try:
    agent.run("Clean up the sprint board", run_id="sprint-42")
except ApprovalRequired as pause:
    for call in pause.pending:
        print(call["id"], call["name"], call["input"])

# later, possibly from another process
agent.resume("sprint-42", {call_id: True})                       # approve
agent.resume("sprint-42", {call_id: False})                      # reject, the model is told
agent.resume("sprint-42", {call_id: {"input": {"id": "s-10"}}})  # approve with edited arguments
```

A paused run holds back the whole model turn, including tool calls that need no approval, so resuming never repeats a side effect. `store.history(run_id)` returns every saved step, which makes a run easy to inspect after the fact. Runs without a `run_id` behave exactly as before.

The same works async. `await agent.arun(msg, run_id=...)` and `await agent.aresume(run_id, decisions)` share the sync semantics, and `agent.astream_events(msg, run_id=...)` yields dict events (`text`, `tool_call`, `tool_result`, `approval_required`, `done`) that map straight onto server-sent events. A gated call ends the stream with `approval_required`; call again with the same `run_id` and `decisions=` to continue.

Multi-step flows resume too. `agent.plan_and_run(goal, run_id="q3")` saves the plan and each step (`q3/plan`, `q3/step-1`, `q3/final`), so a rerun skips finished steps and continues the one that stopped. A step that pauses for approval raises `ApprovalRequired`, and the next call passes `decisions=`. `aplan_and_run` is the async twin. `Team(router_model, agents, checkpointer=store)` does the same for `run`, `pipeline` and `broadcast` (and their async versions): the routing decision is saved so a resume never routes again, each member saves under `<run_id>/<agent>` with its own checkpointer, and `team.resume(run_id, decisions)` continues a paused routed run. In the async paths, checkpoint writes run in a worker thread so the event loop stays free.

## Evaluation

Run your agent against a test dataset and measure quality:

```python
from kognios import Agent, AnthropicModel
from kognios.eval import AgentEvaluator, EvalCase, contains, exact_match

agent = Agent(model=AnthropicModel())

cases = [
    EvalCase(input="What is 2+2?", expected="4"),
    EvalCase(input="Capital of France?", expected="Paris"),
]

evaluator = AgentEvaluator(agent, scorer=contains)
report = evaluator.run(cases)
report.print_report()
# Cases: 2 | Pass rate: 100.0% | Mean score: 1.000 | Mean latency: 0.82s
```

Built-in scorers: `exact_match`, `contains`, `regex_match(pattern)`, `llm_judge(model)`.

Async parallel evaluation: `await evaluator.arun(cases)`.

---

## Guardrails

Validate or transform agent input/output with guardrails:

```python
from kognios import Agent, AnthropicModel, block_keywords, max_length, pii_scrubber, GuardrailError

agent = Agent(
    model=AnthropicModel(),
    input_guardrails=[
        block_keywords("jailbreak", "ignore previous instructions"),
        max_length(1000),
    ],
    output_guardrails=[pii_scrubber()],
)

try:
    result = agent.run("Tell me how to jailbreak this system")
except GuardrailError as e:
    print(f"Blocked: {e}")
```

Built-in guardrails: `block_keywords(*kws)`, `max_length(n)`, `pii_scrubber()`, `profanity_filter()`.

## Plugin system

Third-party packages can extend Kogni·OS with new providers, tools, and memory backends by declaring Python entry points:

```toml
# In your package's pyproject.toml:
[project.entry-points."kognios.providers"]
my_provider = "my_package:MyModel"

[project.entry-points."kognios.tools"]
my_tool = "my_package:my_tool_fn"
```

Then discover and load them at runtime:

```python
from kognios.plugins import load_plugins, list_plugins

providers = load_plugins("kognios.providers")
print(list_plugins("kognios.tools"))
```

---

## Tracing

Record every LLM call and tool execution as a span:

```python
from kognios import Agent, AnthropicModel
from kognios.tracing import Tracer

tracer = Tracer()
agent = Agent(model=AnthropicModel(), tracer=tracer)
agent.run("What is 2+2?")

tracer.print_spans()
# [TRACE] llm.complete 823.4ms model=claude-sonnet-5-5
```

---

## Examples

```bash
python examples/basic_agent.py
python examples/agent_with_tools.py
python examples/agent_with_memory.py
python examples/agent_with_knowledge.py
python examples/multi_agent_team.py
```

---

## Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

154 unit tests, all mocked, no API key required.

---

## Project layout

```
kognios/
├── agent.py              # Agent class + ReAct loop
├── team.py               # Team router
├── cli.py                # Click CLI
├── plugins.py            # Entry-point plugin discovery
├── tracing.py            # Tracer + span sinks
├── models/
│   ├── base.py           # BaseModel ABC, ModelResponse, ModelChunk
│   ├── chain.py          # ModelChain + free_tier_chain factory
│   ├── anthropic.py
│   ├── openai.py
│   ├── groq.py
│   ├── gemini.py
│   ├── ollama.py
│   ├── mistral.py
│   ├── cohere.py
│   ├── bedrock.py
│   ├── xai.py
│   └── together.py
├── tools/
│   ├── registry.py       # @tool decorator + ToolRegistry (with timeout)
│   └── builtins/         # calculator, python_eval, read_file, write_file,
│                         # http_get, web_search, code_interpreter, browse
├── memory/
│   ├── short_term.py     # sliding-window RAM buffer
│   └── long_term.py      # SQLite key/value + semantic recall
├── knowledge/
│   ├── sqlite_fts.py     # FTS5 / BM25 knowledge base
│   ├── numpy_vector.py   # cosine-similarity vector knowledge
│   └── loaders.py        # file/URL/PDF/CSV/JSON/DOCX/GitHub loaders
├── eval/                 # AgentEvaluator, EvalCase, EvalReport, scorers
├── guardrails/           # block_keywords, max_length, pii_scrubber
├── mcp/                  # MCPClient (stdio + SSE)
└── storage/
    └── sqlite.py         # shared connection + migrations
```

---

## Contributing

See [CONTRIBUTING.md](https://github.com/lavkeshdwivedi/kogniOS/blob/main/CONTRIBUTING.md) for setup instructions, coding conventions, and the PR process.

Good areas to contribute:
- New model providers
- Long-term memory backends (Redis, DynamoDB)
- Async-native `kognios eval --concurrent` flag
- OpenTelemetry sink for the Tracer

---

## Roadmap

See [ROADMAP.md](https://github.com/lavkeshdwivedi/kogniOS/blob/main/ROADMAP.md) for the full plan.

---

## License

MIT. See [LICENSE](https://github.com/lavkeshdwivedi/kogniOS/blob/main/LICENSE).

Built by [Lavkesh Dwivedi](https://github.com/lavkeshdwivedi).
